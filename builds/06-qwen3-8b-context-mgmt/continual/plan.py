"""Stage schedules for the Paper 1 pilot: sequential vs multitask vs replay.

verl-agent builds one environment manager per run, and WebShop needs a
different Python than ALFWorld and search, so one batch cannot mix
environments (confirmed by the GiGPO thread). Every condition is therefore a
chain of short *chunks*: each chunk is one verl-agent run on one environment
that starts from the previous chunk's merged weights.

Restarting from merged weights resets Adam. To keep that from confounding
the comparison, every condition uses the same chunk length, so all of them
pay the same number of optimizer resets:

  seq      A A A | W W W | S S S             one order; phases end at task switches
  joint    A W S | A W S | A W S             round-robin; the multitask control
  replay   A A A | W W A | S W S ...         in phase j, a fraction rho of chunks replays
                                             earlier tasks with the *current* policy
                                             (on-policy prompt replay, as in Beyond Forgetting)
  seq_long A     | W     | S                 one chunk per task: measures the cost of resets

All conditions get the same total number of training iterations unless
replay_budget="extra", which adds the replay chunks on top.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Chunk:
    index: int
    task: str
    iters: int
    phase: int  # 1-based phase this chunk belongs to (= position of the new task)
    replay: bool = False
    eval_after: bool = False  # end of a phase: evaluate every task


@dataclass
class Plan:
    condition: str
    order: list[str]
    chunks: list[Chunk] = field(default_factory=list)

    def total_iters(self) -> int:
        return sum(c.iters for c in self.chunks)

    def iters_by_task(self) -> dict[str, int]:
        out = {t: 0 for t in self.order}
        for c in self.chunks:
            out[c.task] += c.iters
        return out

    def to_dict(self) -> dict:
        return {"condition": self.condition, "order": self.order, "chunks": [asdict(c) for c in self.chunks]}


def _split(total: int, chunk: int) -> list[int]:
    n = max(1, math.ceil(total / chunk))
    base, rem = divmod(total, n)
    return [base + (1 if i < rem else 0) for i in range(n)]


def seq_plan(order: list[str], iters: dict[str, int], chunk: int) -> Plan:
    p = Plan("seq", list(order))
    for phase, task in enumerate(order, start=1):
        parts = _split(iters[task], chunk)
        for k, n in enumerate(parts):
            p.chunks.append(Chunk(len(p.chunks), task, n, phase, eval_after=(k == len(parts) - 1)))
    return p


def seq_long_plan(order: list[str], iters: dict[str, int]) -> Plan:
    p = Plan("seq_long", list(order))
    for phase, task in enumerate(order, start=1):
        p.chunks.append(Chunk(len(p.chunks), task, iters[task], phase, eval_after=True))
    return p


def joint_plan(order: list[str], iters: dict[str, int], chunk: int) -> Plan:
    """Round-robin over tasks. Evaluate after each full cycle that ends a third of training,
    and always at the end; 'phase' counts cycles."""
    queues = {t: _split(iters[t], chunk) for t in order}
    p = Plan("joint", list(order))
    cycle = 0
    while any(queues.values()):
        cycle += 1
        for t in order:
            if queues[t]:
                p.chunks.append(Chunk(len(p.chunks), t, queues[t].pop(0), cycle))
    last = p.chunks[-1]
    p.chunks[-1] = Chunk(last.index, last.task, last.iters, last.phase, last.replay, eval_after=True)
    return p


def replay_positions(n_slots: int, n_replay: int) -> set[int]:
    """Spread n_replay slots evenly over n_slots; the last slot is never a replay slot."""
    if n_replay <= 0:
        return set()
    if n_replay >= n_slots:
        raise ValueError("need at least one new-task slot per phase")
    return {(k + 1) * n_slots // (n_replay + 1) - 1 for k in range(n_replay)}


def replay_plan(order: list[str], iters: dict[str, int], chunk: int, rho: float = 0.25,
                budget: str = "matched") -> Plan:
    """In phase j >= 2, a fraction rho of the chunks replays tasks 1..j-1 (cycled).

    budget="matched": the phase keeps iters[task] iterations in total, so the new
                      task gets (1 - rho) of them. Same compute as seq and joint.
    budget="extra":   the new task keeps all its iterations; replay is added on top.
    """
    if not 0 <= rho < 1:
        raise ValueError("rho must be in [0, 1)")
    if budget not in ("matched", "extra"):
        raise ValueError("budget must be 'matched' or 'extra'")
    p = Plan(f"replay{rho:g}" + ("" if budget == "matched" else "_extra"), list(order))
    n_replayed = 0
    for phase, task in enumerate(order, start=1):
        parts = _split(iters[task], chunk)
        if phase == 1 or rho == 0:
            slots = [(task, n, False) for n in parts]
        else:
            if budget == "matched":
                n_slots = len(parts)
                n_replay = min(round(rho * n_slots), n_slots - 1)
                new_iters = iters[task] - n_replay * chunk
                if new_iters <= 0:
                    raise ValueError(f"replay leaves no iterations for {task}; lower rho or the chunk size")
                new_parts = _split(new_iters, math.ceil(new_iters / (n_slots - n_replay)))
            else:
                new_parts = parts
                n_replay = round(rho / (1 - rho) * len(parts))
            where = replay_positions(len(new_parts) + n_replay, n_replay)
            earlier = order[: phase - 1]
            slots, it = [], iter(new_parts)
            for i in range(len(new_parts) + n_replay):
                if i in where:
                    slots.append((earlier[n_replayed % len(earlier)], chunk, True))
                    n_replayed += 1
                else:
                    slots.append((task, next(it), False))
        for k, (t, n, rep) in enumerate(slots):
            p.chunks.append(Chunk(len(p.chunks), t, n, phase, replay=rep, eval_after=(k == len(slots) - 1)))
    return p


def build(condition: str, order: list[str], iters: dict[str, int], chunk: int, rho: float = 0.25,
          replay_budget: str = "matched") -> Plan:
    if condition == "seq":
        return seq_plan(order, iters, chunk)
    if condition == "seq_long":
        return seq_long_plan(order, iters)
    if condition == "joint":
        return joint_plan(order, iters, chunk)
    if condition.startswith("replay"):
        return replay_plan(order, iters, chunk, rho, replay_budget)
    raise ValueError(f"unknown condition {condition!r}")


def describe(p: Plan) -> str:
    s = " ".join(("r:" if c.replay else "") + c.task[0].upper() + str(c.iters) + ("|" if c.eval_after else "")
                 for c in p.chunks)
    return f"{p.condition:10s} total={p.total_iters():4d} by_task={p.iters_by_task()}  {s}"
