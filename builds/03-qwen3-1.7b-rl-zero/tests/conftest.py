"""Make the build's modules importable in tests, with or without a GPU environment.

In the training env, `import verl` just works. On a laptop without torch, point VERL_SRC at a verl
0.10.0 source checkout (or unpacked sdist): we build a tiny shim package that exposes only the
pure-Python graders (verl.utils.reward_score), so they import without torch. The shim is a real
directory on sys.path, so the math_verify subprocess pool (spawn) can import it too.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

BUILD_DIR = Path(__file__).resolve().parents[1]
for sub in ("reward", "eval", "data"):
    sys.path.insert(0, str(BUILD_DIR / sub))

if importlib.util.find_spec("torch") is None and os.environ.get("VERL_SRC"):
    src = Path(os.environ["VERL_SRC"]) / "verl" / "utils"
    shim = Path(tempfile.mkdtemp(prefix="verl-shim-")) / "verl"
    (shim / "utils").mkdir(parents=True)
    (shim / "__init__.py").write_text("")
    (shim / "utils" / "__init__.py").write_text("")
    (shim / "utils" / "reward_score").symlink_to(src / "reward_score")
    (shim / "utils" / "import_utils.py").symlink_to(src / "import_utils.py")
    sys.path.insert(0, str(shim.parent))
