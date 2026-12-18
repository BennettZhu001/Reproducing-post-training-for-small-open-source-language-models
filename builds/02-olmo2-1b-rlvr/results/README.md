# Targets and results

`targets.csv` holds the published OLMo-2-0425-1B numbers from the
[OLMo-2-0425-1B-Instruct model card](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct)
(OLMES, Tulu-3 eval configs). There is no published row for the intermediate
`OLMo-2-0425-1B-RLVR1` checkpoint; run E1 produces it with our harness.

The `tolerance` row is for harness calibration (E0): the same weights evaluated on the same
questions, so a gap can only come from software (vLLM version, template, BOS, metric choice).
It is not the tolerance for "did our training run reproduce Ai2's"; that comparison uses
`collect_results.py compare`, which reports a paired standard error per benchmark.

Measured results go here as `results.csv` (written by `collect_results.py table --csv`).
