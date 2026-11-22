# sequences.py fix for random_drop SASRec seeds 2 and 3 (task K)

`sequences.py.diff` is session G's change to `method/coserec@9cf11dd` `src/sequences.py`, unchanged
(see `results/session_G/code-change/`). It also builds sequences for users whose whole train history was dropped.

Pre-check with the `random_drop` edit (budget 46,976, `yunji` `intervene.py`), test users with no train history:

| seed | users | frozen code | with fix |
|---:|---:|---|---|
| 1 | 0 | passes | passes, sequences identical to frozen code |
| 2 | 8 | `validate()` fails before training | passes, 8 extra test rows |
| 3 | 4 | `validate()` fails before training | passes, 4 extra test rows |

The fix was applied only to `runs/baby_products/code/method_coserec/src/sequences.py` on the task K machine.
The seed 1 result (already reported) was trained with the frozen file; its sequences are identical either way.
