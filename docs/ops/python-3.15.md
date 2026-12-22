# Python 3.15: what is proven and what is not

MaxSight runs on Python 3.15 with PyTorch 2.15. The Core ML export runs on Python 3.13, because
`coremltools` does not support 3.15.

**Python 3.15 is approved for development and migration work. It is not approved for production, and
no paid GPU training may start until the open checks below are done.**

Passing the test suite on macOS shows that the application code works on Python 3.15 there. It does
not show that a deployment works on Linux, in a container, on SageMaker or on a GPU.

## Evidence

| Check | State | Evidence |
|---|---|---|
| Full test suite on macOS, Python 3.15 and 3.13 | Done | Results table below |
| Clean install from `requirements-lock/cpu.txt` with hash checks | Done on macOS, both versions | `pip check` finds no broken requirements |
| Known vulnerabilities in the locked versions | None on 2026-12-21 | `pip-audit`; the Security workflow repeats it |
| Full test suite on Linux | Runs in CI | `ci.yml`, "Unit tests Python 3.15" and "Unit tests Python 3.13" |
| Container builds, starts training, serves and passes the suite (CPU) | Runs in CI | `container.yml` |
| GPU container builds and finds the GPU | **Open** | |
| SageMaker driver supports CUDA 13 on the chosen instance type | **Open** | |
| A training job starts on SageMaker | **Open** | |

A row that says "Runs in CI" counts as proven only for a commit where that job is green.

### Test results

| Date | System | Python | Commit | Passed | Failed |
|---|---|---|---|---|---|
| 2026-12-21 | macOS, with the coverage rules and simulator fixes, clean install from the lock file | 3.15.3 | `2f72888` | 1,582 | 0 |
| 2026-12-21 | macOS, with the coverage rules and simulator fixes, clean install from the lock file | 3.13.3 | `2f72888` | 1,579 | 0 |
| 2026-12-21 | macOS, after the migration, clean install from the lock file | 3.15.3 | `7cd1add` | 1,551 | 0 |
| 2026-12-21 | macOS, after the migration, clean install from the lock file | 3.13.3 | `7cd1add` | 1,548 | 0 |
| 2026-12-21 | macOS, before the migration, workaround applied from outside the repository | 3.15.3 | `22d5bd9` | 1,516 | 0 |
| 2026-12-20 | macOS, before the migration | 3.13 | `22d5bd9` | 1,516 | 0 |

Python 3.13 has three fewer passes because three workaround tests apply to 3.15 only. In each run 12
tests are expected failures. Benchmark tests are not part of the suite.

The model server was also tested on macOS with a real, untrained T0 model and no access to Hugging
Face: it loads the model, answers requests and rejects bad input.

### Core ML export on Python 3.13

| Model | Result with PyTorch 2.15 and coremltools 9.0 |
|---|---|
| SSDLite MobileNetV3, untrained, without box decoding | Converts, and the outputs match PyTorch |
| Full T0 network | **Fails** while being traced. It fails in the same way on PyTorch 2.9.1, so the migration did not cause it |

`coremltools` 9.0 was last tested by its authors with PyTorch 2.7 and warns about newer versions.

## Before the first paid GPU job

PyTorch 2.15 has one GPU build for Python 3.15, made for CUDA 13.2. There is no build for an older
CUDA version to fall back to.

1. Choose the instance type and find the NVIDIA driver version that SageMaker uses on it.
2. Confirm that the driver supports CUDA 13.
3. Build the GPU image, push it to ECR and set `MAXSIGHT_SM_IMAGE`.
4. On that instance type, check that `torch.cuda.is_available()` is true and that one forward and one
   backward pass finish.
5. Record the instance type, driver version, image digest and result here.

These steps need an AWS account, and step 4 costs money, so the owner has to approve it.

## The torch_geometric workaround

`torch_geometric` 2.8.1 cannot build a graph layer on Python 3.15. It calls `typing._eval_type`
without `type_params`, which 3.15 made required.

- Issue: <https://github.com/pyg-team/pytorch_geometric/issues/10880>
- Fix, not merged on 2026-12-21: <https://github.com/pyg-team/pytorch_geometric/pull/10877>

`ml/models/scene_graph/pyg_compat.py` replaces that one function, only on Python 3.15. Any other
`torch_geometric` version raises an error there, and `requirements.txt` pins the tested one.

**To remove it** when a release contains the fix:

1. Move the pin in `requirements.txt` and run `scripts/infra/update_locks.sh`.
2. Delete `pyg_compat.py`, its call in `scene_graph_encoder.py` and
   `tests/test_torch_geometric_compat.py`.
3. Run the full suite on 3.15 and 3.13.

`test_installed_torch_geometric_still_has_the_bug` fails once the pinned release contains the fix.

## Why PyTorch 2.15 and not 2.16

PyTorch 2.16 removed `torch.jit.script`, `trace`, `save` and `load`. The export code and
`torch_geometric` use them. PyTorch already warns that they are not supported on Python 3.14 and
later, so the export code has to move to `torch.export` before PyTorch can be upgraded.

## Changing dependencies

Edit `requirements.txt`, then run `scripts/infra/update_locks.sh` and commit `requirements-lock/`.
CI fails when the lock files don't match.
