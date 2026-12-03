# UmeTrack encoder evaluation on EB5

We evaluate whether the pretrained UmeTrack image encoder can run on a Qualcomm board while preserving hand-pose accuracy. The board runs the converted encoder. The Mac runs the reference and replays the board's features through the remaining tracker. Tailscale and SSH provide access and artifact transfer. Experiments began on RB5 and moved to EB5 tester 1.

Steven leads the Mac reference and replay and the board CPU and GPU experiments. Ali leads model conversion, SDK setup and DSP quantization and experiments. [Hand tracking research task](https://app.notion.com/p/3e6bc072402f80f984a1f73bc57c50dc)

## Evidence and status

Updated December 2, 2026. The CPU, hybrid GPU and DSP encoder comparison on EB5 tester 1 is complete.
The paired accuracy comparison uses 100 frames, 335 crops and the same 200 scored hand-frame pairs.
Timing is measured at batch size one.

| Configuration | Paired MPJPE (mm) | Absolute change (mm) | Median (ms/crop) | p95 (ms/crop) | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Mac CPU reference | 8.961398 | 0 | 3.944 | 4.147 | Reference |
| EB5 CPU | 8.961397 | 7.375e-07 | 25.445 | 46.850 | Passed |
| EB5 hybrid GPU | 8.913647 | 0.047751 | 9.980 | 10.117 | Pose passed. Original feature parity failed. |
| EB5 DSP, 32-bit-bias INT8 | 9.968705 | 1.007307 | 1.757 | 1.836 | Pose failed. Timing is characterization only. |

Hybrid GPU met its strict 0.1 mm pose limit. The 32-bit-bias DSP model exceeded its strict 0.5 mm pose limit.
The DSP timing in the table characterizes that pose-failing model.

### Supporting results

| Experiment | Recorded result |
| --- | --- |
| Full Mac known-skeleton, separate-hand baseline | 143 recordings and 63,798 frames, 9.425145 mm MPJPE. [Summary](results/separate-hand-baseline.json) |
| Frozen paired Mac reference | 100 frames, 335 crops and 200 scored hand-frame pairs, 8.961398 mm MPJPE. Capture and replay matched exactly. [Summary](results/reference-replay.json) |
| Mac batch-one encoder | 3.944 ms/crop median and 4.147 ms/crop p95 over 1,005 measured calls. [Summary](results/mac-encoder-batch-one.json) |
| Float ONNX validation | 335 crops passed on Mac CPU. Maximum feature difference was 4.053e-6 and paired MPJPE changed by 8.126e-7 mm. [Summary](results/canonical-onnx-validation.json) |
| RB5 CPU, historical | All 335 crops passed and all 67 layers ran on CPU. Encoder timing was 20.779 ms/crop median and 27.088 ms/crop p95. [Correctness](results/rb5-cpu-correctness-2026-11-28.json) · [Timing](results/rb5-cpu-timing-2026-11-28.json) |
| EB5 float CPU, monado-dev container | All seven smoke and 335 formal crops passed. All 67 layers ran on CPU. [Summary](results/eb5-1/container-validation.json) |
| EB5 GPU precision smoke, monado-dev container | Both tested modes ran all 42 reported layers per crop on GPU. All seven crops exceeded both feature limits in each mode. [Hybrid smoke](results/eb5-1/container-validation.json) · [FP16 smoke](results/eb5-1/gpu-hybrid-validation.json) |
| EB5 hybrid GPU, monado-dev container | The SDK documents FP32 math with FP16 storage. All 335 crops ran on GPU and exceeded both original feature-parity limits. Timing outputs matched the pose-accepted run byte for byte. [Summary](results/eb5-1/gpu-hybrid-validation.json) |
| EB5 float CPU, Route B with private glibc | Seven-crop smoke passed with all 67 layers on CPU. [Summary](results/eb5-1/route_b/cpu_float_smoke/summary.md) |
| EB5 original INT8 DSP, Route B with private glibc | All 67 layers per crop ran on DSP and all 335 crops passed the feature limits. Paired MPJPE increased by 1.172583 mm. [Original DSP result](results/eb5-1/route_b/dsp_int8_formal/summary.json) |
| EB5 32-bit-bias INT8 DSP, Route B with private glibc | This candidate reduced the absolute holdout pose change from 0.296799 to 0.282464 mm over the same 360 scored pairs. It passed the seven-crop smoke and all 335 formal feature checks. All 67 reported layers per call ran on DSP, and all 1,035 timing outputs matched the formally scored outputs byte for byte. [Conversion handoff](https://github.com/Boombambap1/UmeTrack/pull/7) |

The EB5 benchmarks use 1,005 individual SNPE `TOTAL_INFERENCE_TIME` samples after 30 excluded warm-ups. The timer excludes model loading and file I/O. CPU and GPU used the container, and DSP used the native Route B runtime in a separate run. These are offline experiments with known hand geometry and ground-truth-assisted crops. Live camera input, hand detection and headset latency remain outside the measurements.

The experiment archives are managed separately. The 32-bit-bias DSP timing archive SHA-256 is `d9127e1db9df78e5cc4aa13af00d5c6661e4b52064aa0a3b11f874ef378037bc`. Its paired formal run archive SHA-256 is `ee535a15c924ea0c52b22b7af24f8f7239e3ccc25f50a4d2b61c915534f02ac2`.

## Repository map

- `src/umetrack_rb5/`: encoder capture/replay, sequence runner/profiler, strict raw-file exchange.
- `scripts/`: experiment entry points and pinned dependency setup.
- `tests/`: identity/state/layout/provenance checks and dependency-setup checks.
  Part B's pytest tests are in `tests/part_b/`; see [testing](docs/testing.md) for both environments and commands.
- `manifests/`: exact source revisions, dataset/crop identities, hashes, and candidate package metadata.
- `results/`: small saved experiment summaries; see their paired documents for interpretation.
- `docs/`: [architecture](docs/architecture.md), [tensor contract](docs/tensor-contract.md), [full baseline](docs/full-baseline.md), [replay/profile](docs/replay-and-profile.md), [Qualcomm handoff](docs/qualcomm-handoff.md), and [setup status](docs/setup-status.md).
- [EB5 CPU runbook](docs/eb5-cpu.md) and [Route B deployment and results](docs/eb5-1-route-b.md).
- [Historical RB5 readiness](docs/board-readiness.md) and [November 28 RB5 progress report](docs/status-report-2026-11-28.md).
- [CPU preparation history](docs/cpu-next-steps.md): November 23 independent checks and the historical float-DLC gate, subsequently cleared by the November 28 CPU result.
- [Part A / Part B handoff](docs/part-a-part-b-handoff.md): parallel work, conversion delivery checklist, staged inputs, and CPU acceptance.
- `examples/conversion-handoff.template.json`: Part B float conversion delivery checklist.
- `examples/board-execution.template.json`: fields required for a returned board run.
- Ignored `third_party/`, `.venv/`, and `artifacts/`: restored dependencies, Python environment, and large local research files. AI plans/guidance are also ignored.

## Restore dependencies on a fresh clone

Run commands from this repository's root. This reference was tested on macOS arm64 with Python 3.12.15, PyTorch 2.4.1, and PyTorch3D 0.7.8. Install Python 3.12, Git, and Apple command-line build tools first. Other machines need their own dependency/build validation; this setup does not certify a Qualcomm conversion host.

```sh
python3.12 scripts/bootstrap_dependencies.py
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-mac-reference.txt
PATH="$PWD/.venv/bin:$PATH" MAX_JOBS=2 MACOSX_DEPLOYMENT_TARGET=14.0 CC=clang CXX=clang++ CFLAGS=-Wno-invalid-specialization PYTORCH3D_FORCE_NO_CUDA=1 .venv/bin/python -m pip install --no-build-isolation ./third_party/pytorch3d
.venv/bin/python scripts/bootstrap_dependencies.py --check
.venv/bin/python -m pip check
.venv/bin/python scripts/check_reference_dependencies.py
.venv/bin/python scripts/check_encoder.py
```

The bootstrap script uses the existing manifests to pin UmeTrack and PyTorch3D, verifies the checkpoint, and prepares dataset Git metadata without a recursive checkout or bulk LFS/video download. New dataset metadata uses a bare partial repository at `third_party/UmeTrack/UmeTrack_data`; the evaluator reads labels through `git show`. Existing correctly pinned metadata worktrees also work. Missing label blobs may be fetched on demand. Metadata transfer size depends on server/filter support.

Existing repositories with another origin/revision or tracked source edits fail rather than being reset. `--check` verifies existing repositories and the checkpoint without initialization/fetch commands; it does not validate every dataset label, install dependencies, or test board readiness. Failed initial downloads are left for inspection rather than deleted. See [dependency setup](docs/dependency-setup.md) and [PyTorch3D build notes](docs/pytorch3d-installation.md).

## Reproduce accuracy and replay

The full evaluation downloads about 10.49 GiB of selected videos. Allow additional space for Git metadata, builds, predictions, and temporary files. Every run directory must be new. The exact paths below are for a fresh clone; preserve existing runs on an established checkout.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=2 .venv/bin/python scripts/run_full_baseline.py --output artifacts/runs/separate-hand-bounded
.venv/bin/python scripts/validate_baseline.py artifacts/runs/separate-hand-bounded
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=2 .venv/bin/python scripts/build_reference_bundle.py --output artifacts/reference-bundle
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=2 .venv/bin/python scripts/profile_reference.py --output artifacts/runs/serial-profile
```

`build_reference_bundle.py` currently expects saved baseline predictions under `artifacts/runs/separate-hand-bounded`; changing the baseline directory alone does not redirect that dependency. Full-split evaluation is unnecessary when consuming an already verified reference bundle; bundle regeneration currently requires those baseline prefixes.

The state/reappearance test additionally expects the initial smoke recording at the following path. After a fresh full evaluation, create that local fixture from its already verified video/labels, then run the checks:

```sh
mkdir -p artifacts/data/smoke
cp -n artifacts/data/separate-hand-test/user_19/recording_00.mp4 artifacts/data/smoke/recording_00.mp4
cp -n artifacts/data/separate-hand-test/user_19/recording_00.json artifacts/data/smoke/recording_00.json
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -v
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=2 .venv/bin/python scripts/check_raw_exchange.py --output artifacts/raw-exchange-new
```

The raw exchange check deliberately uses saved Mac features; it is not an RB5 simulation. Existing result JSON files describe recorded runs and are not automatically rewritten by these commands.

## Closeout

The comparison above is ready for the hand-tracking task, with the results, run commands and evidence references. Qualifying a DSP model is follow-up work. Any new INT8 candidate should be selected on disjoint training users before it is evaluated under the agreed limits. [Agreed DSP criteria](docs/int8-acceptance-proposal.md)

The candidate input archive is available locally at `artifacts/qualcomm-inputs.zip` and staged on the RB5 as recorded in `manifests/board-artifact-handoff.json`; its hashes/specification are in `manifests/qualcomm-input-package.json`. It contains no DLC or SDK. Its NHWC mapping was confirmed against the converted model and actual CPU outputs. A separate early exchange archive, `artifacts/qualcomm-smoke-2026-11-21.zip`, now includes first-frame crops from both clips and their expected NCHW features; its manifest is `manifests/smoke-exchange.json`. It is not a full pose-replay package. See [the handoff runbook](docs/qualcomm-handoff.md) for import/replay commands and output limitations.

## Upstream attribution

This project uses Meta's [UmeTrack](https://github.com/facebookresearch/UmeTrack) and [PyTorch3D](https://github.com/facebookresearch/pytorch3d), restored at the pinned revisions in `manifests/`. Their source/license notices remain in their own trees. UmeTrack's pinned license is CC BY-NC 4.0; PyTorch3D's is BSD. Dataset and model terms must be retained/reviewed for the intended use and artifact sharing. No commercial-use clearance is recorded. No upstream source or pretrained weights were modified for the reference experiments.

## Isolated batch-one timing

The separate warm CPU microbenchmark preloads all 335 frozen crops, validates each output against saved frame-batch features, performs 30 additional warm-up calls, then measures three ordered passes. Startup, file I/O, preprocessing, transfer, and downstream tracking are excluded. The November 21 run used battery power; thermal state and competing workloads were not measured. This is a Mac reference, not a board speed prediction. Full details: `results/mac-encoder-batch-one.json`.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=2 .venv/bin/python scripts/benchmark_encoder.py --output artifacts/runs/mac-encoder-batch-one-new
```

The shared handoff directory and delivery contract are in [the reconciliation runbook](docs/part-a-part-b-handoff.md). The float DLC and matching CPU runtime delivery were verified and consumed for the November 28 CPU experiments.
