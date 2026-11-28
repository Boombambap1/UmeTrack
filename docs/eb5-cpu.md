# Run the frozen encoder tests on EB5

Steven runs the float CPU control. Ali owns conversion if the current runtime cannot be used. Vincent confirms the EB5 account and host identity. The Mac keeps the reference features, pose replay and video data. Only the encoder runs on the board.

## Choose the runtime after SSH access

Use the existing read-only inventory from the local migration assessment at `results/eb5-migration-readiness-2026-11-28.json` if available. Record the live board model, OS, architecture, kernel and glibc. Check the runner version, runtime manifest, resolved libSNPE.so and libraries against the [conversion handoff](../results/conversion/handoff.json) and [runtime setup](rb5_cpu_runtime_setup.md). Keep private identifiers in the ignored run directory. The delivered CPU package requires AArch64 and glibc 2.34 or later. If the native environment fails those checks, ask Vincent for an existing compatible environment. If another supported SDK is required, Ali reconverts the pinned ONNX and supplies a new handoff. Review its I/O and layer mapping before using the commands below.

## Prepare the cases on the Mac

From the repository root, set `B` to the Part B Python interpreter. This example uses the local environment documented for this checkout. Create a fresh run each time.

```sh
B=artifacts/repository-audit-2026-11-21/part-b-env/bin/python
RUN=$(mktemp -d "$PWD/artifacts/eb5-cpu-XXXXXXXX")
SMOKE=artifacts/qualcomm-smoke-2026-11-21.zip
"$B" scripts/canonical_crops.py --set smoke --archive "$SMOKE" --out-dir "$RUN/smoke"
"$B" scripts/canonical_crops.py --set smoke --archive "$SMOKE" --references --out-dir "$RUN/smoke-reference"
"$B" scripts/canonical_crops.py --set formal --archive artifacts/qualcomm-inputs.zip --out-dir "$RUN/formal"
```

## Collect one CPU return on the EB5

Once the account and runtime are verified, stage the **smoke** input directory in a new account-owned directory. Set `CASE` to its absolute path, `RT` to the verified unpacked runtime root, and `DLC` to the absolute path of the verified model. Set `DEVICE` to the observed board description including EB5, model and OS. The following commands apply to the delivered build. Check the installed tools' help and runtime environment first. Keep a copy of the preflight output.

```sh
(
  set -eu
  cd "${CASE:?Set the new board case directory}"
  : "${RT:?Set verified runtime root}" "${DLC:?Set verified model path}" "${DEVICE:?Set observed board description}"
  test ! -e output && test ! -e net_run.exit || exit 1
  export LD_LIBRARY_PATH="$RT/lib"
  printf '%s\n' "$DEVICE" > device.txt
  sha256sum "$DLC" > model.sha256
  printf '%s  %s\n' 'd0342d35a65f9de43967ffc1d2f6bfb2356e92b80b3dacd35bf57e5bf1572f7e' "$DLC" | sha256sum -c - > dlc-check.log
  set -- "$RT/bin/snpe-net-run" --container "$DLC" --input_list input_list.txt --output_dir output --runtime_order cpu --profiling_level detailed
  printf '%s\n' "$@" > command.txt
  rc=0
  timeout -k 5s 180s "$@" > net_run.log 2>&1 || rc=$?
  printf '%s\n' "$rc" > net_run.exit
  test "$rc" -eq 0
  rc=0
  timeout -k 5s 30s "$RT/bin/snpe-diagview" --input_log output/SNPEDiag.log > diag.txt 2>&1 || rc=$?
  printf '%s\n' "$rc" > diag.exit
  test "$rc" -eq 0
)
```

Return the entire case directory, including its exact inputs, logs and original symlinks, into a fresh local directory. Use an archive that preserves symlinks. The reader validates the returned inputs and logged input order against the pinned manifest. Supply the local DLC used for the run.

## Validate smoke, then collect formal and replay on the Mac

```sh
MODEL=artifacts/float-handoff-2026-11-28/encoder_float.dlc
"$B" scripts/read_snpe_outputs.py --target eb5 --board-return "$RUN/returned/smoke" \
  --purpose smoke --device "$(cat "$RUN/returned/smoke/device.txt")" --dlc "$MODEL" \
  --reference-raw-dir "$RUN/smoke-reference" --out-dir "$RUN/analysis-smoke"
```

After smoke passes, repeat the board collection with the **formal** input directory. Return it to `$RUN/returned/formal`. The formal comparison reads the frozen Mac bundle and imports features in crop order for replay.

```sh
"$B" scripts/read_snpe_outputs.py --target eb5 --board-return "$RUN/returned/formal" \
  --purpose formal --device "$(cat "$RUN/returned/formal/device.txt")" --dlc "$MODEL" --out-dir "$RUN/analysis-formal"
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=2 \
  .venv/bin/python scripts/replay_imported_features.py --imported "$RUN/analysis-formal/imported"
.venv/bin/python - "$RUN/analysis-formal/imported/replay-summary.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    pose = json.load(stream)
if not (pose["masks_and_ground_truth_match"] and pose["tracked_hand_frames"] == 200
        and pose["absolute_mpjpe_change_mm"] < 0.1):
    sys.exit("Paired pose acceptance failed")
PY
```

Require 7/7 and 335/335 crops within max_abs ≤ 0.001 and rel_l2 ≤ 0.0001, complete CPU evidence for all 67 layers, and paired MPJPE change < 0.1 mm on the same 100 frames. Feature and backend evidence is in the analysis summary. The replay summary supplies pose and mask evidence. The analysis directory belongs to one attempt, including failures. Use a new directory for retries.

After correctness, repeat the [dedicated CPU timing protocol](../results/rb5-cpu-timing-2026-11-28.json) on EB5 with 30 warm-ups and three measured passes of 335. Ali and Vincent can check DSP access and matching INT8 artifacts in parallel. Run DSP smoke before formal accuracy and replay, with predeclared INT8 limits and actual layer evidence. Follow the same sequence for float GPU once OpenCL works. Each backend needs its own precision, layer mapping, limits and timing record.
