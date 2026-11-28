# INT8 lane (Part B), summary

Status: in progress. The sections below are filled in phase by phase.

## Calibration-set rule: no tuning on test data

Declared 2026-11-28, before the edge-crop screen results and before any validation run.

**Test data never drives a decision.**
- Our 60 dev crops (user_19 recording_00 frames 0–19) and Part A's 7 smoke crops are all inside Part A's
  formal evaluation set (user_19/user_23 recording_00 frames 0–49).
- They are never used for calibration, and they never drive a calibration-set decision.
- Proxy numbers on them are reported **for information only**.

**Target edge share.**
- An *edge crop* is a crop that samples outside the source image on more than 5% of its pixels (zero
  padding).
- It is found with `scripts/screen_edge_crops.py`: upstream crop placement on a constant 255 image.
- The target share of edge crops in the calibration set equals the **natural rate**: the pooled edge-crop
  rate over the 10 screened training recordings (recording_00 of users 24, 25, 26, 27, 28, 30, 31, 32, 33,
  35), with frame stride 5 and the cameras/hands the tracker selects.
- The number of edge crops to add, `n_add`, is the smallest count that brings
  `(existing_edge + n_add) / (368 + n_add)` up to the natural rate. The 368-crop set already contains 8 edge
  crops.

**Which recordings.** Screened recordings are ranked by their number of edge crops.
- The top 2 go to **calibration**. Their edge crops are added, evenly spaced over their edge frames, and
  both hands are kept as they occur.
- The next 2 go to a **validation hold-out**: users not used for calibration and not in any test split.
- Ties are broken by user ID.

**Validation set.**
- About 24 crops from the 2 hold-out recordings: about 12 edge and about 12 non-edge.
- Each group is evenly spaced over its frames.
- It is used only to compare calibration sets.
- Its frames never enter calibration, which is asserted by (clip, frame).

**Decision** (ORT INT8 proxy, per-crop rel_l2 on the validation set, candidate = 368 + edge vs
baseline = 368).

Keep the candidate only if **all three** hold:
1. the median rel_l2 over validation **edge** crops is lower with the candidate;
2. the median rel_l2 over validation **non-edge** crops is not higher by more than 2% (relative);
3. the worst per-crop rel_l2 over the whole validation set is not higher.

Otherwise keep the 368-crop set. The rule and its thresholds are not changed after seeing results.

## Edge-crop screen and decision

Run on 2026-11-28 with `scripts/screen_edge_crops.py` (labels only; no video needed for the screen). The
summary is in `results/int8/edge_screen.json`; per-crop detail is in `results/raw/int8/edge_screen_detail.json`
(sha256 `4c66bc8277e4b1e4d79c2e5893c23fad70534a4af78446b2c419fa275dde8353`); the log is
`results/raw/int8/screen_edge_crops.log`.

- **Downloads:** 10 label jsons, each verified against its pinned git blob (UmeTrack_data `355df534`).
- **Method check:** the labels-only padded fraction was compared with the zero-pixel fraction of the real
  video crops on user_15 and user_16 recording_00 (stride 5). The edge sets are identical (9/9 and 7/7
  crops), with a maximum absolute difference in fraction of 0.0005.

| Recording (training) | Crops | Edge crops (> 5% padding) | Rate | Where |
| --- | --- | --- | --- | --- |
| user_24 rec_00 (right hand only) | 182 | 1 | 0.5% | hand1/camera2, frame 100 |
| user_25 rec_00 | 364 | 0 | 0% | |
| user_26 rec_00 | 364 | 0 | 0% | |
| user_27 rec_00 | 364 | 19 | 5.2% | hand1/camera1, frames 90–365 |
| user_28 rec_00 | 364 | 0 | 0% | max padding 4.8% |
| user_30 rec_00 | 364 | 0 | 0% | |
| user_31 rec_00 | 358 | 0 | 0% | |
| user_32 rec_00 (right hand only) | 176 | 10 | 5.7% | hand1, camera1 ×3 / camera2 ×7 |
| user_33 rec_00 | 364 | 0 | 0% | |
| user_35 rec_00 | 364 | 0 | 0% | |
| **Pooled** | **3264** | **30** | **0.92%** | all hand1 (22 on camera1, 8 on camera2) |

**Decision under the rule: keep the 368-crop set; add nothing.**
- The natural edge rate is 0.92%. The 368-crop set already has 8 edge crops (2.17%), above the target, so
  `n_add = 0`.
- No candidate set exists, so no mp4 was downloaded, no validation hold-out was built, and the decision rule
  was not needed.
- The dev crops' edge share (20 of 60, 33%) is far above the natural training rate. It reflects one testing
  clip (user_19, hand0/camera2, frames 0–19) and is not used to change the calibration set.
- Error per edge bucket goes into the INT8 acceptance proposal as a **diagnostic** (see
  `docs/int8-acceptance-proposal.md`), not as a tuning signal.

Information only (these are test data and never drove the decision): with the ORT INT8 proxy, dev edge crops
have median rel_l2 3.12e-2 vs 2.85e-2 for non-edge crops, and Pearson r = +0.46 between rel_l2 and the
fraction of pixels at 0 (`results/int8/ort_proxy_368cal/summary.md`).

## Phase 3: SNPE quantization (conversion host, QAIRT 2.33.2.250410, build 250410134701_117956)

**Inputs**
- **Calibration set:** all 368 raws, NHWC `[1,96,96,1]` float32. They were re-verified on the host before use:
  369 of 369 lines of `manifests/calibration_raw.sha256` passed `sha256sum -c`, and `inputs/` held exactly 368 files.
- **Input list:** the tool's help asks for absolute paths, so the verified `input_list.txt` (`12723b83…`) was
  rewritten to `input_list_abs.txt` with the prefix `$HOME/umetrack_b/int8/` (sha256 `831373a2…4dc055`;
  368 lines, every path checked to exist).
- **Float model:** `encoder_float.dlc`, sha256 `d0342d35a65f9de43967ffc1d2f6bfb2356e92b80b3dacd35bf57e5bf1572f7e`,
  verified on the host.

**Command:** built from the real `snpe-dlc-quantize --help` (sha256 `2f7e4eac3d3031553b704577b33c0f52bb2fc601fb574d9d0885372850dfcf3d`).
Release defaults only; no optional flags.

```
snpe-dlc-quantize --input_dlc=$HOME/umetrack_b/conversion/encoder_float.dlc \
  --input_list=$HOME/umetrack_b/int8/input_list_abs.txt --output_dlc=$HOME/umetrack_b/int8/encoder_int8.dlc
```

**Run**
- Exit 0, and the log shows 368 calibration passes on the QNN CPU backend.
- Warnings: only "Unable to find a device with NetRunDeviceKeyDefault" and "Profile Logger … doesn't exist" (5
  lines). Neither concerns the quantization.
- Deviation: `snpe-dlc-quantize --version` on its own exits with "Missing required argument", so no separate
  version string was captured. The DLC records converter version `2.33.2.250410134701_117956`.

**Quantizer settings recorded in the DLC** (`snpe-dlc-info`):
- `snpe-dlc-quant`, with `use_per_channel_quantization=false`, `axis_quant=false`, `algorithms=[]`;
- every bitwidth, quantizer, calibration and schema option left at its default (`[]`);
- `use_enhanced_quantizer=false`.

**`encoder_int8.dlc`** (not in Git; `artifacts/encoder_int8.dlc` on the Mac):

| Item | Value |
| --- | --- |
| Size | 3,840,741 bytes |
| sha256 (host and Mac re-hash agree) | `c56fd53866eed2eef2bd5ed7515289d5d55f19f523408da67a809bf7f9cffcff` |
| Graph | 67 layers: Conv2d, ElementWiseNeuron (ReLU), Eltwise_Binary (Add), Pool. Every layer lists runtimes A D G C (dlc-info notes this column assumes a Snapdragon 855 target). 3,769,928 parameters, 484M MACs. |
| Encodings | 126, all 8-bit (`uFxp_8`): 29 conv weights, 29 biases (8-bit, the default `bias_bitwidth`), and the input plus every layer output (activations). Weights are per-tensor and asymmetric (for example the first conv1 weight: min −0.6906, max 1.0882, offset −99). |
| Input | `crops` `[1,96,96,1]` NHWC, `uFxp_8`, min 0, max 1, scale 1/255 (0.0039215689), offset 0. Our `uint8/255` crops are exactly representable, so quantizing the input loses nothing. |
| Output | `features` `[1,6,6,72]` NHWC, `uFxp_8`, min −0.6309, max 2.0064, scale 0.0103425, offset −61. One output step is ≈0.0103, so rounding alone allows up to ≈0.0052 abs error per value. The float dev features span [−0.6124, 1.7979], inside this range. |

**Logs:** `results/raw/int8/host_logs/` (ignored); sha256 values:

| File | sha256 |
| --- | --- |
| quantize_cmd.txt | `8ba5f2df757fdac0cef33eae2b570afb9f5d3aa727003ab40a74ff637d2132b2` |
| quantize.log | `cb39468db0172bc1d7ebc9cdfa1ca4ad3f17597589464caa5c42a21007cfc702` |
| quantize.exit (`exit=0`) | `19eaf43821a7660ec323a87c8457bf74823beb296c39f5e01aa8a683aa50f061` |
| dlc_info_int8.txt (`-d` output identical) | `ec2fd090b9fec2f5dda5dc80d6a364774bea349d9d6194d2202fc7c47e3f46c9` |
| input_list_abs.sha256 | `405c4d9affab8490db71563230a112892a2399eef7c5026a7df705245dbf5006` |
| calibration_raw.check.txt | `17a1ebab4c41f94fb2f72a577d3d08e324e2bd5ffa3682aa6b15a9e567ecd239` |
| snpe-dlc-quantize.help.txt | `2f7e4eac3d3031553b704577b33c0f52bb2fc601fb574d9d0885372850dfcf3d` |

## ORT INT8 proxy, not SNPE/DSP: per-channel vs per-tensor weights (368-crop calibration)

Information only. The dev and smoke crops are test data and drive no decision.

SNPE's default is per-tensor weights, so the proxy was re-run with `--per-tensor`. The proxy still differs from
SNPE in other ways:
- ORT uses signed int8 activations and int32 biases;
- SNPE uses asymmetric uint8 activations and **8-bit biases**.

| Weights | Dev max_abs | Dev rel_l2 | Dev worst per-crop rel_l2 | Smoke max_abs | Smoke rel_l2 | Smoke worst per-crop rel_l2 |
| --- | --- | --- | --- | --- | --- | --- |
| Per-channel (`results/int8/ort_proxy_368cal/`) | 9.53e-2 | 3.02e-2 | 4.30e-2 | 6.03e-2 | 2.93e-2 | 3.13e-2 |
| Per-tensor (`results/int8/ort_proxy_368cal_per_tensor/`) | 8.49e-2 | 3.09e-2 | 3.86e-2 | 6.48e-2 | 3.10e-2 | 3.50e-2 |

In this proxy, per-tensor and per-channel weights give similar error. Per-tensor is about 2–6% higher in rel_l2,
with a mixed picture on max_abs. The rel_l2 ~ fraction-at-0 correlation is similar for both (+0.43 vs +0.46).

## Candidate follow-ups for the SNPE model (not run)

All of these are flags listed by this release's `snpe-dlc-quantize --help`. They would only be tried after an
agreed acceptance criterion exists, and the choice would be judged on training-user validation crops, never on
dev, smoke or formal crops.

Listed in priority order:
1. `--bias_bitwidth=32`. The default biases here are 8-bit, which is the most likely accuracy cost. The help says
   32-bit biases "may sometimes provide a small improvement in accuracy".
2. `--use_per_channel_quantization`, which applies per-axis to Conv, Deconv and FC. The SDK docs
   (`quantized_models.html`) say per-channel encodings are for weight inputs to Conv consumers and "must use
   symmetric representation".
3. `--act_quantizer_calibration` / `--param_quantizer_calibration` = sqnr | entropy | mse | percentile
   (`--percentile_calibration_value`).
4. `--param_quantizer` / `--act_quantizer enhanced` (the help describes it for long-tailed distributions).
5. `--algorithms=cle` (cross-layer equalization).

Not applicable: `--act_bitwidth=16`, which the help says is "only supported by the HTA currently" for 8w/16a, so it is not
  applicable to the V66 DSP.

**Is per-channel supported on the V66 DSP runtime?**
- [E] The SDK docs found here don't say explicitly whether the V66 DSP runtime supports per-channel (axis)
  quantized DLCs.
- [E] The one direct mention is an older release-note bug fix: "SNPE DSP: Fix axis quantization not adding all the
  fixedPointParam of output to bufferDeltas" (`ReleaseNotes.txt`).
- [I] This suggests the DSP runtime handles axis-quantized DLCs in some form, but it is not a statement of V66
  support.
- This has to be confirmed on eb5 (pending its readiness check): run a per-channel DLC on the DSP runtime and check
  that the per-layer runtime is DSP, with no CPU fallback.
