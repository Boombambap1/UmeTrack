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
