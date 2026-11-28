# INT8 (DSP) acceptance criteria: DRAFT for agreement with Steven

**Status: proposed, pending agreement.** Nothing here is a criterion yet, and none of it is in
`configs/experiment.yaml`. Once Part A and Part B agree on the criteria, they are declared there under a new key
(for example `tolerances.int8_dsp_vs_reference` and `tolerances.int8_dsp_pose`), **before** any formal DSP
comparison runs. After that they are never loosened.

## What is being judged

| Item | Detail |
| --- | --- |
| Model | `encoder_int8.dlc`, sha256 `c56fd53866eed2eef2bd5ed7515289d5d55f19f523408da67a809bf7f9cffcff` (release-default `snpe-dlc-quantize` on the 368-crop training-user calibration set; `results/int8/summary.md`), or a successor agreed under "Model changes" below |
| Run | eb5 DSP runtime (pending readiness check), unsigned PD; float32 outputs, explicit NHWC → NCHW transpose |
| Reference | Part A's frozen float reference features (same identity as `tolerances.rb5_cpu_vs_reference`), and Part A's paired float pose replay (MPJPE 8.961398 mm, as in `tolerances.rb5_cpu_pose`) |
| Crops | Part A's frozen formal set (335 crops, user_19/user_23 recording_00 frames 0–49) and the 7-crop smoke subset |

## Why the float-CPU limits don't carry over

The agreed CPU limits are max_abs ≤ 1e-3 and per-crop rel_l2 ≤ 1e-4. They check that the same float math gives
the same answer.

INT8 changes the features by design:
- The output quantization step alone is about 0.0103, so rounding allows up to about 0.005 abs error per value.
- Orientation numbers, which are **not** DSP results and were never used to tune anything:

  | Source | max_abs | rel_l2 |
  | --- | --- | --- |
  | ORT INT8 proxy, dev crops | 8.5e-2 to 9.5e-2 | 3.0e-2 to 3.1e-2 |
  | Host CPU, dequantized | 4.3e-2 | 1.5e-2 |
  | Host CPU `--enable_cpu_fxp` (fixed point not confirmed) | 1.2e-1 | 3.8e-2 |

So feature-level pass/fail can only catch **gross** failures: a wrong layout, scale, input encoding, broken
skel, or a wrong DLC. Whether INT8 is acceptable is a **pose** question.

## Proposed split: pass/fail vs diagnostic

| Metric | Proposed role | Options (A = recommended) | Rationale |
| --- | --- | --- | --- |
| **Backend** | **pass/fail** | Pure DSP on every layer (per-layer runtime evidence from `snpe-diagview`); any CPU fallback or mixed execution fails, as required by CLAUDE.md | A silent fallback measures the wrong thing |
| **Output format** | **pass/fail** | 10,368-byte float32 per crop, all values finite, crop identity verified through the pinned chain | Same contract as the CPU run |
| **Feature max_abs** (all crops) | pass/fail, gross only | **A:** ≤ 0.5. **B:** none (diagnostic only). **C:** ≤ k × the host fxp diagnostic | A catches layout/scale bugs (a wrong-layout control gave max_abs 2.03) and stays far above INT8 noise. C would tie the limit to host numbers measured on dev crops, which are test data, so C is not recommended |
| **Feature rel_l2 per crop** (every crop) | pass/fail, gross only | **A:** ≤ 0.10. **B:** ≤ 0.20. **C:** none | The wrong-layout control gave rel_l2 1.285, and INT8 noise is about 0.03–0.05. A leaves about 2× headroom over the worst noise seen so far without hiding a broken run |
| **MAE, RMSE** (features) | diagnostic | report overall and per crop | Useful for comparing model variants; no fixed meaning for pose |
| **\|ΔMPJPE\|** vs paired 8.961398 mm | **pass/fail, primary** | **A:** < 0.5 mm. **B:** < 5% relative (0.45 mm). **C:** < 0.1 mm (the CPU limit). **D:** one-sided (INT8 no worse than float + 0.5 mm) | C is the float-equivalence limit and likely too strict for INT8. A or B: about 5% of the baseline error, still well below the error itself. D allows INT8 to be slightly better by chance |
| **Coverage** (frames / hands tracked, vs the paired float replay) | **pass/fail** | **A:** identical set of tracked (frame, hand). **B:** ≥ 99% of the float replay's tracked pairs | Losing tracks changes what MPJPE averages over, so the MPJPE comparison is only fair with matched coverage |
| **Direct joint displacement** (INT8 replay vs float replay, per joint) | diagnostic | report median, p95 and max (mm), per hand | Shows where the pose moves, even when the MPJPE change is small |
| **Error by edge-crop bucket** (padding > 5%) and by brightness | diagnostic | report per-crop rel_l2 vs padding fraction and brightness, as in the ORT proxy | The proxy found error rising with padding (r ≈ +0.46). We record it, and never tune on it |

## Process proposals (also pending agreement)

1. **Order:** run the 7-crop smoke set first (backend, format and gross feature checks only). Then run the 335
   formal crops plus the paired pose replay **once** per agreed model.
2. **Model changes:** follow-ups such as `--bias_bitwidth=32`, per-channel quantization or other calibration
   methods are chosen **before** the formal run, using training-user hold-out crops only. Users must not be in
   calibration or in any test split, and the ORT proxy and/or host runs can be used. Dev, smoke and formal crops
   never drive the choice. If a follow-up replaces the release-default DLC, the formal run is done on the replacement
   only; it is not repeated across variants.
3. **Timing** is separate from correctness, as for the CPU: warm-up excluded, median reported, and model load, I/O
   and compute kept apart. Per-frame numbers are labelled "estimated serial encoder cost per frame".
4. **Reporting:** every run records requested vs actual backend, raw logs alongside the summary, and the exact DLC
   and runtime-bundle hashes.

## Open questions for Steven

- Which MPJPE option: A (0.5 mm absolute), B (5% relative) or D (one-sided)?
- Coverage: identical set, or ≥ 99%?
- Is the paired 8.961398 mm still the right baseline for eb5? It's the RB5 CPU lane's paired reference; the replay
  is the same Mac-side pipeline, so it should not depend on the board.
- Should the gross feature limits (max_abs 0.5, rel_l2 0.10) be pass/fail, or only a "stop and inspect" trigger?
