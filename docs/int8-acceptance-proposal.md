# Agreed INT8 DSP acceptance criteria

Steven and Ali agreed on these criteria on **2026-11-28**, before the formal DSP comparison. The limits are
recorded in `configs/experiment.yaml` under `tolerances.dsp_int8_vs_reference` and `tolerances.dsp_int8_pose`.

## Reference and test inputs

- Use Part A's seven frozen smoke crops and 335 frozen formal crops. The formal set covers frames 0–49 of
  `user_19/recording_00` and `user_23/recording_00`.
- Use the frozen Mac float encoder features and paired Mac pose replay. The paired baseline MPJPE is **8.961398 mm**.
- Record the exact model and runtime hashes. The initial candidate is the release-default
  `encoder_int8.dlc`, SHA256 `c56fd53866eed2eef2bd5ed7515289d5d55f19f523408da67a809bf7f9cffcff`.
  Verify the model and runtime pairing before deployment. [Calibration and conversion record](../results/int8/summary.md)

## Pass/fail

| Check | Required result |
| --- | --- |
| Backend | Positive DSP evidence for every layer in the deployed graph. Missing runtime evidence, mixed execution or CPU fallback fails the pure DSP check. |
| Output format and identity | Each frozen crop produces exactly 10,368 bytes of finite float32 features. Confirm NHWC and transpose explicitly to NCHW. Verify crop identity and order against the pinned package. |
| Gross feature error | Every crop has `max_abs ≤ 0.5` and `rel_l2 ≤ 0.10` against its frozen reference feature tensor. |
| Coverage | The candidate and paired reference score the identical set of hand-frame pairs. |
| Pose accuracy | Absolute paired MPJPE change is **strictly under 0.5 mm**. This is the primary accuracy criterion. |

The feature checks catch gross layout, scale and output errors. Report MAE, RMSE, direct joint displacement, and
errors by padding and brightness as diagnostics. The host CPU runs and ORT proxy provide context for expected
feature differences. [Host and proxy results](../results/int8/summary.md)

## Run order

1. Run the seven-crop smoke check for backend, output format and gross feature errors.
2. After smoke passes, run all 335 formal crops and paired pose replay once per agreed model.
3. Choose any follow-up quantization variant before its formal run using training-user hold-out crops.
   Hold-out users must be disjoint from calibration and all test splits.
4. Measure timing separately. Exclude warm-up and record model load, I/O and compute separately. Label any
   per-frame estimate as derived serial encoder cost.
