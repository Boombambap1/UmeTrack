# ORT INT8 proxy, not SNPE/DSP — no pass/fail

Float ONNX vs ONNX Runtime static INT8 (QDQ) encoder features on 67 evaluation crops (dev: 60, smoke: 7). Characterisation only: no tolerance, no pass/fail. The SNPE quantizer and Hexagon DSP arithmetic are different, so these numbers do not predict the D8 DSP result exactly.

## Setup

- Float model: `artifacts/encoder.onnx` sha256 `1e86586510d928febb2db643caaef6e13fc48e4e5dd236424422cd89f34fa483`
- INT8 model (not in git): `artifacts/int8_preview_368cal/encoder_int8_qdq.onnx` sha256 `d88c59b7501a9a83dd659c51e1681997a75567b116a69cc8aff5e92031e4942d`
- Quantization: onnxruntime 1.32.0 `quantize_static`, QDQ, activations QInt8, weights QInt8, per_channel=True, calibration MinMax
- Calibration: 368 crops from `manifests/calibration.csv` (training users user_15, user_16, user_17, user_18, user_20, user_22; no overlap with evaluation), crops sha256 `521538d6ebb849c6925aa4c25564950bb4b04d1673a752568ab9d35dd75d3184`
- Evaluation: 67 crops, batch 1, ORT CPU provider, 1 thread. D5 dev crops `artifacts/crops/crops_uint8.npy` sha256 `0a5e042d0a4971dac990164f433c9b89c3890070069b1ed5a3aaa4269a28e7f4`; Part A smoke crops from `artifacts/canonical/smoke-2026-11-21`, verified against the pinned chain (package manifest `manifest.json`)
- Quantized graph: Add 12, Conv 29, DequantizeLinear 101, MaxPool 1, QuantizeLinear 43

## Overall

| max_abs | mean_abs (MAE) | RMSE | rel_l2 |
| --- | --- | --- | --- |
| 9.5321e-02 | 4.7634e-03 | 6.5144e-03 | 3.0087e-02 |

Float feature range: min -0.6124, max 1.7979, mean 0.0848, std 0.1992 (span 2.4103). Worst max_abs is 3.95% of the span.

Per-crop spread: max_abs median 4.648e-02 / worst 9.532e-02, mean_abs median 4.747e-03 / worst 6.424e-03, rmse median 6.425e-03 / worst 9.231e-03, rel_l2 median 2.972e-02 / worst 4.298e-02
- dev: max_abs 9.5321e-02, rel_l2 3.0175e-02, worst per-crop rel_l2 4.2979e-02
- smoke: max_abs 6.0327e-02, rel_l2 2.9307e-02, worst per-crop rel_l2 3.1263e-02

## Per crop

| set | row | crop_id | max_abs | mean_abs (MAE) | RMSE | rel_l2 | mean brightness | frac at 0 | frac at 255 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 0 | `user_19-recording_00:000000:hand0:camera1` | 9.532e-02 | 5.045e-03 | 7.285e-03 | 3.416e-02 | 98.0 | 0.0000 | 0.0496 |
| dev | 1 | `user_19-recording_00:000000:hand0:camera2` | 5.766e-02 | 4.641e-03 | 6.461e-03 | 2.997e-02 | 80.3 | 0.1657 | 0.0085 |
| dev | 2 | `user_19-recording_00:000000:hand1:camera2` | 2.786e-02 | 4.160e-03 | 5.421e-03 | 2.538e-02 | 88.8 | 0.0000 | 0.0428 |
| dev | 3 | `user_19-recording_00:000001:hand0:camera1` | 5.411e-02 | 4.653e-03 | 6.338e-03 | 2.936e-02 | 97.1 | 0.0000 | 0.0501 |
| dev | 4 | `user_19-recording_00:000001:hand0:camera2` | 3.395e-02 | 4.256e-03 | 5.697e-03 | 2.615e-02 | 80.4 | 0.1615 | 0.0078 |
| dev | 5 | `user_19-recording_00:000001:hand1:camera2` | 3.033e-02 | 4.419e-03 | 5.935e-03 | 2.767e-02 | 88.3 | 0.0000 | 0.0418 |
| dev | 6 | `user_19-recording_00:000002:hand0:camera1` | 6.135e-02 | 4.169e-03 | 5.695e-03 | 2.610e-02 | 95.9 | 0.0000 | 0.0499 |
| dev | 7 | `user_19-recording_00:000002:hand0:camera2` | 5.750e-02 | 4.924e-03 | 6.824e-03 | 3.121e-02 | 80.1 | 0.1596 | 0.0080 |
| dev | 8 | `user_19-recording_00:000002:hand1:camera2` | 4.669e-02 | 4.543e-03 | 6.126e-03 | 2.857e-02 | 87.8 | 0.0000 | 0.0419 |
| dev | 9 | `user_19-recording_00:000003:hand0:camera1` | 5.504e-02 | 4.763e-03 | 6.548e-03 | 2.972e-02 | 93.1 | 0.0000 | 0.0494 |
| dev | 10 | `user_19-recording_00:000003:hand0:camera2` | 4.360e-02 | 4.681e-03 | 6.238e-03 | 2.876e-02 | 79.2 | 0.1562 | 0.0106 |
| dev | 11 | `user_19-recording_00:000003:hand1:camera2` | 2.434e-02 | 4.389e-03 | 5.691e-03 | 2.640e-02 | 86.9 | 0.0000 | 0.0403 |
| dev | 12 | `user_19-recording_00:000004:hand0:camera1` | 3.362e-02 | 5.010e-03 | 6.725e-03 | 3.004e-02 | 89.6 | 0.0000 | 0.0434 |
| dev | 13 | `user_19-recording_00:000004:hand0:camera2` | 5.311e-02 | 4.788e-03 | 6.398e-03 | 2.921e-02 | 77.3 | 0.1541 | 0.0137 |
| dev | 14 | `user_19-recording_00:000004:hand1:camera2` | 3.717e-02 | 4.972e-03 | 6.651e-03 | 3.058e-02 | 84.7 | 0.0000 | 0.0373 |
| dev | 15 | `user_19-recording_00:000005:hand0:camera1` | 4.582e-02 | 4.995e-03 | 6.761e-03 | 2.997e-02 | 86.8 | 0.0000 | 0.0404 |
| dev | 16 | `user_19-recording_00:000005:hand0:camera2` | 9.219e-02 | 6.073e-03 | 8.936e-03 | 4.112e-02 | 75.5 | 0.1531 | 0.0125 |
| dev | 17 | `user_19-recording_00:000005:hand1:camera2` | 4.130e-02 | 4.705e-03 | 6.308e-03 | 2.892e-02 | 82.8 | 0.0000 | 0.0329 |
| dev | 18 | `user_19-recording_00:000006:hand0:camera1` | 6.180e-02 | 4.718e-03 | 6.482e-03 | 2.871e-02 | 82.9 | 0.0000 | 0.0347 |
| dev | 19 | `user_19-recording_00:000006:hand0:camera2` | 5.179e-02 | 4.745e-03 | 6.243e-03 | 2.877e-02 | 72.9 | 0.1484 | 0.0128 |
| dev | 20 | `user_19-recording_00:000006:hand1:camera2` | 4.309e-02 | 4.972e-03 | 6.855e-03 | 3.086e-02 | 80.5 | 0.0000 | 0.0267 |
| dev | 21 | `user_19-recording_00:000007:hand0:camera1` | 3.916e-02 | 4.690e-03 | 6.192e-03 | 2.742e-02 | 80.7 | 0.0000 | 0.0277 |
| dev | 22 | `user_19-recording_00:000007:hand0:camera2` | 8.280e-02 | 6.070e-03 | 8.861e-03 | 4.029e-02 | 70.1 | 0.1556 | 0.0103 |
| dev | 23 | `user_19-recording_00:000007:hand1:camera2` | 4.346e-02 | 4.183e-03 | 5.562e-03 | 2.495e-02 | 79.5 | 0.0000 | 0.0219 |
| dev | 24 | `user_19-recording_00:000008:hand0:camera1` | 4.381e-02 | 4.666e-03 | 6.213e-03 | 2.764e-02 | 79.9 | 0.0000 | 0.0222 |
| dev | 25 | `user_19-recording_00:000008:hand0:camera2` | 4.545e-02 | 4.373e-03 | 5.842e-03 | 2.640e-02 | 68.2 | 0.1661 | 0.0086 |
| dev | 26 | `user_19-recording_00:000008:hand1:camera2` | 3.246e-02 | 4.178e-03 | 5.478e-03 | 2.431e-02 | 78.8 | 0.0000 | 0.0158 |
| dev | 27 | `user_19-recording_00:000009:hand0:camera1` | 5.544e-02 | 4.400e-03 | 6.030e-03 | 2.675e-02 | 78.7 | 0.0000 | 0.0179 |
| dev | 28 | `user_19-recording_00:000009:hand0:camera2` | 5.766e-02 | 4.953e-03 | 6.865e-03 | 3.137e-02 | 66.0 | 0.1757 | 0.0080 |
| dev | 29 | `user_19-recording_00:000009:hand1:camera2` | 2.555e-02 | 4.003e-03 | 5.062e-03 | 2.269e-02 | 77.6 | 0.0000 | 0.0122 |
| dev | 30 | `user_19-recording_00:000010:hand0:camera1` | 4.262e-02 | 4.747e-03 | 6.280e-03 | 2.836e-02 | 77.2 | 0.0000 | 0.0163 |
| dev | 31 | `user_19-recording_00:000010:hand0:camera2` | 5.936e-02 | 4.822e-03 | 6.655e-03 | 3.056e-02 | 64.0 | 0.1833 | 0.0063 |
| dev | 32 | `user_19-recording_00:000010:hand1:camera2` | 3.007e-02 | 4.162e-03 | 5.372e-03 | 2.440e-02 | 76.3 | 0.0000 | 0.0130 |
| dev | 33 | `user_19-recording_00:000011:hand0:camera1` | 5.785e-02 | 4.911e-03 | 6.802e-03 | 3.119e-02 | 75.4 | 0.0000 | 0.0165 |
| dev | 34 | `user_19-recording_00:000011:hand0:camera2` | 5.888e-02 | 5.242e-03 | 7.367e-03 | 3.552e-02 | 62.7 | 0.1798 | 0.0069 |
| dev | 35 | `user_19-recording_00:000011:hand1:camera2` | 3.261e-02 | 4.049e-03 | 5.155e-03 | 2.392e-02 | 74.7 | 0.0000 | 0.0135 |
| dev | 36 | `user_19-recording_00:000012:hand0:camera1` | 4.931e-02 | 5.084e-03 | 7.048e-03 | 3.229e-02 | 71.6 | 0.0000 | 0.0117 |
| dev | 37 | `user_19-recording_00:000012:hand0:camera2` | 3.755e-02 | 4.908e-03 | 6.658e-03 | 3.101e-02 | 58.0 | 0.1966 | 0.0075 |
| dev | 38 | `user_19-recording_00:000012:hand1:camera2` | 4.233e-02 | 4.413e-03 | 5.922e-03 | 2.695e-02 | 69.5 | 0.0000 | 0.0117 |
| dev | 39 | `user_19-recording_00:000013:hand0:camera1` | 3.995e-02 | 4.669e-03 | 6.148e-03 | 2.820e-02 | 69.4 | 0.0000 | 0.0094 |
| dev | 40 | `user_19-recording_00:000013:hand0:camera2` | 7.225e-02 | 6.424e-03 | 9.231e-03 | 4.298e-02 | 56.3 | 0.2039 | 0.0052 |
| dev | 41 | `user_19-recording_00:000013:hand1:camera2` | 3.658e-02 | 4.484e-03 | 5.956e-03 | 2.773e-02 | 66.8 | 0.0000 | 0.0094 |
| dev | 42 | `user_19-recording_00:000014:hand0:camera1` | 4.124e-02 | 4.501e-03 | 5.938e-03 | 2.694e-02 | 68.1 | 0.0000 | 0.0080 |
| dev | 43 | `user_19-recording_00:000014:hand0:camera2` | 4.423e-02 | 5.406e-03 | 7.344e-03 | 3.449e-02 | 54.7 | 0.2061 | 0.0052 |
| dev | 44 | `user_19-recording_00:000014:hand1:camera2` | 3.329e-02 | 5.129e-03 | 6.968e-03 | 3.310e-02 | 64.5 | 0.0000 | 0.0080 |
| dev | 45 | `user_19-recording_00:000015:hand0:camera1` | 2.379e-02 | 4.218e-03 | 5.371e-03 | 2.464e-02 | 67.5 | 0.0000 | 0.0075 |
| dev | 46 | `user_19-recording_00:000015:hand0:camera2` | 5.703e-02 | 4.834e-03 | 6.613e-03 | 3.119e-02 | 53.9 | 0.2075 | 0.0069 |
| dev | 47 | `user_19-recording_00:000015:hand1:camera2` | 5.451e-02 | 5.200e-03 | 7.240e-03 | 3.485e-02 | 62.9 | 0.0000 | 0.0076 |
| dev | 48 | `user_19-recording_00:000016:hand0:camera1` | 3.129e-02 | 4.264e-03 | 5.510e-03 | 2.533e-02 | 67.0 | 0.0000 | 0.0069 |
| dev | 49 | `user_19-recording_00:000016:hand0:camera2` | 4.648e-02 | 5.007e-03 | 6.661e-03 | 3.176e-02 | 53.2 | 0.2086 | 0.0066 |
| dev | 50 | `user_19-recording_00:000016:hand1:camera2` | 7.990e-02 | 4.899e-03 | 7.106e-03 | 3.462e-02 | 61.8 | 0.0000 | 0.0063 |
| dev | 51 | `user_19-recording_00:000017:hand0:camera1` | 4.879e-02 | 5.290e-03 | 7.316e-03 | 3.355e-02 | 67.0 | 0.0000 | 0.0085 |
| dev | 52 | `user_19-recording_00:000017:hand0:camera2` | 6.897e-02 | 5.315e-03 | 7.571e-03 | 3.602e-02 | 53.2 | 0.2081 | 0.0086 |
| dev | 53 | `user_19-recording_00:000017:hand1:camera2` | 5.095e-02 | 4.780e-03 | 6.586e-03 | 3.229e-02 | 61.7 | 0.0000 | 0.0064 |
| dev | 54 | `user_19-recording_00:000018:hand0:camera1` | 2.799e-02 | 4.451e-03 | 5.771e-03 | 2.650e-02 | 67.0 | 0.0000 | 0.0074 |
| dev | 55 | `user_19-recording_00:000018:hand0:camera2` | 4.721e-02 | 5.045e-03 | 6.971e-03 | 3.294e-02 | 53.1 | 0.2093 | 0.0063 |
| dev | 56 | `user_19-recording_00:000018:hand1:camera2` | 4.975e-02 | 4.947e-03 | 6.666e-03 | 3.250e-02 | 61.3 | 0.0000 | 0.0055 |
| dev | 57 | `user_19-recording_00:000019:hand0:camera1` | 3.278e-02 | 4.629e-03 | 6.103e-03 | 2.817e-02 | 67.2 | 0.0000 | 0.0071 |
| dev | 58 | `user_19-recording_00:000019:hand0:camera2` | 5.551e-02 | 4.877e-03 | 6.834e-03 | 3.239e-02 | 53.2 | 0.2095 | 0.0069 |
| dev | 59 | `user_19-recording_00:000019:hand1:camera2` | 5.231e-02 | 4.749e-03 | 6.425e-03 | 3.144e-02 | 61.3 | 0.0000 | 0.0061 |
| smoke | 0 | `user_19-recording_00:000000:hand0:camera1` | 6.033e-02 | 4.751e-03 | 6.493e-03 | 3.040e-02 | 96.3 | 0.0000 | 0.0005 |
| smoke | 1 | `user_19-recording_00:000000:hand0:camera2` | 5.826e-02 | 4.744e-03 | 6.615e-03 | 3.068e-02 | 78.8 | 0.1657 | 0.0004 |
| smoke | 2 | `user_19-recording_00:000000:hand1:camera2` | 2.480e-02 | 4.237e-03 | 5.562e-03 | 2.600e-02 | 87.0 | 0.0000 | 0.0004 |
| smoke | 3 | `user_23-recording_00:000000:hand0:camera1` | 4.781e-02 | 5.167e-03 | 7.019e-03 | 2.856e-02 | 49.1 | 0.0000 | 0.0000 |
| smoke | 4 | `user_23-recording_00:000000:hand0:camera2` | 3.051e-02 | 4.637e-03 | 6.092e-03 | 3.126e-02 | 46.9 | 0.0000 | 0.0000 |
| smoke | 5 | `user_23-recording_00:000000:hand1:camera1` | 3.241e-02 | 4.226e-03 | 5.646e-03 | 3.037e-02 | 48.7 | 0.0000 | 0.0000 |
| smoke | 6 | `user_23-recording_00:000000:hand1:camera2` | 5.124e-02 | 4.790e-03 | 6.405e-03 | 2.845e-02 | 49.5 | 0.0000 | 0.0000 |

## Error vs brightness / saturation (67 crops)

| pair | Pearson r (p) | Spearman rho (p) |
| --- | --- | --- |
| rel_l2~mean_brightness | -0.340 (0.0048) | -0.410 (0.00056) |
| rel_l2~frac_0 | +0.464 (7.7e-05) | +0.441 (0.00018) |
| rel_l2~frac_255 | -0.194 (0.12) | -0.322 (0.0079) |
| max_abs~mean_brightness | -0.002 (0.99) | -0.074 (0.55) |
| max_abs~frac_0 | +0.370 (0.0021) | +0.414 (0.00049) |
| max_abs~frac_255 | +0.019 (0.88) | -0.072 (0.56) |
