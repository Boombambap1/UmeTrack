# ORT INT8 proxy, not SNPE/DSP — no pass/fail

Float ONNX vs ONNX Runtime static INT8 (QDQ) encoder features on 67 evaluation crops (dev: 60, smoke: 7). Characterisation only: no tolerance, no pass/fail. The SNPE quantizer and Hexagon DSP arithmetic are different, so these numbers do not predict the D8 DSP result exactly.

## Setup

- Float model: `artifacts/encoder.onnx` sha256 `1e86586510d928febb2db643caaef6e13fc48e4e5dd236424422cd89f34fa483`
- INT8 model (not in git): `artifacts/int8_preview_368cal_per_tensor/encoder_int8_qdq.onnx` sha256 `e8099301bdd92c9270815cf08f5226b94c5b20799fc90c65442bbdfdb3796562`
- Quantization: onnxruntime 1.32.0 `quantize_static`, QDQ, activations QInt8, weights QInt8, per_channel=False, calibration MinMax
- Calibration: 368 crops from `manifests/calibration.csv` (training users user_15, user_16, user_17, user_18, user_20, user_22; no overlap with evaluation), crops sha256 `521538d6ebb849c6925aa4c25564950bb4b04d1673a752568ab9d35dd75d3184`
- Evaluation: 67 crops, batch 1, ORT CPU provider, 1 thread. D5 dev crops `artifacts/crops/crops_uint8.npy` sha256 `0a5e042d0a4971dac990164f433c9b89c3890070069b1ed5a3aaa4269a28e7f4`; Part A smoke crops from `artifacts/canonical/smoke-2026-11-21`, verified against the pinned chain (package manifest `manifest.json`)
- Quantized graph: Add 12, Conv 29, DequantizeLinear 101, MaxPool 1, QuantizeLinear 43

## Overall

| max_abs | mean_abs (MAE) | RMSE | rel_l2 |
| --- | --- | --- | --- |
| 8.4888e-02 | 5.0204e-03 | 6.6914e-03 | 3.0905e-02 |

Float feature range: min -0.6124, max 1.7979, mean 0.0848, std 0.1992 (span 2.4103). Worst max_abs is 3.52% of the span.

Per-crop spread: max_abs median 4.413e-02 / worst 8.489e-02, mean_abs median 4.978e-03 / worst 6.192e-03, rmse median 6.639e-03 / worst 8.294e-03, rel_l2 median 3.060e-02 / worst 3.862e-02
- dev: max_abs 8.4888e-02, rel_l2 3.0895e-02, worst per-crop rel_l2 3.8615e-02
- smoke: max_abs 6.4771e-02, rel_l2 3.0990e-02, worst per-crop rel_l2 3.4951e-02

## Per crop

| set | row | crop_id | max_abs | mean_abs (MAE) | RMSE | rel_l2 | mean brightness | frac at 0 | frac at 255 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 0 | `user_19-recording_00:000000:hand0:camera1` | 3.024e-02 | 4.606e-03 | 6.010e-03 | 2.818e-02 | 98.0 | 0.0000 | 0.0496 |
| dev | 1 | `user_19-recording_00:000000:hand0:camera2` | 4.248e-02 | 4.950e-03 | 6.400e-03 | 2.968e-02 | 80.3 | 0.1657 | 0.0085 |
| dev | 2 | `user_19-recording_00:000000:hand1:camera2` | 5.432e-02 | 4.679e-03 | 6.237e-03 | 2.920e-02 | 88.8 | 0.0000 | 0.0428 |
| dev | 3 | `user_19-recording_00:000001:hand0:camera1` | 5.213e-02 | 5.159e-03 | 6.844e-03 | 3.171e-02 | 97.1 | 0.0000 | 0.0501 |
| dev | 4 | `user_19-recording_00:000001:hand0:camera2` | 7.241e-02 | 5.148e-03 | 6.982e-03 | 3.205e-02 | 80.4 | 0.1615 | 0.0078 |
| dev | 5 | `user_19-recording_00:000001:hand1:camera2` | 3.178e-02 | 4.710e-03 | 6.119e-03 | 2.853e-02 | 88.3 | 0.0000 | 0.0418 |
| dev | 6 | `user_19-recording_00:000002:hand0:camera1` | 3.673e-02 | 5.101e-03 | 6.748e-03 | 3.092e-02 | 95.9 | 0.0000 | 0.0499 |
| dev | 7 | `user_19-recording_00:000002:hand0:camera2` | 8.261e-02 | 4.766e-03 | 6.765e-03 | 3.094e-02 | 80.1 | 0.1596 | 0.0080 |
| dev | 8 | `user_19-recording_00:000002:hand1:camera2` | 3.208e-02 | 4.835e-03 | 6.389e-03 | 2.979e-02 | 87.8 | 0.0000 | 0.0419 |
| dev | 9 | `user_19-recording_00:000003:hand0:camera1` | 4.962e-02 | 4.795e-03 | 6.413e-03 | 2.910e-02 | 93.1 | 0.0000 | 0.0494 |
| dev | 10 | `user_19-recording_00:000003:hand0:camera2` | 3.815e-02 | 4.654e-03 | 5.979e-03 | 2.757e-02 | 79.2 | 0.1562 | 0.0106 |
| dev | 11 | `user_19-recording_00:000003:hand1:camera2` | 6.357e-02 | 4.960e-03 | 6.774e-03 | 3.143e-02 | 86.9 | 0.0000 | 0.0403 |
| dev | 12 | `user_19-recording_00:000004:hand0:camera1` | 4.430e-02 | 4.797e-03 | 6.293e-03 | 2.811e-02 | 89.6 | 0.0000 | 0.0434 |
| dev | 13 | `user_19-recording_00:000004:hand0:camera2` | 5.566e-02 | 4.944e-03 | 6.536e-03 | 2.984e-02 | 77.3 | 0.1541 | 0.0137 |
| dev | 14 | `user_19-recording_00:000004:hand1:camera2` | 5.440e-02 | 4.761e-03 | 6.383e-03 | 2.935e-02 | 84.7 | 0.0000 | 0.0373 |
| dev | 15 | `user_19-recording_00:000005:hand0:camera1` | 8.489e-02 | 4.908e-03 | 6.872e-03 | 3.047e-02 | 86.8 | 0.0000 | 0.0404 |
| dev | 16 | `user_19-recording_00:000005:hand0:camera2` | 3.224e-02 | 4.798e-03 | 6.287e-03 | 2.893e-02 | 75.5 | 0.1531 | 0.0125 |
| dev | 17 | `user_19-recording_00:000005:hand1:camera2` | 3.525e-02 | 4.766e-03 | 6.295e-03 | 2.886e-02 | 82.8 | 0.0000 | 0.0329 |
| dev | 18 | `user_19-recording_00:000006:hand0:camera1` | 8.337e-02 | 5.248e-03 | 7.216e-03 | 3.196e-02 | 82.9 | 0.0000 | 0.0347 |
| dev | 19 | `user_19-recording_00:000006:hand0:camera2` | 5.949e-02 | 4.803e-03 | 6.452e-03 | 2.973e-02 | 72.9 | 0.1484 | 0.0128 |
| dev | 20 | `user_19-recording_00:000006:hand1:camera2` | 4.917e-02 | 5.066e-03 | 6.978e-03 | 3.142e-02 | 80.5 | 0.0000 | 0.0267 |
| dev | 21 | `user_19-recording_00:000007:hand0:camera1` | 7.401e-02 | 5.199e-03 | 7.260e-03 | 3.215e-02 | 80.7 | 0.0000 | 0.0277 |
| dev | 22 | `user_19-recording_00:000007:hand0:camera2` | 7.274e-02 | 5.125e-03 | 6.898e-03 | 3.136e-02 | 70.1 | 0.1556 | 0.0103 |
| dev | 23 | `user_19-recording_00:000007:hand1:camera2` | 3.487e-02 | 5.075e-03 | 6.753e-03 | 3.028e-02 | 79.5 | 0.0000 | 0.0219 |
| dev | 24 | `user_19-recording_00:000008:hand0:camera1` | 6.258e-02 | 5.236e-03 | 7.127e-03 | 3.170e-02 | 79.9 | 0.0000 | 0.0222 |
| dev | 25 | `user_19-recording_00:000008:hand0:camera2` | 7.046e-02 | 5.107e-03 | 6.989e-03 | 3.159e-02 | 68.2 | 0.1661 | 0.0086 |
| dev | 26 | `user_19-recording_00:000008:hand1:camera2` | 4.946e-02 | 4.751e-03 | 6.245e-03 | 2.770e-02 | 78.8 | 0.0000 | 0.0158 |
| dev | 27 | `user_19-recording_00:000009:hand0:camera1` | 5.862e-02 | 5.007e-03 | 6.641e-03 | 2.946e-02 | 78.7 | 0.0000 | 0.0179 |
| dev | 28 | `user_19-recording_00:000009:hand0:camera2` | 4.603e-02 | 5.074e-03 | 6.697e-03 | 3.060e-02 | 66.0 | 0.1757 | 0.0080 |
| dev | 29 | `user_19-recording_00:000009:hand1:camera2` | 4.046e-02 | 5.085e-03 | 6.594e-03 | 2.955e-02 | 77.6 | 0.0000 | 0.0122 |
| dev | 30 | `user_19-recording_00:000010:hand0:camera1` | 6.238e-02 | 4.927e-03 | 6.757e-03 | 3.050e-02 | 77.2 | 0.0000 | 0.0163 |
| dev | 31 | `user_19-recording_00:000010:hand0:camera2` | 4.838e-02 | 5.071e-03 | 6.794e-03 | 3.120e-02 | 64.0 | 0.1833 | 0.0063 |
| dev | 32 | `user_19-recording_00:000010:hand1:camera2` | 3.112e-02 | 4.896e-03 | 6.411e-03 | 2.911e-02 | 76.3 | 0.0000 | 0.0130 |
| dev | 33 | `user_19-recording_00:000011:hand0:camera1` | 3.637e-02 | 4.857e-03 | 6.364e-03 | 2.918e-02 | 75.4 | 0.0000 | 0.0165 |
| dev | 34 | `user_19-recording_00:000011:hand0:camera2` | 3.528e-02 | 5.323e-03 | 6.973e-03 | 3.361e-02 | 62.7 | 0.1798 | 0.0069 |
| dev | 35 | `user_19-recording_00:000011:hand1:camera2` | 3.355e-02 | 4.979e-03 | 6.565e-03 | 3.046e-02 | 74.7 | 0.0000 | 0.0135 |
| dev | 36 | `user_19-recording_00:000012:hand0:camera1` | 4.401e-02 | 5.493e-03 | 7.330e-03 | 3.358e-02 | 71.6 | 0.0000 | 0.0117 |
| dev | 37 | `user_19-recording_00:000012:hand0:camera2` | 4.264e-02 | 5.590e-03 | 7.556e-03 | 3.520e-02 | 58.0 | 0.1966 | 0.0075 |
| dev | 38 | `user_19-recording_00:000012:hand1:camera2` | 3.322e-02 | 4.906e-03 | 6.464e-03 | 2.941e-02 | 69.5 | 0.0000 | 0.0117 |
| dev | 39 | `user_19-recording_00:000013:hand0:camera1` | 6.679e-02 | 5.045e-03 | 6.824e-03 | 3.130e-02 | 69.4 | 0.0000 | 0.0094 |
| dev | 40 | `user_19-recording_00:000013:hand0:camera2` | 4.780e-02 | 6.192e-03 | 8.294e-03 | 3.862e-02 | 56.3 | 0.2039 | 0.0052 |
| dev | 41 | `user_19-recording_00:000013:hand1:camera2` | 3.505e-02 | 4.627e-03 | 6.000e-03 | 2.794e-02 | 66.8 | 0.0000 | 0.0094 |
| dev | 42 | `user_19-recording_00:000014:hand0:camera1` | 4.254e-02 | 4.936e-03 | 6.495e-03 | 2.947e-02 | 68.1 | 0.0000 | 0.0080 |
| dev | 43 | `user_19-recording_00:000014:hand0:camera2` | 3.686e-02 | 5.410e-03 | 7.130e-03 | 3.349e-02 | 54.7 | 0.2061 | 0.0052 |
| dev | 44 | `user_19-recording_00:000014:hand1:camera2` | 5.033e-02 | 5.282e-03 | 7.194e-03 | 3.417e-02 | 64.5 | 0.0000 | 0.0080 |
| dev | 45 | `user_19-recording_00:000015:hand0:camera1` | 3.290e-02 | 4.917e-03 | 6.438e-03 | 2.953e-02 | 67.5 | 0.0000 | 0.0075 |
| dev | 46 | `user_19-recording_00:000015:hand0:camera2` | 4.413e-02 | 5.311e-03 | 7.068e-03 | 3.333e-02 | 53.9 | 0.2075 | 0.0069 |
| dev | 47 | `user_19-recording_00:000015:hand1:camera2` | 2.900e-02 | 4.935e-03 | 6.294e-03 | 3.030e-02 | 62.9 | 0.0000 | 0.0076 |
| dev | 48 | `user_19-recording_00:000016:hand0:camera1` | 4.166e-02 | 5.340e-03 | 7.065e-03 | 3.248e-02 | 67.0 | 0.0000 | 0.0069 |
| dev | 49 | `user_19-recording_00:000016:hand0:camera2` | 3.611e-02 | 5.038e-03 | 6.584e-03 | 3.139e-02 | 53.2 | 0.2086 | 0.0066 |
| dev | 50 | `user_19-recording_00:000016:hand1:camera2` | 3.294e-02 | 5.158e-03 | 6.639e-03 | 3.234e-02 | 61.8 | 0.0000 | 0.0063 |
| dev | 51 | `user_19-recording_00:000017:hand0:camera1` | 3.189e-02 | 4.629e-03 | 6.015e-03 | 2.759e-02 | 67.0 | 0.0000 | 0.0085 |
| dev | 52 | `user_19-recording_00:000017:hand0:camera2` | 6.226e-02 | 5.122e-03 | 6.990e-03 | 3.325e-02 | 53.2 | 0.2081 | 0.0086 |
| dev | 53 | `user_19-recording_00:000017:hand1:camera2` | 2.603e-02 | 4.819e-03 | 6.244e-03 | 3.061e-02 | 61.7 | 0.0000 | 0.0064 |
| dev | 54 | `user_19-recording_00:000018:hand0:camera1` | 7.774e-02 | 4.966e-03 | 6.809e-03 | 3.127e-02 | 67.0 | 0.0000 | 0.0074 |
| dev | 55 | `user_19-recording_00:000018:hand0:camera2` | 4.209e-02 | 5.226e-03 | 6.915e-03 | 3.268e-02 | 53.1 | 0.2093 | 0.0063 |
| dev | 56 | `user_19-recording_00:000018:hand1:camera2` | 3.462e-02 | 5.009e-03 | 6.494e-03 | 3.167e-02 | 61.3 | 0.0000 | 0.0055 |
| dev | 57 | `user_19-recording_00:000019:hand0:camera1` | 3.076e-02 | 4.795e-03 | 6.194e-03 | 2.859e-02 | 67.2 | 0.0000 | 0.0071 |
| dev | 58 | `user_19-recording_00:000019:hand0:camera2` | 3.538e-02 | 5.762e-03 | 7.564e-03 | 3.585e-02 | 53.2 | 0.2095 | 0.0069 |
| dev | 59 | `user_19-recording_00:000019:hand1:camera2` | 2.598e-02 | 4.925e-03 | 6.347e-03 | 3.105e-02 | 61.3 | 0.0000 | 0.0061 |
| smoke | 0 | `user_19-recording_00:000000:hand0:camera1` | 5.051e-02 | 4.551e-03 | 6.165e-03 | 2.887e-02 | 96.3 | 0.0000 | 0.0005 |
| smoke | 1 | `user_19-recording_00:000000:hand0:camera2` | 6.477e-02 | 5.179e-03 | 7.013e-03 | 3.253e-02 | 78.8 | 0.1657 | 0.0004 |
| smoke | 2 | `user_19-recording_00:000000:hand1:camera2` | 4.911e-02 | 4.803e-03 | 6.403e-03 | 2.992e-02 | 87.0 | 0.0000 | 0.0004 |
| smoke | 3 | `user_23-recording_00:000000:hand0:camera1` | 3.733e-02 | 5.342e-03 | 7.003e-03 | 2.849e-02 | 49.1 | 0.0000 | 0.0000 |
| smoke | 4 | `user_23-recording_00:000000:hand0:camera2` | 4.959e-02 | 4.978e-03 | 6.586e-03 | 3.380e-02 | 46.9 | 0.0000 | 0.0000 |
| smoke | 5 | `user_23-recording_00:000000:hand1:camera1` | 5.466e-02 | 4.862e-03 | 6.497e-03 | 3.495e-02 | 48.7 | 0.0000 | 0.0000 |
| smoke | 6 | `user_23-recording_00:000000:hand1:camera2` | 6.161e-02 | 5.056e-03 | 6.780e-03 | 3.011e-02 | 49.5 | 0.0000 | 0.0000 |

## Error vs brightness / saturation (67 crops)

| pair | Pearson r (p) | Spearman rho (p) |
| --- | --- | --- |
| rel_l2~mean_brightness | -0.503 (1.4e-05) | -0.447 (0.00015) |
| rel_l2~frac_0 | +0.434 (0.00024) | +0.419 (0.00042) |
| rel_l2~frac_255 | -0.300 (0.014) | -0.390 (0.0011) |
| max_abs~mean_brightness | +0.174 (0.16) | +0.201 (0.1) |
| max_abs~frac_0 | +0.106 (0.39) | +0.131 (0.29) |
| max_abs~frac_255 | +0.084 (0.5) | +0.102 (0.41) |
