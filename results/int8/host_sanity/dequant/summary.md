# INT8 dequant: host sanity check, NOT a DSP accuracy estimate

- Sanity checks (`tolerances.int8_host_sanity`, declared before the run): **PASS**
  - exit_0: True
  - one_float32_output_per_result: True
  - finite: True
  - backend_verified_cpu: True
- Output file sizes: [10368] bytes (float32 NHWC [1, 6, 6, 72] = 10368; native uint8 would be 2592)
- Backend: actual CPU from diag; diag runtime matches request
- snpe-net-run diag logs in output/ (tolerated, not read for numbers): `SNPEDiag.log` -> `SNPEDiag_0.log` (target sha256 `4d0ef12eb74ebdcc834848dbdfc510a4d2cdf5851967ce7b04d29ba1027d5814`); `SNPEDiag_0.log` sha256 `4d0ef12eb74ebdcc834848dbdfc510a4d2cdf5851967ce7b04d29ba1027d5814`

## Diagnostics vs float ONNX (no limit, no pass/fail; NOT a DSP accuracy estimate)

Overall max_abs 4.296e-02, rel_l2 1.516e-02, MAE 2.374e-03, RMSE 3.255e-03; worst per-crop rel_l2 1.762e-02.

| idx | crop_id | max_abs | rel_l2 | MAE | RMSE |
| --- | --- | --- | --- | --- | --- |
| 0 | `user_19-recording_00:000000:hand0:camera1` | 1.709e-02 | 1.634e-02 | 2.598e-03 | 3.485e-03 |
| 1 | `user_19-recording_00:000002:hand1:camera2` | 1.222e-02 | 1.311e-02 | 2.154e-03 | 2.811e-03 |
| 2 | `user_19-recording_00:000005:hand1:camera2` | 1.955e-02 | 1.437e-02 | 2.371e-03 | 3.136e-03 |
| 3 | `user_19-recording_00:000008:hand0:camera2` | 2.850e-02 | 1.507e-02 | 2.429e-03 | 3.335e-03 |
| 4 | `user_19-recording_00:000011:hand0:camera2` | 2.061e-02 | 1.437e-02 | 2.253e-03 | 2.980e-03 |
| 5 | `user_19-recording_00:000014:hand0:camera1` | 2.529e-02 | 1.480e-02 | 2.358e-03 | 3.261e-03 |
| 6 | `user_19-recording_00:000017:hand0:camera1` | 2.492e-02 | 1.539e-02 | 2.424e-03 | 3.356e-03 |
| 7 | `user_19-recording_00:000019:hand1:camera2` | 4.296e-02 | 1.762e-02 | 2.402e-03 | 3.602e-03 |
