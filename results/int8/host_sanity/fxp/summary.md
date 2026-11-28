# INT8 fxp: host sanity check, NOT a DSP accuracy estimate

- Sanity checks (`tolerances.int8_host_sanity`, declared before the run): **FAIL**
  - exit_0: True
  - one_float32_output_per_result: True
  - finite: True
  - backend_verified_cpu: True
  - fxp_confirmed: False
- Output file sizes: [10368] bytes (float32 NHWC [1, 6, 6, 72] = 10368; native uint8 would be 2592)
- Backend: actual CPU from diag; diag runtime matches request
- snpe-net-run diag logs in output/ (tolerated, not read for numbers): `SNPEDiag.log` -> `SNPEDiag_0.log` (target sha256 `320458fe752d4b8ca9a0dcb3531cb889d2d4757c6e0bde0cd399a0954bd29ce7`); `SNPEDiag_0.log` sha256 `320458fe752d4b8ca9a0dcb3531cb889d2d4757c6e0bde0cd399a0954bd29ce7`
- CPU fixed-point evidence: NOT confirmed

## Diagnostics vs float ONNX (no limit, no pass/fail; NOT a DSP accuracy estimate)

Overall max_abs 1.163e-01, rel_l2 3.830e-02, MAE 5.780e-03, RMSE 8.226e-03; worst per-crop rel_l2 4.566e-02.

| idx | crop_id | max_abs | rel_l2 | MAE | RMSE |
| --- | --- | --- | --- | --- | --- |
| 0 | `user_19-recording_00:000000:hand0:camera1` | 5.384e-02 | 3.743e-02 | 5.696e-03 | 7.984e-03 |
| 1 | `user_19-recording_00:000002:hand1:camera2` | 7.972e-02 | 3.725e-02 | 5.716e-03 | 7.988e-03 |
| 2 | `user_19-recording_00:000005:hand1:camera2` | 5.615e-02 | 3.440e-02 | 5.458e-03 | 7.504e-03 |
| 3 | `user_19-recording_00:000008:hand0:camera2` | 6.283e-02 | 3.479e-02 | 5.728e-03 | 7.697e-03 |
| 4 | `user_19-recording_00:000011:hand0:camera2` | 9.614e-02 | 4.398e-02 | 6.146e-03 | 9.124e-03 |
| 5 | `user_19-recording_00:000014:hand0:camera1` | 6.711e-02 | 3.464e-02 | 5.487e-03 | 7.634e-03 |
| 6 | `user_19-recording_00:000017:hand0:camera1` | 7.575e-02 | 3.826e-02 | 5.863e-03 | 8.341e-03 |
| 7 | `user_19-recording_00:000019:hand1:camera2` | 1.163e-01 | 4.566e-02 | 6.147e-03 | 9.333e-03 |
