# eb5-tester-1 CPU smoke via private glibc (route B) — snpe-net-run vs Part A's reference features

**eb5-tester-1 CPU smoke via private glibc (route B): SNPE 2.33.2 aarch64-ubuntu-gcc9.4 runtime started through a private Ubuntu focal glibc 2.31 loader on the board's glibc 2.27 image, Part A's frozen crops and reference features. Not the RB5 board.**

**Purpose: smoke - Part A frozen crops verified against manifests/smoke-exchange.json**

**Result: PASS** on 7 crops.

- numeric_match: **True** (tolerances `tolerances.rb5_cpu_vs_reference`, declared before this run, unchanged)
- backend_verified: **True** — requested `CPU`, actual from log `CPU` (diag runtime matches request)

| Check | Limit | Measured (worst) | Within |
| --- | --- | --- | --- |
| max_abs over all crops | 1.0e-03 | 1.431e-06 | True |
| rel_l2 per crop | 1.0e-04 | 4.267e-07 (idx 4) | True |

Overall: max_abs 1.431e-06, mean_abs (MAE) 4.194e-08, RMSE 6.637e-08, rel_l2 3.097e-07.
No PyTorch diagnostic: Part B's PyTorch features come from regenerated crops, not Part A's frozen ones.

Board output: `features.raw` dims [1, 6, 6, 72] layout NHWC -> explicit transpose to NCHW [1,72,6,6]. Result_<i> matched to input_list line i, reference by crop_id.
Reference: Part A's features `artifacts/reference/smoke-2026-11-21` (NCHW), 7 files, each sha256 verified against the pinned package manifest (sha256 `cc0f5ca73df17a85e7ef660da8c0c6fb07e66cc5da16c6cc21b45d07bc826fb5`, pinned by `manifests/smoke-exchange.json`); matched by crop_id in the verified order.
Run log: `results/raw/eb5-1/route_b/cpu_float_smoke_1/net_run.log` sha256 `2952b356441002b64a531ebcca8cdb8fe1895d3a10185f44b017751131bb7b70`.
snpe-net-run SNPEDiag*.log in the outputs dir (tolerated, not used for numeric checks): `SNPEDiag.log` -> `SNPEDiag_0.log` (target sha256 `c296e4d55a4c8b12d007a95e2e5fbf39ea8eb4305c0dd3d65f7cec54bdf15c23`); `SNPEDiag_0.log` sha256 `c296e4d55a4c8b12d007a95e2e5fbf39ea8eb4305c0dd3d65f7cec54bdf15c23`
Runtime evidence (source: diag): `0: _node_Conv_102 : 599 us : CPU`; `1: _node_relu : 139 us : CPU`; `2: _node_max_pool2d : 118 us : CPU`; `3: _node_Conv_104 : 682 us : CPU`; `4: _node_relu_1 : 35 us : CPU`
Negative lines: none

## Per crop

| idx | crop_id | reference row | max_abs | mean_abs (MAE) | RMSE | rel_l2 | within |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `user_19-recording_00:000000:hand0:camera1` | 0 | 4.768e-07 | 3.843e-08 | 5.641e-08 | 2.641e-07 | True |
| 1 | `user_19-recording_00:000000:hand0:camera2` | 1 | 8.345e-07 | 4.176e-08 | 6.453e-08 | 2.993e-07 | True |
| 2 | `user_19-recording_00:000000:hand1:camera2` | 2 | 7.153e-07 | 3.966e-08 | 6.283e-08 | 2.936e-07 | True |
| 3 | `user_23-recording_00:000000:hand0:camera1` | 3 | 5.960e-07 | 4.460e-08 | 6.833e-08 | 2.780e-07 | True |
| 4 | `user_23-recording_00:000000:hand0:camera2` | 4 | 1.431e-06 | 4.670e-08 | 8.315e-08 | 4.267e-07 | True |
| 5 | `user_23-recording_00:000000:hand1:camera1` | 5 | 4.768e-07 | 3.476e-08 | 5.107e-08 | 2.747e-07 | True |
| 6 | `user_23-recording_00:000000:hand1:camera2` | 6 | 9.537e-07 | 4.771e-08 | 7.314e-08 | 3.248e-07 | True |
