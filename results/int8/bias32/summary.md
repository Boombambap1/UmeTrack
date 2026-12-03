# encoder_int8_b32.dlc: INT8 encoder with 32-bit biases (replacement candidate for Part A)

Built 2026-12-01 at Part A's request. It is the same as `encoder_int8.dlc` except for one quantizer flag,
`--bias_bitwidth=32`. Choosing between the two models happens on **Part A's training-user hold-out**, never on dev,
smoke or formal (test) crops. Acceptance is the agreed `tolerances.dsp_int8_vs_reference` / `dsp_int8_pose`.

## Identity

| Item | Value |
| --- | --- |
| File (not in Git) | `encoder_int8_b32.dlc`; Mac copy `artifacts/encoder_int8_b32.dlc`, conversion-host copy `~/umetrack_b/int8/encoder_int8_b32.dlc` |
| Size | 3,850,747 bytes |
| sha256 (host and Mac re-hash agree) | `c51ee39da1a7d98582f237930777701dc2325e7fd4ae2fb79c2442c1be22862b` |
| SDK | QAIRT/SNPE 2.33.2.250410, build `250410134701_117956` (DLC: "converter version 2.33.2.250410134701_117956") |
| Source model | `encoder_float.dlc`, sha256 `d0342d35a65f9de43967ffc1d2f6bfb2356e92b80b3dacd35bf57e5bf1572f7e` (re-verified on the host) |

## Quantize command

Built from the saved `snpe-dlc-quantize --help` (sha256 `2f7e4eac3d3031553b704577b33c0f52bb2fc601fb574d9d0885372850dfcf3d`), which says
`--bias_bitwidth` accepts "either 8 (default) or 32". It is the `encoder_int8.dlc` command plus `--bias_bitwidth=32`; the
output file was refused if it already existed.

```
snpe-dlc-quantize --input_dlc=$HOME/umetrack_b/conversion/encoder_float.dlc \
  --input_list=$HOME/umetrack_b/int8/input_list_abs.txt \
  --output_dlc=$HOME/umetrack_b/int8/encoder_int8_b32.dlc --bias_bitwidth=32
```

**Run:** exit 0, after 368 calibration passes on the QNN CPU backend. The only warnings were the same five as the
first quantize: "Unable to find a device with NetRunDeviceKeyDefault" and "Profile Logger … doesn't exist".

| Log (ignored, `results/raw/int8/bias32_host_logs/`) | sha256 |
| --- | --- |
| bias32_quantize_cmd.txt | `3f3b2a8447e4eeb9203f674f4041fe41790eb7d7789f62d09b87e2596f286eba` |
| bias32_quantize.log | `a019b1e1652e5140c92fe9dda9b5afd78ae6e143d23cce397f4e33e4eff51e85` |
| bias32_quantize.exit (`exit=0`) | `19eaf43821a7660ec323a87c8457bf74823beb296c39f5e01aa8a683aa50f061` |
| bias32_dlc_info.txt (`-d` output identical) | `cde93d3e10f01cc95725cb5fe169e91bc71a27898e347edcadd5f9503cd97940` |
| bias32_calibration_raw.check.txt (369 OK) | `17a1ebab4c41f94fb2f72a577d3d08e324e2bd5ffa3682aa6b15a9e567ecd239` |

## Calibration identity: unchanged from `encoder_int8.dlc`

Checked on the conversion host before quantizing:
- `sha256sum -c calibration_raw.sha256` gave **369/369 OK**.
- `input_list_abs.txt` is sha256 `831373a25102fe6e699e736999c2629c03fe4305d418bc1a547aaad41b4dc055`, the same as at the
  first quantize. It lists the same 368 paths in the same order as the verified `input_list.txt`, and all of them exist.

| Item | sha256 |
| --- | --- |
| `manifests/calibration.csv` (368 crops: 184 left / 184 right, training users 15, 16, 17, 18, 20, 22) | `d26e1530103483d9b56c8bd31b95592ec3eed6feb628e3e21b43a7f46a0791e4` |
| `manifests/calibration_raw.sha256` | `f42d80f5efd69730561c82c817306ea9ec53e0887be83682a8afa334d07893f4` |
| `artifacts/calibration/crops_uint8.npy` | `521538d6ebb849c6925aa4c25564950bb4b04d1673a752568ab9d35dd75d3184` |

## Only difference from `encoder_int8.dlc`: bias bitwidth

From `snpe-dlc-info` on both DLCs:

| | `encoder_int8.dlc` (`c56fd538…`) | `encoder_int8_b32.dlc` (`c51ee39d…`) |
| --- | --- | --- |
| Quantizer settings recorded in the DLC | all defaults (`bias_bitwidth=[]`) | identical except **`bias_bitwidth=[32]`** (and the output path) |
| Biases (29) | 8-bit `uFxp_8` | **32-bit `sFxp_32`** |
| Weights (29), per-tensor | 8-bit `uFxp_8` | 8-bit `uFxp_8` |
| Activations (input + 67 layer outputs) | 8-bit `uFxp_8` | 8-bit `uFxp_8` |
| Graph | 67 layers (Conv2d, ReLU, Add, Pool) | same 67 layers |
| Input `crops` | `[1,96,96,1]` NHWC, `uFxp_8`, scale 1/255, offset 0 | identical |
| Output `features` | `[1,6,6,72]` NHWC, `uFxp_8`, min −0.630893, max 2.006446, scale 0.0103425 | `[1,6,6,72]` NHWC, `uFxp_8`, min −0.631369, max 2.007959, scale 0.0103503 |
| Size | 3,840,741 bytes | 3,850,747 bytes |

- The layouts are those of the float DLC (NHWC); quantization doesn't change them. `snpe-dlc-info` shows the same
  dims and types.
- The output encoding range moves slightly, because the calibrated output range is recomputed with the 32-bit biases.
- `snpe-net-run` still writes float32 outputs (10,368 bytes per crop) unless native output files are requested, so the
  explicit NHWC → NCHW read path is unchanged.

## Not done here

- No board run: this DLC hasn't been run on any device.
- No accuracy claim.
- Which model to use is decided on Part A's training-user hold-out. A formal DSP comparison runs once, on the
  selected model, under the agreed criteria.
