# encoder_int8_b32.dlc: quantize and snpe-dlc-info logs (redacted copies)

These are text copies of the raw conversion-host logs for `encoder_int8_b32.dlc` (sha256
`c51ee39da1a7d98582f237930777701dc2325e7fd4ae2fb79c2442c1be22862b`); see `../summary.md` and `../handoff.json`.

**Redaction.** The only change from the originals: every occurrence of the conversion-host home-directory prefix was
replaced with the literal text `$HOME`. Nothing else was edited. Replacing `$HOME` back with the original prefix
restores each original byte for byte, which was checked for all six files.

Because of that substitution, the redacted copies have new sha256 values. The **original** sha256 values below are
the ones recorded in `../summary.md` and `../handoff.json`. The unredacted originals are available privately on
request.

| File | What it is | Prefixes replaced | Original sha256 | Redacted copy sha256 |
| --- | --- | --- | --- | --- |
| `bias32_quantize_cmd.txt` | the exact `snpe-dlc-quantize` command line (`--bias_bitwidth=32`) | 3 | `3f3b2a8447e4eeb9203f674f4041fe41790eb7d7789f62d09b87e2596f286eba` | `cbda293da821bcd50f42b22539952d05ae385fc515704e38184f50d68fb1fb6b` |
| `bias32_quantize.log` | full `snpe-dlc-quantize` stdout and stderr (368 calibration inputs, warnings, "Saved quantized dlc") | 370 | `a019b1e1652e5140c92fe9dda9b5afd78ae6e143d23cce397f4e33e4eff51e85` | `240d23adf13dd2114bd5f694c84e69c42e8be035acdd0b9b108cc11bb5fa1ec0` |
| `bias32_quantize.exit` | quantize exit status (`exit=0`) | 0 (unchanged) | `19eaf43821a7660ec323a87c8457bf74823beb296c39f5e01aa8a683aa50f061` | `19eaf43821a7660ec323a87c8457bf74823beb296c39f5e01aa8a683aa50f061` |
| `bias32_dlc_info.txt` | `snpe-dlc-info -i encoder_int8_b32.dlc` (layers, encodings, quantizer record, I/O) | 4 | `cde93d3e10f01cc95725cb5fe169e91bc71a27898e347edcadd5f9503cd97940` | `c610033a688aec5a0d636d6de7f2e64d97eb9c6cf39e5a582ce8c87ec8ef92a8` |
| `bias32_dlc_info_encodings.txt` | `snpe-dlc-info -i encoder_int8_b32.dlc -d` (encodings dump; byte-identical to the file above in this release) | 4 | `cde93d3e10f01cc95725cb5fe169e91bc71a27898e347edcadd5f9503cd97940` | `c610033a688aec5a0d636d6de7f2e64d97eb9c6cf39e5a582ce8c87ec8ef92a8` |
| `bias32_calibration_raw.check.txt` | `sha256sum -c calibration_raw.sha256` on the conversion host before quantizing (369/369 OK) | 0 (unchanged) | `17a1ebab4c41f94fb2f72a577d3d08e324e2bd5ffa3682aa6b15a9e567ecd239` | `17a1ebab4c41f94fb2f72a577d3d08e324e2bd5ffa3682aa6b15a9e567ecd239` |

The original sha256 of `bias32_calibration_raw.check.txt` is recorded only in `../summary.md`. The other five are in
both `../summary.md` and `../handoff.json`; for the `-d` dump, `summary.md` notes that it is identical to the
`dlc_info` output.
