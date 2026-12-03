# eb5-1 route B: SNPE 2.33.2 through a private glibc (status 2026-11-29)

Part B. Route B was approved by Vincent. It runs our QAIRT/SNPE 2.33.2 (build 250410134701_117956)
`aarch64-ubuntu-gcc9.4` runtime on eb5-1 (Ubuntu 18.04, glibc 2.27). The runtime is started through a private Ubuntu
focal glibc 2.31 loader. Background is in `docs/eb5-1-readiness.md`.

Raw logs are in ignored `results/raw/eb5-1/route_b/`. No hostnames, addresses or account names appear here.

**Rules followed throughout:**
- One work folder on the user-local partition (`<user-local>/umetrack_b_ali/`, root-owned, mode 700). Nothing was
  written anywhere else on the board.
- No system file was changed, nothing was installed, and nothing was deleted.
- `LC_ALL=C` and no `LD_LIBRARY_PATH` for every run.
- Each board step ran only when no other SNPE/QNN/benchmark process was running.

## Steps done

| Step | Result |
| --- | --- |
| 0. Work folder | Created on the 63 GB user-local partition (61 GB free). That partition's root holds only `docker/` and `lost+found/`; the full root filesystem and `/tmp` are not used |
| 1. Private runtime libraries (conversion host) | Focal-updates `Release` has good signatures from both Ubuntu archive keys (`gpgv`, packaged keyring) → `main/binary-arm64/Packages.xz` sha256 → each `.deb` sha256/size. `libc6` 2.31-0ubuntu9.18 (`4ff60d84…`), `libstdc++6` / `libgcc-s1` / `libatomic1` 10.5.0-1ubuntu1~20.04 (`62219372…`, `9638c0a0…`, `9c4bbab1…`), unpacked with `dpkg-deb -x`: 294 files, 24 links, manifest `215939de…` |
| 2. Runtime bundle (conversion host) | 8 SDK files (`snpe-net-run`, `snpe-platform-validator`, `libSNPE.so`, `libSnpeDspV66Stub.so`, `libPlatformValidatorShared.so`, `libcalculator.so`, plus `dsp/libSnpeDspV66Skel.so` and `libCalculator_skel.so`), all matching the SDK inventory. Every NEEDED library resolves from private-libs, the bundle, or the board's `/usr/lib/libcdsprpc.so`; all 137 symbol-version needs are met. Bundle manifest `5c10e9d3…`; tarballs `2076abb5…` (bundle) and `0bdbb3f2…` (private-libs) |
| 3. Push and verify on the board | `scp` one file at a time (the board has no `rsync`). `sha256sum -c` on the board: 6/6 pushed files, 9/9 bundle files, 294/294 private-libs files, 9/9 smoke files; the DLCs re-hash as `d0342d35…` / `c56fd538…`. The smoke crops were re-verified first through `canonical_crops.verify_extracted` |
| 4. Loader check (no model) | `snpe-net-run --version` → **`SNPE v2.33.2.250410134701_117956`**. `--list`: libc, libm, libdl, libpthread, librt, libstdc++, libgcc_s, libatomic and the loader come from private-libs; **`libcdsprpc.so` and `liblog.so.0` from `/usr/lib`** |
| 5. CPU float smoke, 7 crops | **PASS** under `rb5_cpu_vs_reference`: max_abs 1.431e-06 (≤ 1e-3), worst per-crop rel_l2 4.267e-07 (≤ 1e-4), backend_verified CPU on 67/67 layers. The conversion host's x86_64 `snpe-diagview` read the board's `SNPEDiag_0.log`. See `results/eb5-1/route_b/cpu_float_smoke/summary.md` |
| 6. DSP platform validator | **Failed by its own result text**, but as a false negative from a file-path check; see below |

## Step 6: the validator's `/lib/libc.so.6` check is a false negative on this image

Command: `snpe-platform-validator --runtime dsp --coreVersion --libVersion --testRuntime --unsignedPD ON
--targetPath <run>/target --debug`, through the private loader, with
`ADSP_LIBRARY_PATH="<work>/bundle/dsp;/usr/lib/rfsa/adsp;/dsp"`.

- Exit 0. Result text: "All the libraries needed for SNPE DSP are not present. Files missing: /lib/libc.so.6",
  "Runtime DSP Prerequisites: Absent", "Unit Test on the runtime DSP: Failed", core version "Hexagon Architecture
  V66". `Result.csv`: `DSP,Supported,Not Found,Not Found,Hexagon Architecture V66,Failed,Failed`.
- [E] **The check only tests whether a file exists.** In `libPlatformValidatorShared.so` (ubuntu-gcc9.4), the
  candidate paths are built as `std::string`s and passed to a helper (`0x99d270`) that calls **`__xstat`
  (`stat`)** and returns `result != -1`. The caller tests three libc alternatives (`/lib/libc.so.6`,
  `/lib64/libc.so.6`, `/usr/lib/aarch64-linux-gnu/libc.so.6`) and fails if none exists. Nothing at those paths is
  opened or `dlopen`'d.
- [E] **It exists only in `libPlatformValidatorShared.so`.** The path list and the "All the libraries needed for
  SNPE DSP… Files missing" message are not in `libSnpeDspV66Stub.so` or `libSNPE.so`.
- [E] This Ubuntu image keeps libc at `/lib/aarch64-linux-gnu/libc.so.6`, so the check fails even though the DSP
  path works.
- [E] **`snpe-net-run` doesn't use it.** A one-crop DSP diagnostic run (below) executed every layer on the DSP.
- **No symlink or other system change is needed.** The validator result is recorded as a known false negative for
  this image and doesn't gate Step 7. The INT8 smoke's per-layer DSP evidence replaces it.

## Diagnostic DSP run (diagnostic, not Step 7)

- **Run:** one smoke crop (`user_19-recording_00:000000:hand0:camera1`) with `encoder_int8.dlc`. Command:
  `snpe-net-run --use_dsp --platform_options unsignedPD:ON --profiling_level detailed`, through the private loader,
  with the same `ADSP_LIBRARY_PATH` and a 120 s limit. CPU fallback is off (the release default).
- **Execution:** exit 0, "Successfully executed graph". One float32 output (10,368 bytes, finite).
- **Per-layer runtimes** (x86_64 `snpe-diagview` on the conversion host): **Subnet 0 (DSP), 67 of 67 layers DSP**.
  RPC init 39 ms, inference 3.2 ms; that's a single crop, not a timing result.
- **Diagnostic numbers** vs Part A's reference for that crop (reference verified against the pinned manifest; no
  pass/fail): max_abs 5.94e-02, rel_l2 3.75e-02, MAE 5.81e-03, RMSE 8.00e-03.
  - The agreed gross limits for Step 7 (`dsp_int8_vs_reference`) are max_abs ≤ 0.5 and per-crop rel_l2 ≤ 0.10.
- **One log line:** `DspTransport.createUnsignedPD unsigned PD or DSPRPC_GET_DSP_INFO not supported by DSP`.
  - [I] The session probably went on in a signed PD; the image has `fastrpc_shell_3`. [?] Not confirmed.
  - The initial reader treated this line as negative ("not supported"), so it marked backend_verified **false** for
    this run.

**Reader change:** `read_snpe_outputs.py` now also parses the DSP-runtime per-layer format from `snpe-diagview`
(`N: <node>:OpId_<k> (us) : <t> us : DSP`). Tests use this run's real output
(`tests/part_b/fixtures/eb5_1_dsp_int8_diag.txt`):
- all 67 layers DSP → verified;
- one layer changed to CPU → not verified;
- DSP layers plus a fallback line → not verified;
- the unsigned-PD line without the Route B checks → unverified.

The negative patterns are unchanged.

## Exact DSP process-domain note for Step 7

Apply this rule only to the Route B DSP test. Preserve this exact runner line verbatim:

`DspTransport.createUnsignedPD unsigned PD or DSPRPC_GET_DSP_INFO not supported by DSP`

The reader accepts it as a process-domain note when the pinned graph has a single complete diagnostic table,
all 67 rows report DSP, layer IDs and OpIds match 0–66 in order, and each layer name is unique. Any other
negative log line, a variant of the message, or incomplete or mixed runtime evidence fails verification.
The signed or unsigned process-domain mode remains unverified.

Step 7 uses all seven frozen crops under `dsp_int8_vs_reference`, with outputs verified in crop order.

## DSP smoke and formal results

The same pinned INT8 DLC ran on EB5 tester 1 through Route B. SDK diagnostics verified all
67 layers on DSP for every crop. The reader recorded the exact process-domain warning and
left signed or unsigned process-domain mode unverified.

| Run | Crops | Worst max_abs | Worst per-crop rel_l2 | Outcome |
| --- | ---: | ---: | ---: | --- |
| [Step 7 smoke](../results/eb5-1/route_b/dsp_int8_smoke/summary.json) | 7 | 0.13614 | 0.04855 | Passed feature checks |
| [Formal comparison](../results/eb5-1/route_b/dsp_int8_formal/summary.json) | 335 | 0.18604 | 0.06391 | Passed feature checks, failed pose acceptance |

All crops passed the [agreed feature limits](int8-acceptance-proposal.md) of max_abs ≤ 0.5 and
per-crop rel_l2 ≤ 0.10. On the same 200 scored hand-frame pairs in the 100-frame Mac replay,
MPJPE rose from 8.961398 mm to 10.133981 mm. The 1.172583 mm increase exceeds the strict
0.5 mm limit. Dedicated DSP timing is pending. Any replacement INT8 candidate should be
selected on a disjoint training-user holdout and frozen before the smoke and formal sets
are evaluated again.
