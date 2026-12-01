# eb5-1 readiness (read-only inventory, 2026-11-28)

Part B. This board is the first EB5 test unit ("eb5-1"). The inventory used only read-only commands over ADB,
and nothing was written on the board. Raw outputs and the five pulled image libraries are kept in ignored
`results/raw/eb5-1/`. No hostnames, addresses or account names appear here.

Labels:
- **[E] evidence:** read directly from board output, a pulled binary, an SDK binary or the SDK docs.
- **[I] inference:** reasoning from that evidence; check it on the board.
- **[?] open:** not determined yet.

## Short answer

- **Route A, the installed SNPE 1.52: not usable as-is.** [E] The SNPE docs say DLCs are not compatible between
  SNPE1 and SNPE2. Our 2.33.2 DLCs therefore can't load in 1.52, and we don't have SNPE 1.52 conversion tools.
- **Route B, our SNPE 2.33.2 with the `aarch64-ubuntu-gcc9.4` target: feasible on paper, only with a private
  newer glibc.** [E] The board has glibc 2.27, and our binaries need GLIBC_2.29, but only for `libm`'s `exp`,
  `log2` and `pow`.
  - [E] Their GLIBCXX_3.4.26 need is already met: the board's `libstdc++.so.6` is `libstdc++.so.6.0.35`, which
    provides GLIBCXX up to 3.4.35 and CXXABI up to 1.3.17. So only glibc (`libc6`) is missing.
  - [E] The board's own `libcdsprpc.so` needs only GLIBC_2.17 and exports every FastRPC function our V66 stub
    imports.
  - [E] The board has the downstream FastRPC driver, ION, and the unsigned-PD shell.
  - [?] Nothing has been run yet. The bounded test plan in section 5 is the next step, pending approval.
- **The `aarch64-oe-linux-gcc11.2` target is out.** [E] It needs GLIBC up to 2.34 and imports `rpcmem_init` /
  `rpcmem_deinit`, which the board's `libcdsprpc.so` doesn't export.

## 1. Board identity [E]

| Item | Value |
| --- | --- |
| Model / SoC | "Qualcomm Technologies, Inc. qrb5165 IOT EB5"; soc0 machine KONA, soc_id 455, family Snapdragon; image product `qrb5165-qti-distro-ubuntu-fullstack-perf-v2` |
| OS / kernel | Ubuntu 18.04.6 LTS; Linux 4.19.125-perf-v2 (SMP PREEMPT, built Sep 2023), aarch64 |
| glibc | 2.27 (Ubuntu GLIBC 2.27-3ubuntu1.6) |
| CPU / RAM | 8 cores; 7.5 GiB RAM, 3.7 GiB swap |
| Disk | **root (overlay on `/userdata`) is 100% full, with 266 MB free of 29 GB.** A separate user-local partition has 61 GB free. `/dsp` (read-only, 59 MB), `/firmware` and `/bt_firmware` are read-only |
| Subsystems (`/sys/bus/msm_subsys`) | adsp, **cdsp**, slpi, npu, venus, wlan and a650_zap ONLINE; ipa_fws, ipa_uc, spss and cvpss offlining |
| Activity at inventory time | 1 other lab user in an interactive session; no SNPE/QNN/benchmark processes; load about 2.1 from two kernel display threads in D state; CPU 95% idle |

## 2. SNPE on the board [E]

| Location | Version | Runs here? |
| --- | --- | --- |
| Image: `/usr/bin/snpe-net-run`, `/usr/bin/snpe-platform-validator`, `/usr/lib/libSNPE.so` (8,816,096 B, sha256 `d72fa4d1780df7e2cd88794e56e63eda3b60db6a2b4a43c3a36e8f85029ea320`), DSP stub `/usr/lib/libsnpe_dsp_domains_v2.so` (24,504 B, `b85d958a1338d073913f76be9b001203ed7548b1459829ddcbfcebf942bd5e51`), skels in `/usr/lib/rfsa/adsp/` (`libsnpe_dsp_v65/v66_domains_v2_skel.so`, `libsnpe_dsp_v68_domains_v3_skel.so`) | **SNPE v1.52.0.2724** | yes: `snpe-net-run --version` prints it |
| Part A's staged copy of our CPU package (2.33.2 oe-gcc11.2; libSNPE `f43ca6e7…`, runner `587043a3…`) | 2.33.2 | **no**: "GLIBC_2.29 / 2.32 / 2.33 not found" |
| Another lab user's QAIRT 2.52 tree (both aarch64 targets, including a V66 stub and skel) | 2.52 | **no**: GLIBC_2.29 not found (both targets), plus 2.32–2.34 (oe target) |

[E] The SNPE1 → SNPE2 migration guide in our SDK says: "the DLC is not compatible between SNPE1 and SNPE2. All
DLCs must be generated for SNPE2."

## 3. DSP path [E]

- **Device nodes:**
  - `/dev/adsprpc-smd` and `/dev/adsprpc-smd-secure` (crwxrwxrwx);
  - `/dev/ion` (crw-rw-rw-);
  - `subsys_cdsp` and the ramdump nodes (root only).

  There is **no `/dev/fastrpc-*` and no `/dev/dma_heap`**. This is the downstream Qualcomm FastRPC driver, so
  quic/fastrpc (upstream `/dev/fastrpc-*` and DMA heaps) does not apply.
- **FastRPC user libraries (image):** `/usr/lib/libcdsprpc.so` (231,664 B, sha256
  `48f27a808bd818d8c7ea86d25c71195aeec7aa5942ba1574d6e73e001470e201`, the same on the board and the pulled copy).
  Also present: `libadsprpc.so` (`20bdaa32…`), `libsdsprpc.so`, `libmdsprpc.so`, and
  `lib{a,c,m}dsp_default_listener.so`.
- **The board's `libcdsprpc.so`, from the pulled copy:**
  - NEEDED: `libdl`, `libpthread`, `libm`, **`liblog.so.0`** (board `/usr/lib`), `libc`, `ld-linux-aarch64`.
  - Highest symbol version: **GLIBC_2.17**.
  - Exports 24 `remote_*` / `rpcmem_*` functions, including **all 10** our ubuntu-gcc9.4 `libSnpeDspV66Stub.so`
    imports and all 6 our `libcalculator.so` imports.
  - The oe-gcc11.2 stub would be missing `rpcmem_init` and `rpcmem_deinit`.
  - Strings: `/dev/adsprpc-smd`, `/dev/cdsprpc-smd`, `/dev/ion`, `&_dom=cdsp`, `ADSP_LIBRARY_PATH`, the default
    path `;/usr/lib/rfsa/adsp;/dsp;`, `fastrpc_shell_unsigned_`, `set_unsigned_pd_attribute`.
- **DSP shells** (`/dsp`, read-only partition): `cdsp/fastrpc_shell_3`, **`cdsp/fastrpc_shell_unsigned_3`**,
  `adsp/fastrpc_shell_0`, `sdsp/fastrpc_shell_2`.
- **`ADSP_LIBRARY_PATH`:** not set in `/etc/environment`, profile scripts or the shell environment.
- [I] An unsigned cDSP PD should be possible: the shell is present, the library supports unsigned offload, and
  the cdsp subsystem is online. This needs confirming with the validator (section 5).

## 4. GPU path [E]

- **OpenCL libraries:** `/usr/lib/libOpenCL.so` (101,288 B, image; sha256
  `1ed2ab8caa6abe9d21f0ef513fa68bd8b5d86bcb4bcf1e4946e973a1f55ee05f`, the same on the board and the pulled copy),
  plus an ICD-loader `libOpenCL.so.1` in `/usr/lib/aarch64-linux-gnu/`.
- **Device and tools:** `/dev/kgsl-3d0` is world read/write. There is no `/etc/OpenCL/vendors` and no `clinfo`.
- [I] This looks like Qualcomm's own Adreno OpenCL library, not Mesa. GPU readiness is outside this note;
  `docs/snpe-gpu-requirements.md` lists what the SNPE GPU runtime checks.

## 5. Route B assessment (Mac, read-only): SNPE 2.33.2 `aarch64-ubuntu-gcc9.4` with a private glibc

### 5.1 Exact version needs [E] (`objdump -p` / `-T` on the SDK files)

| File | Highest GLIBC | Symbols above 2.27 | Highest GLIBCXX / CXXABI | NEEDED beyond the libc family |
| --- | --- | --- | --- | --- |
| `bin/snpe-net-run` | GLIBC_2.29 (`libm`) | `pow` | GLIBCXX_3.4.21 / CXXABI_1.3.5 | `libSNPE.so` |
| `lib/libSNPE.so` | GLIBC_2.29 (`libm`) | `exp`, `log2`, `pow` | **GLIBCXX_3.4.26** / CXXABI_1.3.11 | `libatomic.so.1`, `librt` |
| `lib/libSnpeDspV66Stub.so` | GLIBC_2.29 (`libm`) | `log2` | GLIBCXX_3.4.26 / CXXABI_1.3.9 | **`libcdsprpc.so`** |
| `bin/snpe-platform-validator`, `lib/libPlatformValidatorShared.so` | GLIBC_2.29 (`libm`) | `exp`, `log2`, `pow` | GLIBCXX_3.4.26 / CXXABI_1.3.9 | `librt` |
| `lib/libcalculator.so` | GLIBC_2.17 | none | GLIBCXX_3.4 | `libcdsprpc.so` |

- Every other glibc symbol is GLIBC_2.17.
- The GLIBCXX_3.4.26 needs are `std::__cxx11::basic_stringstream` / `basic_ostringstream` constructors and
  `_Sp_make_shared_tag::_S_eq`.
- [E] Checked on the board: `/usr/lib/aarch64-linux-gnu/libstdc++.so.6` → `libstdc++.so.6.0.35` (2,600,552 B,
  dated Mar 2026). It provides up to **GLIBCXX_3.4.35** and **CXXABI_1.3.17**.
  - This is far newer than Ubuntu 18.04's own GCC 8 runtime; a newer GCC runtime has been installed on this image.
  - Our needs (GLIBCXX_3.4.26, CXXABI_1.3.11) are therefore already met by the board.
  - **The only missing piece is glibc 2.29** (`libm`'s `exp`, `log2`, `pow`).

### 5.2 Official Ubuntu 20.04 (focal) arm64 packages that provide them

Versions are from the Launchpad API, published in focal-updates/security for arm64 [E]. **Nothing is downloaded
yet.**

**Required:** `libc6` only. The GCC-runtime packages are **optional**:
- The board's libstdc++ already covers our needs.
- [?] Whether the board's `libgcc_s.so.1` and `libatomic.so.1` are present and new enough hasn't been checked; our
  needs are GCC_4.2.0 and LIBATOMIC_1.0, both old.
- Using the board's own copies avoids mixing two GCC runtimes. The focal ones are a fallback.

| Package | Version | Source | Provides |
| --- | --- | --- | --- |
| `libc6` | 2.31-0ubuntu9.18 | glibc 2.31-0ubuntu9.18 | `ld-linux-aarch64.so.1`, `libc`, `libm` (GLIBC_2.29 `exp`/`log2`/`pow` [I]: added in glibc 2.29), `libdl`, `libpthread`, `librt` |
| `libstdc++6` (optional fallback) | 10.5.0-1ubuntu1~20.04 | gcc-10 | `libstdc++.so.6` [I] (GCC 10: up to GLIBCXX_3.4.28, CXXABI_1.3.12). Not needed while the board's 3.4.35 copy is used |
| `libgcc-s1` (optional fallback) | 10.5.0-1ubuntu1~20.04 | gcc-10 | `libgcc_s.so.1` |
| `libatomic1` (optional fallback) | 10.5.0-1ubuntu1~20.04 | gcc-10 | `libatomic.so.1` (needed by `libSNPE.so`) |

**Getting them in user space, no sudo** (to run only after approval):
- On the conversion host, `apt-get download <pkg>:arm64` would need arm64 added to apt
  (`dpkg --add-architecture`), which needs sudo. So don't use apt.
- Instead, fetch the `.deb` files directly from the official ports archive (`libc6`, plus the optional ones only
  if needed):
  - `ports.ubuntu.com/ubuntu-ports/pool/main/g/glibc/libc6_2.31-0ubuntu9.18_arm64.deb`
  - `.../pool/main/g/gcc-10/{libstdc++6,libgcc-s1,libatomic1}_10.5.0-1ubuntu1~20.04_arm64.deb`
- Verify each sha256 against focal-updates' signed `InRelease` → `main/binary-arm64/Packages.xz`.
- Unpack with `dpkg-deb -x` (or `ar` + `tar`) into a private folder, then hash every extracted file into a
  manifest.

### 5.3 Will the board's `libcdsprpc.so` load under a newer glibc, and what are the risks?

- **Compatibility [I]:** glibc keeps old symbol versions. A library that needs only GLIBC_2.17 (the board's
  `libcdsprpc.so`, `liblog.so.0` [?]) should load unchanged under glibc 2.31. `ioctl`, `mmap` and `pthread`
  depend on the kernel ABI, not the glibc version. glibc 2.31 supports kernel 4.19.
- **Risks** [I unless marked], and how the plan handles each:

  | Risk | Handling |
  | --- | --- |
  | **Mixing loaders.** The private `libc.so.6` only works with its own `ld-linux-aarch64.so.1`. Every process must start through the private loader (`$PRIV/lib/ld-linux-aarch64.so.1 --library-path $PRIV/lib:$SNPE/lib:/usr/lib <binary>`), with **no `LD_LIBRARY_PATH` pointing at the private libc** in the parent shell; otherwise system tools in that shell would break | Plan step 2 checks the resolved libraries with `--list` |
  | **Search order.** `/usr/lib` must come after the private folder, so that `libcdsprpc.so` and `liblog.so.0` come from the board while libc, libm and libstdc++ come from the private folder | Plan step 2 |
  | **System cache and data files.** The private loader also reads `/etc/ld.so.cache`; glibc 2.31 reads the 2.27 cache format. NSS, locale and gconv modules from the 2.27 system must not be loaded into a 2.31 process | Run with `LC_ALL=C`; `snpe-net-run` does no user/host lookups [?] |
  | **One libstdc++ per process.** Plan: load only the board's `libstdc++.so.6.0.35` (built for this glibc 2.27 image, so it should run under 2.31 [I]), with no second copy. The board's `libcdsprpc.so` doesn't need libstdc++ [E] | Plan step 2 checks it with `--list` |
  | **ION / FastRPC threads.** FastRPC opens `/dev/adsprpc-smd` and `/dev/ion` and starts its own threads with the private `libpthread`. That is a kernel interface, not a glibc one | Unverified until the validator runs |
  | **Child processes.** Anything `snpe-net-run` might exec would use the system loader | [?] Not expected |
  | **Shared DSP.** Other lab users may use the cDSP | Coordinate time slots |

### 5.4 The `snpe-diagview` gap

- [E] The ubuntu-gcc9.4 target ships no `snpe-diagview`, and the aarch64 oe one needs glibc 2.34.
- [E] The SDK's own benchmark tool (`benchmarks/SNPE/snpebm`) runs **host-side** `snpe-diagview --input_log` on
  `SNPEDiag_0.log` files pulled from the device. That indicates the log format is meant to be read on the host.
- [?] Not yet confirmed with a log from this board. Plan step 3 pulls the first `SNPEDiag_0.log` and reads it with
  the x86_64 `snpe-diagview` on the conversion host, which needs approval.

## 6. Bounded test plan for route B (nothing run yet; each step needs approval)

Rules for every step:
- **Read-only for system files.** Nothing is installed, and no system file, service, permission or environment
  file is changed.
- **Writes go only to one work folder on the user-local partition** (`<user-local>/umetrack_b/`), never to the
  full root filesystem. Vincent confirms which folder and owner to use.
- Check for other users' jobs before each board step.
- Raw logs come back to `results/raw/eb5-1/`.
- Stop on any unexpected error.

1. **Prepare on the Mac or the conversion host.**
   - Download and verify focal `libc6` (and only if needed the optional GCC-runtime packages), and unpack them to
    `priv/`.
   - Assemble `snpe/` (2.33.2 ubuntu-gcc9.4 `bin`: `snpe-net-run`, `snpe-platform-validator`; `lib`:
     `libSNPE.so`, `libPlatformValidatorShared.so`, `libSnpeDspV66Stub.so`, `libcalculator.so`) and `dsp/`
     (`libSnpeDspV66Skel.so`, `libCalculator_skel.so`).
   - Add the models (`encoder_float.dlc` `d0342d35…`, `encoder_int8.dlc` `c56fd538…`), Part A's 7 smoke crops and
     a `MANIFEST.sha256`.
   - Push them with `adb push` into the work folder, then run `sha256sum -c` on the board.
2. **Loader check.**
   - `priv/lib/ld-linux-aarch64.so.1 --list --library-path priv/lib:snpe/lib:/usr/lib snpe/bin/snpe-net-run`
   - Expect every library resolved: libc, libm, libdl, libpthread and librt from `priv/`; libstdc++, libgcc_s and
     libatomic from the board (or `priv/` if the fallback is used); `libcdsprpc.so` and `liblog.so.0` from
     `/usr/lib`; `libSNPE.so` from `snpe/lib`.
   - Then `... snpe/bin/snpe-net-run --version`, which must print `2.33.2.250410134701_117956`.
3. **CPU float smoke.**
   - `encoder_float.dlc` on the 7 smoke crops, `--runtime_order cpu --profiling_level detailed`, through the
     private loader, in a new output folder.
   - Pull `output/`, the run log and `SNPEDiag_0.log`.
   - Read `SNPEDiag_0.log` with the x86_64 `snpe-diagview` on the conversion host. This also tests 5.4.
   - Compare with Part B's reader against the agreed CPU criteria (max_abs ≤ 1e-3, per-crop rel_l2 ≤ 1e-4 vs
     Part A's references). The backend must be verified as CPU.
4. **DSP platform validator.**
   - `snpe-platform-validator --runtime dsp --coreVersion --libVersion --testRuntime --unsignedPD ON --debug`
   - Use `ADSP_LIBRARY_PATH="<work>/dsp;/usr/lib/rfsa/adsp;/dsp"`, so our `libCalculator_skel.so` and
     `libSnpeDspV66Skel.so` are found before the image's 1.x files.
   - Expect core version V66 and a passing unit test. Judge by the test result, not by the validator's
     "prerequisites" line, which checks fixed system paths.
5. **INT8 on the DSP, smoke only.**
   - `encoder_int8.dlc` on the 7 smoke crops: `--use_dsp --platform_options unsignedPD:ON --profiling_level
     detailed`, with the same `ADSP_LIBRARY_PATH`.
   - **DSP evidence on every layer** is required, and any fallback is a failed accelerator run.
   - Judge by the agreed `tolerances.dsp_int8_vs_reference` (gross checks). The formal 335-crop run and the pose
     replay (`tolerances.dsp_int8_pose`) come only after the smoke passes.
   - Timing is a separate later step, following CLAUDE.md's timing rules.

## 7. Route A (installed SNPE 1.52), for completeness

- [E] It runs, and the image includes a V66 DSP skel for 1.x (`libsnpe_dsp_v66_domains_v2_skel.so`).
- [E] It can't load our 2.33.2 DLCs.
- [I] It would need SNPE 1.52's own converter and quantizer, plus an ONNX export the 1.52 converter accepts. That
  means a different SDK release from the one pinned for this project (CLAUDE.md requires the same release on host
  and board), a new conversion, and new parity checks. It is not recommended unless route B fails.

## 8. What needs Vincent

1. **Disk:** the root filesystem is **100% full**. We'll use only the user-local partition. Please confirm which
   folder and owner we may use. ADB runs as root, so files would otherwise be root-owned.
2. **Approval for a private runtime folder:** a user-space glibc 2.31 from the official Ubuntu focal `libc6`
   package (GCC-runtime packages only as a fallback), used only by our processes through their own loader. Nothing
   system-wide changes.
3. **DSP access policy:** confirm that unsigned-PD cDSP use is allowed on this shared board, and agree time slots
   so other users' runs aren't disturbed.
4. **Account:** confirm whether runs should use a non-root benchmark account rather than root over ADB. The
   device nodes are world read/write.
5. **Optional:** whether the image could gain a newer userspace (for example Ubuntu 20.04), which would remove the
   need for a private glibc.
