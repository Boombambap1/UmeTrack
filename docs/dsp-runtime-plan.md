# DSP runtime plan: INT8 on a Hexagon DSP, target board eb5 (pending readiness check)

Part B, 2026-11-28.

**Status of the target board.** The DSP/GPU work is moving from the RB5 to **eb5**, which is pending its
readiness check. Its OS, SoC/DSP architecture, FastRPC setup and device access are **not known yet**, and nothing
in this plan assumes them. Where this plan refers to the RB5, it is labelled as such and is history, not a fact
about eb5.

**Sources, all read-only:**
- the unpacked QAIRT 2.33.2.250410 SDK, on the Mac;
- a scratch clone of `github.com/quic/fastrpc`, which was not built and is not in this repo;
- this repo's own results.

No board command was run, nothing was built, and nothing was installed.

Labels:
- **[E] evidence:** read directly from a binary, header, doc or source file.
- **[I] inference:** reasoning from that evidence; check it on eb5.
- **[?] open:** not determined.

## Key points first

1. **Only the INT8 DLC can run on a V66 DSP.** [E] The SNPE2 migration guide says: "The DSP runtime for SOCs with
   V66 CDSP does not support running a float DLC. The DLC must be quantized." The INT8 DLC now exists:
   `encoder_int8.dlc`, sha256 `c56fd53866eed2eef2bd5ed7515289d5d55f19f523408da67a809bf7f9cffcff`
   (`results/int8/summary.md`).
   - The V66 files below apply **only if eb5's DSP is Hexagon V66** [?].
   - The SDK also ships `hexagon-v68/v69/v73/v75/v79`, which would need their own stub/skel pair.
2. **Which FastRPC library and domain the runtime asks for.** [E] On both candidate CPU targets, the SNPE V66 stub
   links **`libcdsprpc.so`** directly (an ELF NEEDED entry, under that unversioned name) and opens
   `file:///libSnpeDspV66Skel.so?snpe_skel_handle_invoke&_modver=1.0&_dom=cdsp`, i.e. the **cDSP domain**.
   An `&_dom=adsp` variant also exists, chosen per SoC.
   - [E] Neither the stub nor `libSNPE.so` contains `libadsprpc`, ION, `/dev/ion` or DMA-heap names.
   - [I] Buffer allocation goes through `rpcmem_*` inside `libcdsprpc`.
3. **Unsigned PD.** [E] SNPE2 defaults to an unsigned PD and ships only unsigned skels. [I] eb5 must therefore
   allow unsigned PDs on its DSP and provide the DSP-side shell for that domain (`fastrpc_shell_unsigned_3` for
   the cDSP). Neither the SDK nor quic/fastrpc contains it.
4. **Two candidate CPU targets, decided only after eb5's readiness check:** `aarch64-oe-linux-gcc11.2` (needs
   GLIBC ≤ 2.34) or `aarch64-ubuntu-gcc9.4` (needs GLIBC ≤ 2.29). See section C.
5. **The FastRPC user library comes from eb5's image if it has one**, after Vincent confirms it. Otherwise it comes
   from quic/fastrpc v1.0.9, cross-built by Part B (section B).

---

## A. SDK DSP inventory (QAIRT 2.33.2.250410, build 250410134701_117956)

### A.1 CPU-side files for both candidate targets: size and sha256 [E]

| File | `aarch64-oe-linux-gcc11.2` | `aarch64-ubuntu-gcc9.4` |
| --- | --- | --- |
| `lib/libSnpeDspV66Stub.so` | 1,160,960 B, `66a21c461f4f8bfa2d469cd6e86b87e5f6869b1d85040f5cf19f0d77c2267738`, SONAME `libSnpeDspStub.so` | 1,148,616 B, `dc7892446a1537c71ebb7aa1a77b3685626af96557744710dfd3f9e82ad17248`, SONAME `libSnpeDspV66StubInternal.so` |
| `lib/libcalculator.so` (validator DSP test stub) | 10,216 B, `fecf9960d2cb81b0dd38e43f039260e03175bd243e7fcdd32121d5b1d44c02f5` | 10,160 B, `e9dc8a3c526ba24f9c5ec9a4ba90dc69944572b7e12f31b2fe7b125475781094` |
| `lib/libSNPE.so` | 21,522,304 B, `f43ca6e72c05db526b4cf4336a10bea388fcfea6ccc0fa7e74a98a6ab2d9d9bc` (same as the CPU package) | 21,096,352 B, `6ebe5dd5d823087b867d781a5a7f3ad1ad16e18a0e204a9a65fe37213f142a4e` |
| `lib/libPlatformValidatorShared.so` | 16,464,624 B, `ec5688fa5cb07e2152ad19a1524803eb3e5826f8c8d9d30be06064c4461c6de3` | 16,063,248 B, `82e1fb90b4051de895234a8227a6f9b81692b15641e567afd137ffc754266899` |
| `bin/snpe-net-run` | 571,576 B, `587043a3b6466df57d169f44b8b774f6ccf48e370e771c839d59ab366af90de8` | 563,320 B, `8ce3e67493fb8fee62c12579820b131acde70830d370d64bb231d6e03ee85c6e` |
| `bin/snpe-platform-validator` | 16,481,464 B, `e508dae2500b54948679b2561fb72c8a98cd7a645e1ce25e9cd984e1d9b3ef32` | 16,104,672 B, `f35e4888097e058d24dc011593c06f174a5b153f51200a1dda7c66d61d4deff4` |
| `bin/snpe-diagview` | 633,736 B, `3337fb2c54c5756ab9033ffef59ca62b4bc81935397aba149d14ebc5302800dd` | **not shipped** for this target [E] |
| Highest GLIBC symbol version (stub, `libSNPE.so`) | GLIBC_2.34 | GLIBC_2.29 |
| SDK device table (`overview.html`) | QRB5165LE: CPU/GPU Yes, DSP V66, AIP Yes | QRB5165U: CPU/GPU Yes, DSP V66, AIP Yes |

- [I] On the ubuntu-gcc9.4 target, per-layer runtime evidence (`SNPEDiag.log` → text) would need
  `snpe-diagview` from another build. Part B's `backend_verified` relies on that text, so this has to be solved
  before an accelerator run counts. One option is running `snpe-diagview` on the Mac or the conversion host from the
  x86_64 build, after copying the log back. [?] It is not yet checked that the x86_64 `snpe-diagview` reads an
  aarch64 log.
- [E] `lib/aarch64-ubuntu-gcc9.4/` also contains `libQnnDsp*`, `libSnpeHta.so` and HTP V68 files. These aren't
  needed for SNPE on V66.

### A.2 DSP-side files, `lib/hexagon-v66/unsigned/` (Hexagon `QUALCOMM DSP6` 32-bit ELF) [E]

| File | Bytes | sha256 | Notes |
| --- | --- | --- | --- |
| `libSnpeDspV66Skel.so` | 2,417,736 | `acd0f335339372227e2a260b3bfbf96d747031c0bb34ea13f23a074ef59898b6` | SNPE DSP skel; contains "Could not acquire VTCM. Required for V66" |
| `libCalculator_skel.so` | 5,472 | `0e76068b1f745b49d3b4a14fad98a9f16282229553998ae8655525fe1d0b9ac7` | validator DSP test skel; NEEDED `libgcc.so` (DSP side) |
| `libQnnDspV66Skel.so` | 2,417,736 | `c84890d0b7f0c28127a612e093a78c9c58f9515c366ff2c982db337463647b3d` | QNN only (same size, different bytes) |
| `libQnnDspV66.so` | 2,788,168 | `ff880dfa88c712b966e49b2d3163912d1995afa188ba9d80bf5fdd31b34be0c4` | QNN only |
| `libQnnSaver.so` | 993,216 | `1690b023adcc690608cbac4de659359ec7ef09a5bb7d265d01930a68104a1516` | QNN only |
| `libQnnSystem.so` | 796,064 | `0ca7ab92b3870e56d6b155d1bec591cfabb750b58b643b74e0163ecd19693a3d` | QNN only |

The skels are shared by both CPU targets. Only `unsigned/` exists, with no signed skels. No `fastrpc_shell*` or
`testsig*` file exists anywhere in the SDK [E].

### A.3 Linkage and dynamically loaded names [E unless marked]

**`libSnpeDspV66Stub.so`, both targets**
- NEEDED: **`libcdsprpc.so`** plus libc/libstdc++/libm/libgcc_s. ubuntu-gcc9.4 also lists `libdl.so.2`,
  `libpthread.so.0` and `ld-linux-aarch64.so.1`.
- RPATH / RUNPATH: a Qualcomm build-machine path ending in `hexagon-sdk-4.1.0/ipc/fastrpc/remote/ship/UbuntuARM_aarch64`.
  [I] It was linked against Hexagon SDK 4.1.0's `libcdsprpc`. That path won't exist on eb5, so lookup falls
  through to `LD_LIBRARY_PATH` and the system paths.
- FastRPC imports:

  | Target | Count | Symbols |
  | --- | --- | --- |
  | oe-gcc11.2 | 14 | `remote_handle64_{open,invoke,close,control}`, `remote_handle_control`, `remote_session_control`, `remote_register_dma_handle`, `remote_register_buf_attr`, `rpcmem_{init,deinit,alloc,free,to_fd}`, plus `dlopen`/`dlsym` |
  | ubuntu-gcc9.4 | 12 | the same minus `remote_handle64_control`, `rpcmem_init` and `rpcmem_deinit` |

- Skel URIs: the same on both targets.
  - `file:///libSnpeDspV66Skel.so?snpe_skel_handle_invoke&_modver=1.0&_dom=cdsp`
  - `...&_dom=adsp`
  - a V65 `cdsp` URI
- Nearby strings: "Unknown SoC (SnapdragonModel)", "fail to set platform variable(s) including sodId, socModel,
  processorType, skelFilePath", `/sys/devices/soc0/soc_id`. [I] The domain and skel are chosen from the detected
  SoC, so eb5's SoC must be one SNPE recognises.
- Unsigned-PD strings: `stubLoadUnsignedPDSupportedFuncs`, "DspTransport.createUnsignedPD unsigned PD or
  DSPRPC_GET_DSP_INFO not supported by DSP", "… unable to load unsigned PD".

**`libSNPE.so`, both targets**
- It doesn't link FastRPC. It **dlopens `libcdsprpc.so`** for zero-copy (`rpcmem_to_fd`).
- It loads the stub by name (`libSnpeDspV66Stub` in its backend table).
- It has "Checking unsigned PD session" / "Checking signed PD session".
- Neither `libSNPE.so` nor the stub reads `ADSP_LIBRARY_PATH`. [I] That variable is read inside `libcdsprpc`.

**`libcalculator.so`, the validator's DSP test**
- NEEDED `libcdsprpc.so`.
- URI `file:///libCalculator_skel.so?Calculator_skel_handle_invoke&_modver=1.0`, with **no `_dom`**. [I] It
  therefore runs on the FastRPC library's default domain, which is cDSP for `libcdsprpc` (B.2).

**`snpe-platform-validator`, both targets**
- It checks for prerequisites at `/usr/lib{,64}/lib{a,c}dsprpc.so` and loads `libcalculator.so`.
- Options: `--unsignedPD OFF|ON`.
- Messages: "Also make sure ADSP_LIBRARY_PATH points to directory containing skels.", "Please use testsig if
  using unsigned images."
- [I] A bundle-local `libcdsprpc.so` may still be reported as an "Absent" prerequisite even when the test itself
  can load it. Judge by the unit-test result.
- History (RB5, not eb5): the RB5's 2026-11-21 validator run reported a missing `/usr/lib/libadsprpc.so` and a
  failed unit test (`results/rb5-readiness.json`).

**DMA-buffer / ION:** no `libdmabufheap`, `libion`, `/dev/ion` or `dma_heap` strings in the stub or `libSNPE.so`
on either target [E]. The heap is whatever the FastRPC library uses; quic/fastrpc uses `/dev/dma_heap/system`
(B.3).

### A.4 What the SDK docs say

- **Library search** (SNPE "DSP Runtime" page) [E]:
  - `ADSP_LIBRARY_PATH` must name the directory holding the skels, without the file name. It is
    **semicolon-separated and quoted**, and is used for both ADSP and CDSP.
  - Example: `export ADSP_LIBRARY_PATH="<path_to_dsp_skel>;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"`.
  - "For embedded linux automotive" the docs require `/usr/lib/rfsa/adsp` and `/dsp`.
  - [I] For a bundle: `ADSP_LIBRARY_PATH="$SNPE_DSP_RT/dsp;/usr/lib/rfsa/adsp;/usr/lib/dsp;/dsp"`, adjusted to the
    paths eb5's image actually uses.
- **Signing / unsigned PD** [E] (SNPE2 migration guide): "SNPE2 defaults to using Unsigned PD. SNPE2 delivers
  unsigned skel files. In order to use a Signed PD, the skels must be signed by the customer, and the signed PD
  must be explicitly requested at runtime." The runtime options are:
  - `snpe-net-run --platform_options unsignedPD:ON|OFF`;
  - `snpe-platform-validator --unsignedPD ON|OFF`.

  [I] We can't sign skels, so eb5 must accept unsigned PDs.
- **Float on V66:** see key point 1 [E].
- **Per-channel quantization on V66:** not stated in the docs. The only mention is an old release note, "SNPE
  DSP: Fix axis quantization …" [E]. It needs testing on eb5 (`results/int8/summary.md`).
- **Documented basic DSP test** [E] (tools page): `snpe-platform-validator --runtime dsp [--coreVersion]
  [--libVersion] [--testRuntime] [--targetPath DIR] [--debug]`. Copy the stub, the calculator stub,
  `libCalculator_skel.so` and the runtime skel. [I] For V66 that means `libSnpeDspV66Stub.so`, `libcalculator.so`,
  `libCalculator_skel.so` and `libSnpeDspV66Skel.so`.

---

## B. FastRPC user library (`libcdsprpc.so`): quic/fastrpc

Use this only if eb5's image doesn't already provide a working `libcdsprpc.so`, as confirmed by Vincent and the
readiness check.

### B.1 Release, license, build [E]

| Item | Value |
| --- | --- |
| Latest release tag | **`v1.0.9`**, commit `89508eaeed55833bcb381fafa91e2224201f4ad7` (2026-11-13); `main` is 13 commits ahead (HEAD `0cb441b9`, 2026-11-26); the previous tag `v1.0.8` is `d2475196…` (2026-09-11) |
| License | BSD-3-Clause, so it can be redistributed with the license file included |
| Build system | GNU autotools (`configure.ac`, `Makefile.am`, `./gitcompile`) with libtool; shared libraries only |
| Build dependencies | C/C++ compiler, autoconf ≥ 2.63, automake ≥ 1.10, libtool, pkg-config, **libyaml** (`yaml-0.1`), **libbsd** (`libbsd-overlay`; the README builds libmd first) |
| Runtime dependencies | `-ldl -lm`, plus libyaml and libbsd |

### B.2 Libraries and default domains [E] (`src/Makefile.am`)

| Library | `DEFAULT_DOMAIN_ID` | Domain |
| --- | --- | --- |
| `libadsprpc.so` | 0 | ADSP |
| `libsdsprpc.so` | 2 | SDSP |
| **`libcdsprpc.so`** | **3** | **CDSP**, the one the SNPE stub links |

There are also listener modules and daemons for each domain (`adsprpcd`, `cdsprpcd`, `sdsprpcd`, `gdsprpcd`).
- [E] The library exports all 14 symbols imported by the oe-gcc11.2 stub, which covers the ubuntu stub's 12.
- [I] There is ABI risk, because the stubs were linked against Hexagon SDK 4.1.0's `libcdsprpc`. Only a run on
  eb5 can show it works.
- [E] `Docs/daemons.md`: the daemons are optional for dynamic PDs; without them, exception details aren't logged.

### B.3 Kernel interface, device nodes, groups, DMA heap [E]

- **Device nodes:** the upstream misc device nodes `/dev/fastrpc-{adsp,cdsp,cdsp1,sdsp,gdsp0,gdsp1}` and their
  `-secure` variants (`inc/fastrpc_ioctl.h`). The downstream `/dev/adsprpc-smd` appears only in comments.
- **DMA heap:** buffers are allocated from **`/dev/dma_heap/system`** (`src/rpcmem_linux.c`).
- **udev rules** (`files/60-fastrpc.rules`):
  - `/dev/fastrpc-*dsp` are set to `root:fastrpc 0640`;
  - the `dma_heap/system` node gets `setfacl -m g:fastrpc:rw`;
  - group `fastrpc` comes from a sysusers file;
  - users must be in that group.
- **Unsigned-PD shell:** `fastrpc_shell_unsigned_<domain>`. It is searched in the configured DSP library paths
  (Linux default `;/usr/lib/rfsa/adsp;/usr/lib/dsp;`, plus `/usr/share/qcom/hexagon/<arch>`), then in
  `/vendor/dsp/`. Not included in the repo.
- [I] If eb5 runs a downstream Qualcomm kernel (`/dev/adsprpc-smd`), quic/fastrpc v1.0.9 doesn't apply. eb5 would
  then need its vendor image's own FastRPC library. This is a readiness-check question.

### B.4 Pinned revision and build route (only if eb5 needs it)

- **Pin:** tag `v1.0.9` = `89508eaeed55833bcb381fafa91e2224201f4ad7`. Record it and the sha256 of every built file
  in `configs/experiment.yaml` and in the bundle's `MANIFEST.sha256`.
- **Route 1: native build on eb5** in an account-owned folder (Steven runs it). It needs a compiler, autotools,
  pkg-config and libyaml/libbsd development files on eb5, none of which is known yet [?].
- **Route 2: cross-compile on the conversion host, no sudo (preferred).**
  - Toolchain: a user-space AArch64 toolchain, i.e. the Arm GNU Toolchain tarball, or Ubuntu cross packages
    unpacked with `dpkg -x`. Downloading it needs approval.
  - Dependencies: libyaml, libmd and libbsd built **static and PIC** into a user prefix, so the result depends
    only on libc/libdl/libm/libgcc_s.
  - The cross sysroot's glibc must not be newer than eb5's. [I] For example, Ubuntu 22.04's 2.35 is too new for a
    GLIBC ≤ 2.29 target, so the toolchain is chosen only after eb5's glibc is known.
  - This route doesn't depend on eb5's packages and leaves eb5 unchanged.

---

## C. DSP runtime bundle vs what Vincent provides

### C.1 Part B bundle: target decided after eb5's readiness check

Decision rule:
- **`aarch64-oe-linux-gcc11.2`** if eb5 is an OE/Yocto-style image, or any image with glibc ≥ 2.34 and the same
  system libraries as the CPU package.
- **`aarch64-ubuntu-gcc9.4`** if eb5 runs Ubuntu (for example a QRB5165U-style image). The SDK lists that target
  for QRB5165U.
- If eb5's glibc is older than 2.29, neither target fits as-is, so stop and discuss.

Bundle contents, for either target:

| Path in bundle | Source | Purpose |
| --- | --- | --- |
| `bin/snpe-net-run`, `bin/snpe-platform-validator` | SDK `bin/<target>/` | runner and validator |
| `bin/snpe-diagview` | SDK `bin/aarch64-oe-linux-gcc11.2/` (oe target only) | per-layer runtime text; for ubuntu-gcc9.4 see A.1 |
| `lib/libSNPE.so`, `lib/libPlatformValidatorShared.so` | SDK `lib/<target>/` | runtime |
| `lib/libSnpeDspV66Stub.so`, `lib/libcalculator.so` | SDK `lib/<target>/` | DSP stub, validator test stub |
| `lib/libcdsprpc.so` (+ `.so.1`, `.so.1.0.0`) | **only if eb5 lacks one**: quic/fastrpc v1.0.9, route 2 | FastRPC user library, cDSP default domain; must be findable as exactly `libcdsprpc.so` |
| `dsp/libSnpeDspV66Skel.so`, `dsp/libCalculator_skel.so` | SDK `lib/hexagon-v66/unsigned/` | DSP side; `ADSP_LIBRARY_PATH` points here (only if eb5's DSP is V66) |
| `model/encoder_int8.dlc` | Part B, sha256 `c56fd538…` | the INT8 DLC (never the float DLC on V66) |
| `LICENSES/`, `BUILD.txt`, `MANIFEST.sha256` | — | provenance: SDK build, target, fastrpc commit and toolchain if built, hashes |

Not shipped:
- signed skels, testsig or DSP shell;
- QNN DSP files;
- anything installed system-wide.

### C.2 Vincent (eb5 infrastructure) must provide or confirm

1. **Basic facts:** eb5's OS, glibc, kernel, SoC and DSP architecture (V66 or another `hexagon-vNN`). These decide
   the target in C.1.
2. **FastRPC library:** whether eb5's image ships a working **`libcdsprpc.so`**, and where. If it doesn't, Part B
   ships quic/fastrpc v1.0.9 (B.4). That only works with the upstream `/dev/fastrpc-*` kernel driver.
3. **Kernel driver and device node:** a FastRPC device node for the compute DSP exists (for example
   `/dev/fastrpc-cdsp`), and the DSP firmware is loaded and running.
4. **Access for the benchmark account:**
   - read/write on that device node;
   - read/write on the DMA heap the FastRPC library uses (for example `/dev/dma_heap/system`).

   For example through a `fastrpc` group, without changing anything else.
5. **Unsigned PD:** eb5's DSP image accepts unsigned dynamic PDs, and `fastrpc_shell_unsigned_<domain>` is present
   in a searched location. If only signed PDs are possible, the skels would need signing, which Part B can't do
   [I].
6. Optional: the cDSP RPC daemon running, for DSP exception logs.

### C.3 Read-only checks for eb5's readiness check

Run these with approval for each eb5 command:

| What | Command |
| --- | --- |
| OS and toolchain | `cat /etc/os-release`, `uname -a`, `ldd --version` |
| SoC | `cat /sys/devices/soc0/soc_id /sys/devices/soc0/machine` |
| DSPs | `cat /sys/class/remoteproc/*/name /sys/class/remoteproc/*/state` |
| Device nodes | `ls -l /dev/fastrpc-* /dev/adsprpc-smd /dev/dma_heap/ 2>/dev/null` |
| Group membership | `id` |
| FastRPC library | `ldconfig -p \| grep -E 'cdsprpc\|adsprpc'` |
| DSP shell and libraries | `ls /usr/lib/dsp /usr/lib/rfsa/adsp /dsp /vendor/dsp 2>/dev/null` |

Then, once the bundle is unpacked:
1. `ldd lib/libSnpeDspV66Stub.so`;
2. `snpe-platform-validator --runtime dsp --coreVersion --libVersion --testRuntime --unsignedPD ON --debug`;
3. a single `snpe-net-run --use_dsp --platform_options unsignedPD:ON` with `encoder_int8.dlc` on the 7 smoke crops.

The per-layer runtime must be DSP; a silent CPU fallback is a failed accelerator run. The INT8 acceptance criteria
must be agreed and declared in `configs/experiment.yaml` before any formal DSP comparison
(`docs/int8-acceptance-proposal.md`).
