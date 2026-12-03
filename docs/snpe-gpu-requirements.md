# SNPE GPU runtime requirements vs Mesa Rusticl/Freedreno on the RB5

Read-only investigation, 2026-11-28, Part B. No board command was run and nothing was installed. It answers
Steven's question: does SNPE 2.33.2.250410134701_117956's GPU runtime have requirements or extensions that
would rule out Mesa Rusticl (OpenCL) on Freedreno for the RB5 (QRB5165, Adreno 650)?

Each point is labelled:
- **[E] evidence:** read directly from the SDK binaries, headers or docs.
- **[I] inference:** reasoning from that evidence. It may be wrong and should be checked on the board.
- **[?] open:** not determined from static analysis.

## Short answer

Nothing found **rules out** Rusticl/Freedreno with certainty. Several checks are built around Qualcomm's
own Adreno OpenCL driver, and at least two of them are likely to fail on a non-Qualcomm driver:
- [E] Kernels are built with `-cl-std=CL2.0`, and the binary also contains Qualcomm-only compiler flags
  (`-qcom-*`).
- [E] The code looks for a `Compiler ` version field in `CL_DRIVER_VERSION`.

The docs describe the GPU runtime only as "Adreno GPU". They never mention a third-party OpenCL
implementation [E]. Whether SNPE initialises on Rusticl can only be settled on the board, using the checks
at the end of this doc. The board currently reports **zero OpenCL platforms** (Steven's
`results/rb5-gpu-readiness-2026-11-28.json`, on his branch `codex/rb5-cpu-results-gpu-readiness`), so none
of this can be tested yet.

## What was inspected

| Item | Value |
| --- | --- |
| SDK copy | local unpacked SDK, `qairt/2.33.2.250410` (Mac, read-only) |
| `sdk.yaml` | `version: 2.33.2`, `build_id: 250410134701_117956`, `qnn_backend_api_version: 2.18.0`; sha256 `b7086b72b9741dc721a1fc518d0e2d09b27b7f31aa839bde6c4f9172402ae5db` |
| `lib/aarch64-oe-linux-gcc11.2/libSNPE.so` | 21,522,304 bytes, sha256 `f43ca6e72c05db526b4cf4336a10bea388fcfea6ccc0fa7e74a98a6ab2d9d9bc`. This is byte-identical to the board's staged runtime and to the CPU runtime package (`docs/rb5_cpu_runtime_setup.md`) |
| `lib/aarch64-oe-linux-gcc11.2/libQnnGpu.so` | 6,528,216 bytes, sha256 `c337a6256a3e53e0d7716f57155188fa68a75f2524d98e93b75e808448f27fa1` (QNN GPU backend, for comparison) |
| Tools | macOS `objdump` (Apple LLVM 21) for `-p`, `-T` and `-d` on the AArch64 ELF; `strings`; `xxd`. Docs were converted from HTML to text and searched. |

The disassembly is only used to locate the code that references a string, and the comparisons or branches
around it. No function was fully reverse-engineered.

## 1. Which library implements the GPU runtime, and how OpenCL is loaded

- [E] `libSNPE.so` NEEDED lists only `libatomic.so.1`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1` and
  `libc.so.6`, with RPATH `$ORIGIN`. It imports no `cl*` symbol (0 of 410 undefined dynamic symbols). It
  does import `dlopen`, `dlsym`, `dlerror` and `dlclose`.
- [E] `libSNPE.so` contains the GPU backend itself:
  - `qnn::gpu::opencl::DriverLoader` and `qnn::gpu::backend::*` classes;
  - GPU kernel names, such as `convolution_horizontal_reduced_reads_1x1_fp16` and `image2d_to_buffer_half`;
  - the GPU mode strings `gpu_float32_16_hybrid` and `gpu_float16`.

  It never contains the string `libQnnGpu.so`.
- [I] So `snpe-net-run --runtime_order gpu` uses the GPU code inside `libSNPE.so` and does not need
  `libQnnGpu.so`. `libQnnGpu.so` is the separate QNN GPU backend for `qnn-net-run`. Its OpenCL function
  list, extension list and library paths are identical to `libSNPE.so`'s (same 68 `cl*` names, same 7
  extensions, same paths) [E].
- [E] The OpenCL library names embedded in `libSNPE.so` are all next to the string `loadOpenCLPointer`:

  | String | Code references |
  | --- | --- |
  | `LD_LIBRARY_PATH` | 1 |
  | `/libOpenCL.so` (suffix of the next entry, referenced on its own) | 1 |
  | `/lib64/libOpenCL.so` | 1 |
  | `/usr/lib64/libOpenCL.so` | 1 |
  | `/usr/local/lib64/libOpenCL.so` | 1 |
  | `/usr/lib/libOpenCL.so` | 1 |
  | `libOpenCL-pixel.so` | 4 |

  There is no `libOpenCL.so.1` string, and no bare `libOpenCL.so` reference.
- [I] The loader probably tries `<each LD_LIBRARY_PATH entry>/libOpenCL.so`, then the four absolute paths,
  then `libOpenCL-pixel.so`. The order was not traced [?].
- [I] It asks for the **unversioned** name `libOpenCL.so`. Steven found the board's loader at
  `/usr/lib/libOpenCL.so.1.0.0` (ocl-icd 2.3.5-1), loaded as `libOpenCL.so.1` by his probe. Whether
  `/usr/lib/libOpenCL.so` exists on the board was not recorded [?]. If it doesn't, SNPE would report
  "Unable to open OpenCL driver" even with a working ICD.
- [E] The QNN GPU op-package header (`include/QNN/GPU/QnnGpuOpPackage.h`) exposes `driverPath`, the "path to
  the OpenCL driver used by the backend". So the driver is found by path at runtime, not linked in.

## 2. Extensions, API functions and device checks

### OpenCL extension strings (`cl_qcom_*`, `cl_khr_*`, `cl_arm_*`)

| Extension | [E] in binary | [E] related strings | Mandatory? |
| --- | --- | --- | --- |
| `cl_qcom_recordable_queues` | yes | `clNewRecordingQCOM`, `clEndRecordingQCOM`, `clEnqueueRecordingQCOM`, `clRetainRecordingQCOM`, `clReleaseRecordingQCOM`; "Queue Recording enabled/disabled"; `disableQueueRecording` | [I] optional. These 5 functions have no "Unable to resolve symbol" message, unlike the core calls. The QNN GPU doc documents a `disable_queue_recording` option [E]. `snpe-net-run` has no such flag [E]. |
| `cl_qcom_perf_hint` | yes | `clSetPerfHintQCOM`; "Unsupported perf hint feature."; "OpenCL error setting performance hint" | [I] probably optional (it has a "not supported" path) [?] |
| `cl_qcom_priority_hint` | yes | "Priority hint feature is not supported"; "Unsupported priorityHint on this device" | [I] probably optional [?] |
| `cl_qcom_ext_host_ptr` | yes | — | [?] |
| `cl_qcom_ext_host_ptr_iocoherent` | yes | — | [?] |
| `cl_qcom_dmabuf_host_ptr` | yes | — | [?] [I] likely only for zero-copy / user-buffer paths |
| `cl_khr_gl_sharing` | yes | `clCreateFromGLBuffer`, `clEnqueueAcquire/ReleaseGLObjects`; "GL buffers are not supported on this platform" | [I] optional. The API has a query, `isGLCLInteropSupported` [E docs]. |
| `cl_khr_fp16` | **no** | — | — |
| any `cl_arm_*`, `cl_ext_*`, `cl_img_*`, `cl_intel_*` | **no** | — | — |

[E] No extension string appears in the binary as an explicit "required" check, and no message of the form
"extension X required" was found. [?] Whether a missing extension stops initialisation could not be
determined statically.

### OpenCL API functions (68 names, dlsym'd)

[E] Every name below has a matching "Unable to resolve symbol for <name> function" message, except the
7 listed under "No resolve message".

- **OpenCL 1.0/1.1 core:**
  - platform and device: `clGetPlatformIDs`, `clGetPlatformInfo`, `clGetDeviceIDs`, `clGetDeviceInfo`;
  - context: `clCreateContext`, `clCreateContextFromType`, `clGetContextInfo`;
  - queues: `clCreateCommandQueue`, `clFlush`, `clFinish`;
  - programs and kernels: `clCreateProgramWithSource`, `clCreateProgramWithBinary`, `clBuildProgram`,
    `clGetProgramInfo`, `clGetProgramBuildInfo`, `clCreateKernel`, `clCreateKernelsInProgram`,
    `clSetKernelArg`, `clGetKernelInfo`, `clGetKernelWorkGroupInfo`;
  - memory and transfers: `clCreateBuffer`, `clCreateSubBuffer`, `clEnqueueRead/Write/CopyBuffer`,
    `clEnqueueMapBuffer`, `clEnqueueMapImage`, `clEnqueueUnmapMemObject`, `clEnqueueRead/WriteImage`,
    `clGetImageInfo`, `clGetMemObjectInfo`, `clGetSupportedImageFormats`;
  - events: `clEnqueueNDRangeKernel`, `clWaitForEvents`, `clGetEventProfilingInfo`, `clSetEventCallback`;
  - `clGetExtensionFunctionAddress`;
  - Retain/Release for every object type.
- **Deprecated after 1.1:** `clCreateImage2D` (deprecated in 1.2) and `clGetExtensionFunctionAddress`.
- **OpenCL 1.2:** `clCreateImage`, `clEnqueueBarrierWithWaitList`, `clRetainDevice`, `clReleaseDevice`,
  `clGetKernelArgInfo`, `clUnloadPlatformCompiler`.
- **OpenCL 2.0 only:** `clCreateCommandQueueWithProperties`. [E] It has no resolve message, and neither does
  the 1.x `clCreateCommandQueue`. [I] It is probably chosen by version or optional.
- **GL interop (`cl_khr_gl_sharing`):** `clCreateFromGLBuffer`, `clEnqueueAcquireGLObjects`,
  `clEnqueueReleaseGLObjects`.
- **Qualcomm vendor functions:** `clSetPerfHintQCOM`, `clGetDeviceImageInfoQCOM` (both have resolve
  messages), plus the 5 `*RecordingQCOM` functions (no resolve message).
- **No resolve message:** `clCreateCommandQueue`, `clCreateCommandQueueWithProperties`, the 5
  `*RecordingQCOM` functions.

[E] No other OpenCL 2.x-only API (SVM, pipes, `clCreateProgramWithIL`, `clSetKernelExecInfo`) appears.

[I] The binary references `clGetDeviceImageInfoQCOM` the same way as the core calls. Whether a failed
lookup is fatal was not determined [?]. If it is, any non-Qualcomm driver fails at load time, because only
Qualcomm's driver exports that function.

### Checks the runtime makes (version, vendor, device)

| Check | Evidence | Pass condition / effect |
| --- | --- | --- |
| Platform version | [E] `CL_PLATFORM_VERSION` is split on spaces (two `getline(' ')` calls); the second word goes to `strtod`; then `fcmpe` against the constant `0x3ff3333333333333` (1.2); below it, "Unsupported OpenCL version: %0.3f" | [E] platform version must be ≥ 1.2 |
| Platform/device count | [E] "Invalid number of CLDevices detected: %u", "Failed to retrieve OpenCL devices" | [?] exact count accepted not traced |
| Device version | [E] `sscanf(CL_DEVICE_VERSION, "OpenCL %u.%u")` must return 2, else "Invalid device version: %s" | [I] any spec-conformant `CL_DEVICE_VERSION` passes (the spec requires the `OpenCL <major>.<minor>` prefix) |
| SoC identification | [E] strings `/sys/devices/soc0/soc_id`, `/sys/devices/system/soc/soc0/id`, `/sys/devices/soc0/sku`, and a SoC/Adreno table that includes `Adreno A650`, `SM8250`, `QRB5165`. In the device-init code, after the version check, a SoC lookup runs; if it fails or returns 0, "Unsupported SOC" is logged and error 10029 is returned | [I] the SoC is identified from sysfs, not from the OpenCL driver. On the RB5 this should resolve to QRB5165 → A650, if the board's kernel exposes `soc_id` [?] |
| Adreno tier allowlist | [E] `QnnGpu_DeviceProperties_t` has a field `char tierName[8]` ("GPU Adreno(TM) tier string") at offset 0x88. The code at offset 0x88 compares the string against 42 model numbers: `605 608 610 611 612 613 615 616 618 619 619L 620 621 623 630 635 640 642 642L 643 644 645 650 660 662 663 680 690 702 710 711 720 726 730 740 750 810 820 830 831 840 880`. No match gives "Adreno %s is not supported" and error 10008 | [E] `650` is in the list. [I] The tier string is built with `std::to_string` from an integer in the SoC-lookup result, so it does not depend on which OpenCL driver is installed |
| Image support | [E] "Unable to retrieve info for CL_DEVICE_IMAGE_SUPPORT", "Device does not support image memory" (error 10014 path) | [I] image support is required. The kernels use `image2d_t` / image2d-array memory [E: kernel names, `Image2DMemory` classes] |
| Device limits | [E] reads `CL_DEVICE_IMAGE2D/3D_MAX_*`, `CL_DEVICE_MAX_WORK_GROUP_SIZE`, `CL_DEVICE_MAX_MEM_ALLOC_SIZE`, `CL_DEVICE_MEM_BASE_ADDR_ALIGN` | [?] thresholds not traced |
| Driver/compiler version | [E] reads `CL_DRIVER_VERSION` ("OpenCL Driver version: %s"), then looks for the substring `Compiler ` to fill `compilerVersion[4]` ("GPU driver version {product, major, minor, patch}"); failure gives "Invalid OpenCL compiler version in: %s" (code paths with 10014 and -1) | [I] this matches Qualcomm's Adreno driver-version format. A driver whose `CL_DRIVER_VERSION` has no `Compiler ` field would hit this error. [?] Whether it is fatal was not determined |
| Kernel build options | [E] `" -cl-std=CL2.0 -cl-kernel-arg-info"`, and next to it `-qcom-unroll-threshold=`, `-qcom-enable-clbound`, `-qcom-enable-clbindless-mode6`, `-qcom-enable-clbindless-mode7` | [I] the GPU kernels are compiled as OpenCL C 2.0. A device without OpenCL C 2.0 support returns a build error for `-cl-std=CL2.0`. [I] `-qcom-*` are Qualcomm-compiler options; a different compiler would reject them as invalid build options. [?] Whether the `-qcom-*` flags are added unconditionally or only for certain tiers/compilers was not traced |
| Kernel source / binaries | [E] no `__kernel`, `#pragma` or `read_imageh` text in the binary (the kernel source is not stored as plain text); `clCreateProgramWithBinary` and a "kernel repository / kernel cache" (flatbuffer, versioned) | [I] cached kernel binaries are driver-specific and only an optimisation. [E docs] Kernel persistence is optional (QNN GPU backend doc) |

Other [E] strings: `OpenCL 3.0 Adreno(TM) 750` (in tensor-serialisation code; purpose not traced) and a list
of SoC vendors (`Qualcomm`, `MediaTek`, `Samsung`, `Nvidia`, …; next to `/proc/cpuinfo`-style CPU
detection, so [I] not part of the GPU check).

No string mentions `Mesa`, `rusticl`, `freedreno` or `turnip` [E].

## 3. What the SDK docs and sdk.yaml say

- [E] `sdk.yaml` (33 lines) lists release, build, host OS and Python/framework versions only. It has nothing
  about GPU, OpenCL or Adreno.
- [E] SNPE overview, "Supported Snapdragon Devices": the row for **QRB5165LE** lists toolchains
  `aarch64-oe-linux-gcc9.3, aarch64-oe-linux-gcc11.2` with CPU **Yes**, GPU **Yes**, DSP **V66**, AIP **Yes**.
  QRB5165U (`aarch64-ubuntu-gcc9.4`) is listed the same way. No OS image, driver or kernel version is stated.
- [E] SNPE setup / QNN Linux setup: "GPU backend kernels are written based on OpenCL. The GPU operations must
  be implemented based on OpenCL headers with [a minimum] version of OpenCL 1.2." That sentence is about
  writing UDO / op packages. It doesn't specify a driver.
- [E] `snpe-net-run` help, tools docs and the `DlEnums` API docs describe the GPU modes:
  - `gpu` / `--use_gpu` / `GPU_FLOAT32_16_HYBRID` (the default): "float16 storage, float32 math";
  - `gpu_float16` / `--use_gpu_fp16` / `GPU_FLOAT16`: "float16 data and math".

  Every runtime description says "Adreno GPU".
- [E] SNPE limitations: in HYBRID mode, intermediate data is half-float; in FLOAT16 mode, computation is also
  half-float, with "higher" risk to accuracy. There are per-layer size limits ("MaxPerGPUSize") given per
  Adreno model (A330, A430/A530 values only).
- [E] QNN GPU backend doc covers:
  - precision modes FP32 / FP16 / HYBRID / USER_PROVIDED;
  - kernel persistence (in-memory registry or on-disk repository);
  - performance hints and context priority;
  - a `disable_queue_recording` option (for `qnn-net-run` through backend extensions).
- [E] Error codes in the API docs: `SNPE_GPU_OPENCL_CHECK_FAILED = 808`, `SNPE_GPU_OPENCL_FUNCTION_ERROR = 809`.
- [E] No doc page found states a required Adreno driver version, a required OpenCL version for the runtime
  itself, or support (or lack of it) for Mesa or other non-Qualcomm OpenCL implementations.
- [E] fp16: no `cl_khr_fp16` string. The GPU kernels include `_fp16` / `_half` variants and the default mode
  stores data as fp16. [I] Even the default `gpu` mode uses half-precision storage, so the device must
  support half-precision image/buffer formats or `half` types. How SNPE checks for that was not found [?].

## 4. Summary for Rusticl/Freedreno

### Hard requirements, as far as the evidence shows

1. [E] An OpenCL library that can be dlopen'ed under one of the names in section 1. The names are
   unversioned (`libOpenCL.so`). A `libOpenCL.so.1`-only install is not on the list.
2. [E] Platform version ≥ 1.2, and a `CL_DEVICE_VERSION` that parses as `OpenCL %u.%u`.
3. [E] A SoC the built-in table recognises, with an Adreno tier in the allowlist. QRB5165 → A650 is in both.
   [I] This comes from sysfs, not from the OpenCL driver.
4. [I] Image support (`CL_DEVICE_IMAGE_SUPPORT`) and the image limits it queries.
5. [I] OpenCL C 2.0 kernel compilation (`-cl-std=CL2.0`).

### Qualcomm-specific dependencies

| Item | Mandatory? |
| --- | --- |
| `cl_qcom_recordable_queues` (5 functions) | [I] optional |
| `cl_qcom_perf_hint` | [I] optional |
| `cl_qcom_priority_hint` | [I] optional |
| `cl_qcom_ext_host_ptr`, `cl_qcom_ext_host_ptr_iocoherent`, `cl_qcom_dmabuf_host_ptr` | [?] |
| `clGetDeviceImageInfoQCOM` | [?] (resolved like a core call) |
| The `Compiler ` field in `CL_DRIVER_VERSION` | [?] |
| `-qcom-*` build options | [?] |

### What this implies for Rusticl/Freedreno (all [I] unless marked)

- The SoC and tier checks don't depend on the OpenCL driver, so they shouldn't rule Rusticl out by
  themselves.
- The checks most likely to fail on Rusticl are:
  - the `Compiler ` driver-version parse;
  - `clGetDeviceImageInfoQCOM` resolution;
  - `-cl-std=CL2.0`;
  - the `-qcom-*` build flags.

  Each one fails cleanly or not depending on code paths not traced here.
- Mesa's own capabilities (OpenCL C version, image and fp16 support on Freedreno A650) aren't covered by
  this SDK. They have to be read from the board, not assumed.
- Even if initialisation passed, SNPE's GPU kernels (and the "MaxPerGPUSize" limits) are written and tuned
  for Qualcomm's driver. Correctness on another driver would need the full numerical check, and the
  per-layer runtime evidence would still need to show `GPU`.

### Checks for the board once an OpenCL platform exists

All read-only. Run them under the benchmark account, with approval for any `rb5` command.

1. `ls -l /usr/lib/libOpenCL.so*` → does the unversioned `libOpenCL.so` name exist?
2. From `clinfo` or a small probe:
   - `CL_PLATFORM_VERSION` and `CL_DEVICE_VERSION`;
   - `CL_DEVICE_OPENCL_C_VERSION` / `CL_DEVICE_OPENCL_C_ALL_VERSIONS` (is 2.0 listed?);
   - `CL_DRIVER_VERSION` (does it contain `Compiler `?);
   - `CL_DEVICE_EXTENSIONS` (any `cl_qcom_*`? `cl_khr_fp16`?);
   - `CL_DEVICE_IMAGE_SUPPORT`;
   - whether `clGetExtensionFunctionAddressForPlatform(..., "clGetDeviceImageInfoQCOM")` is non-NULL.
3. `cat /sys/devices/soc0/soc_id /sys/devices/soc0/machine` → is the QRB5165 SoC identified?
4. Only then, a single bounded `snpe-net-run --runtime_order gpu` on one smoke crop, without
   `--enable_cpu_fallback`, at `--profiling_level detailed`. The first SNPE error message will match one of
   the strings in section 2 and show which check failed.

## Reproducing

All of these are read-only on the unpacked SDK. `$L` = `lib/aarch64-oe-linux-gcc11.2`.

```bash
objdump -p $L/libSNPE.so | grep -E 'NEEDED|RPATH'          # dynamic deps
objdump -T $L/libSNPE.so | grep '\*UND\*' | grep -E ' cl[A-Z]|dl(open|sym)'
strings -n 4 $L/libSNPE.so | grep -oE '^cl[A-Z][A-Za-z0-9]+$' | sort -u          # 68 API names
strings -n 4 $L/libSNPE.so | grep -oE 'cl_(qcom|khr|arm|ext)_[A-Za-z0-9_]+' | sort -u
strings -n 4 $L/libSNPE.so | grep -E 'libOpenCL|Adreno|Unsupported|Compiler |-cl-std|-qcom-'
objdump -d --no-show-raw-insn $L/libSNPE.so > libSNPE.dis   # then find adrp/add pairs referencing a string's address
```

Example: "Unsupported OpenCL version: %0.3f" is at file offset/vaddr `0x113a0a8`. It is referenced at
`0xb634c8`, where `0xb6310c` branches there after `fcmpe d0, 1.2`. The tier allowlist is at
`0xb54680`–`0xb54bdc`.
