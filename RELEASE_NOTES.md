# Scenario Runner — Release Notes

---

## Unreleased

### API Changes

- `TensorInfo::tiling` now defaults to `Tiling::Unknown` for automatic tiling
  selection. In Python, `TensorInfo.tiling` and the `ScenarioBuilder.add_tensor`
  tiling argument now default to `None`. Set `Tiling::Linear` in C++,
  `Tiling.Linear` in Python, or `"tiling": "LINEAR"` in scenario JSON to
  retain the previous linear tensor behavior.

### Features

- Extended `--repeat` to accept `loop` or a duration such as `1m10s` for
  continuous and timed execution, retaining the latest run's outputs and profiling data.
- Support optimal tiling for image and tensor resources. Tiling is optimal by
  default unless a buffer alias is present or the tensor is block-scaled.
- Added experimental block-scaled tensor creation and paired transfers for FP8,
  FP6, FP4, and MXINT8 values with E8M0 scales through C++, Python, and
  scenario JSON, including unaliased VGF intermediates.
  Requires Vulkan® tensors2 and `[32]` blocks.
- Adapted file loading to the checked VGF `MemoryMap` API, preserving existing
  scenario errors, pipeline-cache policy, and borrowed-data lifetimes.
- Added experimental submission of VGF MXFP/E8M0 graph constants through
  `VK_ARM_tensors2`, with values and scales retained in one constant payload.
- Added schema validation for block-scaled tensor resources with separate value
  and scale NumPy files.
- Added `VK_KHR_portability_enumeration` to the extensions accepted by
  `--disable-extension`.
- Added experimental standalone data-graph-binary dispatch from a file-backed
  binary resource with an optional pipeline selector.
- Added experimental per-segment raw-data binary references for VGF graph
  segments, retaining shader-backed graph and compute segments in the same
  dispatch.
- Added experimental scenario JSON parsing for FP4, FP6, and MXINT8 tensor format names.
- Added experimental paired NumPy file I/O for MXFP value and E8M0 scale planes.
- Added experimental Python `TensorData` with separate host value and scale payloads, and
  block-scale metadata through `TensorData.block_scaling` and `BlockScalingInfo`.

### Bug Fixes

- Preserve existing profiling and performance-counter reports when the CLI
  checks their paths before loading the scenario.
- Accept an optical-flow `mean_flow_l1_norm_hint` equal to the larger input
  image dimension in scenario JSON.
- Prefer the dependency checkout's Vulkan® headers on Darwin, including when
  workload-lib creates the header target, to avoid compiling out block-scaled
  tensor support when older installed headers take precedence.
- Fixed mip generation from a base image when the width or height reaches one
  texel before the final mip level.
- Set the optical flow hint grid size only when a motion-vector hint is supplied.
- Report the group ID, resource names and conflicting tilings when runtime alias
  tiling validation fails during setup.
- Track explicit image layout transitions for optimal aliases so automatic
  transitions on the same run or a later run use the current layout.
- Reject non-integer tensor dimensions and invalid descriptor or mip-level indices
  during scenario JSON loading.
- Reject empty binding resource references during schema validation.
- Allow optical-flow image bindings to specify mip levels in schema validation.
- Fixed some VGF intermediate images not being intialised correctly, resulting
  in UNDEFINED layout when used.
- Fixed VGF shader substitutions to match individual modules, allowing
  embedded shaders and substituted shaders in the same dispatch.
- Fixed loading of zero-byte pipeline cache files to warn and create a fresh
  cache instead of failing to memory map the empty file.
- Fixed initialization of empty mipmapped images on devices without image-blit
  support for their format, and added capability checks when generating missing
  mip levels. Automatic tiling selection preserves support for later partial
  mip uploads whenever a compatible tiling is available.
- Added a clear error when no Vulkan® physical devices are available.
- Fixed DGB scenario device selection to reject devices without the required
  data graph capabilities or a nonempty compatible queue, and to avoid
  shader-module support and tensor capabilities when bindings do not require
  them.
- Fixed VGF device requirements to account for each segment's module type and
  tensor intermediate resources.
- Fixed buffer, tensor, and image readback synchronization so staging-buffer
  writes are made visible to host reads before returning downloaded data.
- Added support for transfer-only queues and removed the compute-only fallback.
- Fixed HLSL-enabled wheel builds with read-only DXC dependency sources while
  preserving embedded compiler revision information.
- Corrected `dispatch_optical_flow` image connections: `template_image` is now
  Vulkan® INPUT and `search_image` is REFERENCE. Output and hint vectors use
  template-to-search displacement in input-image pixels.
- Fixed graph session memory profiling to report the total size of all session
  allocations.
- Fixed CPU performance reports for reused scenarios to include setup counters
  and only the iterations and result-saving work from the current run.

### Build, Packaging & Dependencies

- **Breaking build change.** Source builds now require CMake 3.31 or later
  and Ninja 1.11 or later. Standalone documentation builds also require
  CMake 3.31 or later.
- Aligned CMake Python discovery with the interpreter running `scripts/build.py`
  to prevent build and test Python version mismatches.
- Windows® wheels no longer bundle `MSVCP140.dll`; they use the C++ runtime
  installed on the target system.
- Locked Python runtime, development, and test dependencies with `uv.lock` in
  place of the requirements files.
- Added GCC code coverage reporting for native Linux C++ and Python unit-test
  builds.
- Added `scripts/build.py --pip-package-dir` to select where generated wheels
  are written.
- Limited wheel-native builds to the Python extension and packaged CLI payload
  instead of building every default CMake target.
- Reused native libraries and tools across Python wheel builds in the same
  platform and build configuration, keeping binding objects separate per ABI.
  Preserved the object paths used by ordinary source and coverage builds.
- Fixed HLSL backend linking on Darwin and enabled the HLSL option for native
  and wheel builds on Darwin.
- Raised the minimum supported Python version from 3.10 to 3.11.
- Added CPython 3.15 to the wheel build targets and removed the package
  Python version upper bound.

## Version 0.11.0 – *Public APIs, Python Bindings & Profiling*

### API Changes

- Added `Scenario` as the public interface for running scenarios and
  transferring buffer, image, and tensor data in memory using typed resource
  IDs.
- Added `ScenarioBuilder` for registering typed resources and commands and
  constructing a `Scenario`.
- Added `ScenarioJsonFactory` for constructing scenarios from JSON files
  through the public API.
- Added experimental graph shape inference.
- Added canonical JSON command keywords aligned with Vulkan® terminology:
  `dispatch_vgf`, `dispatch_data_graph`, `pipeline_barrier`, and
  `frame_boundary`. Their previous names remain supported but deprecated.
- Renamed C++ and Python command data types, VGF resource types, and builder
  methods to match canonical JSON and Vulkan® terminology.

### Build, Packaging & Developer Experience

- Raised the minimum supported Python version for the pip package from 3.8 to
  3.10.
- Added the optional pybind11-based `scenario_runner_py` module for Python
  clients.
- Updated Scenario Runner to consume explicit VGF graph constant bindings.
- Updated Scenario Runner `--version` output to report the package version and
  include git revision and dependency revision information.
- Added KosmicKrisp support on Darwin.
- Added startup logging for Vulkan® API and driver versions and common device
  shader capabilities.
- Enabled building and installing Scenario Runner, including its native
  binaries, with `pip install .` from the repository root.
- Improved shader compilation errors with the shader name and compiler
  diagnostics.
- Added opt-in Vulkan® robustness debugging through
  `--enable-robustness-features`.
- Removed VGF Runtime component. Replaced by ML Workload Library for Vulkan®
- Added support for Android™ devices using 16KiB pages.
- Breaking: The scenario-runner CLI alias has been removed; use scenario_runner
  instead.

### Profiling

- Using --dry-run with --profiling-dump-path now outputs information about
  pipeline compilation
- Add new entry "Total execution time [ms]" in json profiling.

### Bug Fixes

- Fixed queue-family selection to account for every workload in a scenario and
  avoid requiring a data graph queue when there are no workload dispatches.
- Fixed relative shader include directories being resolved from the process
  working directory instead of the scenario file's directory.
- Fixed pipeline-cache miss handling for all pipeline types by checking pipeline
  creation feedback as well as compile-required results. Data graph pipelines
  now use the required zero per-stage feedback entries.
- Fixed tensor staging transfers to respect tensor memory-group and image
  subresource offsets.
- Fixed VGF image shape handling for custom shaders, preventing swapped image
  extents and invalid depth values.

## Version 0.10.0 – *Optical Flow, VGF Runtime & APK Packaging*

### Optical Flow Task API

- Added Scenario JSON schema and runtime support for `dispatch_optical_flow`.
- Added data graph image resource support for optical-flow image inputs and
  outputs.
- Added optical-flow image binding validation, including LOD-aware extent checks.

### Highlights

- Added APK packaging support.
- Added support for running GLSL/HLSL embedded shaders from VGF files.
- Added support for Neural Accelerator Statistics.
- Added experimental VGF runtime support for session handling, multi-segment
  dispatch, storage-buffer resources, alias groups, and embedded shaders.

### Image, Format & Resource Handling

- Added DDS mipmap support and broader image tooling improvements.
- Added additional Vulkan® image format support and updated the image/tensor
  format support documentation.
- Added VGF descriptor-set index handling and fixed VGF binding GUID generation
  to use MRT resource indices.

### Build, Packaging & Developer Experience

- Split binary and documentation build flows.
- Improved Android™ build support.
- Updated dependencies and DXC integration.
- Added VGF runtime build controls and design documentation.
- Added an Emulation Layer profiling dump option for serialized per-layer timing
  reports.

## Version 0.9.0 – *Datatype, Dispatch & DXC Support*

### Highlights

- Added BF16 and FP8 (`fp8e4m3`, `fp8e5m2`) datatype support.
- Added SPIR-V™ only data graph dispatch support for shader-only workloads.
- Added DXC API integration and HLSL shader support. Note: This feature is
  experimental there is no tensorARM support in HLSL shaders and
  DirectXShaderCompiler is linked dynamically as it does not support static
  linking.
- Updated profiling/runtime behavior with data graph memory tracking,
  pipeline-cache miss enforcement, and fixes for `--repeat` memory leaks.
- Added `implicit_barrier` control for data graph dispatch and updated default
  log-level behavior.

### Platform & Compliance

- Expanded DXGI coverage, including core format placement and additional format
  support for Windows® parity.
- Added PNG load/save support and broader image/texture format coverage.

### Bug Fixes

- Fixed memory leaks in the `--repeat` option.
- Fixed frame-boundary extension detection and default log-level behavior.
- Fixed Linux out-of-bounds failures.

## Version 0.8.0 – *Format Coverage & Tooling Upgrades*

### Execution & Scenario Control

- Enabled `storagePushConstant16` when the device advertises it so shader
  workloads can consume 16-bit push constants without custom tweaks.
- Added `--pause-on-exit` to the runner CLI for easier debugging on interactive
  sessions.
- Experimental:
  - Expanded Windows® parity by supporting nearly the entire DXGI format catalog,
    ensuring shaders and tensor IO behave consistently across platforms.

### Build, Packaging & Developer Experience

- Modernized the pip package: switched to `pyproject.toml`, added the missing
  metadata, and fixed package naming/installation ordering issues that affected
  `--install`.
- Defaulted the build system to Ninja, refined the CMake packaging flow.
- Introduced `clang-tidy` configuration and streamlined cppcheck
  invocation/CLI integration (including build-script driven execution).

### Platform & Compliance

- Added Darwin targets for AArch64 to the pip packaging matrix.
- Refreshed SBOM data and adopted usage of `REUSE.toml`.

### Bug Fixes

- Fixed missing package version initialization, bad package names, and
  SDK-root `--install` failures in packaging flows.
- Fixed MSVC AddressSanitizer support in the build and test flow.

### Supported Platforms

The following platform combinations are supported:

- Linux - AArch64 and x86-64
- Windows® - x86-64
- Darwin - AArch64 via MoltenVK (experimental)
- Android™ - AArch64 (experimental)

---

## Version 0.7.0 – *Initial Public Release*

## Purpose

Executes ML workloads for **functional validation** and **performance
exploration**.

## Features

### Execution

- **Workload Execution**: Runs shader and neural network graph workloads through
  both Vulkan® core compute and Vulkan® ML extensions for comprehensive ML
  workload testing
- **Complete Workflow**: Loads input stimuli, executes computational graphs, and
  writes output artifacts - providing end-to-end scenario execution
- **Validation & Benchmarking**: Serves as a validation vehicle for drivers and
  devices, plus performance exploration and benchmarking capabilities

### Test description

- **Declarative Scenarios**: Test cases and scenarios defined in JSON format for
  easy configuration, repeatability, and programmatic test generation
- **Several types of resources**: Supports tensors, images, buffers, etc. so
  scenarios can exercise varied input/output.

## Platform Support

The following platform combinations are supported:

- Linux - X86-64
- Windows® - X86-64

---
