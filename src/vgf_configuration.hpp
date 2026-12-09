/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "mlworkloadlib/workload_types.hpp"
#include "scenario_runner/command_types.hpp"

#include <optional>
#include <string_view>

namespace mlsdk::workloadlib {
class BindingSet;
class Session;
} // namespace mlsdk::workloadlib

namespace mlsdk::scenariorunner {

class DataManager;
class GroupManager;
class ResourceMemoryManager;
class VgfBindings;
class ResourceManager;
class WorkloadExecution;

// Shared with the direct executor retained for inferred and deferred-alias VGF dispatches.
void applyGraphResourceShaderMetadata(ShaderInfo &shader, const VgfInfo &vgf, std::string_view moduleName);

std::optional<RawDataId> getGraphPushData(const std::vector<ResolvedPushConstantMap> &pushConstants,
                                          std::string_view moduleName);

/// Resolve SR's compute settings from module metadata, without importing a
/// workload. The returned source is set only when a substitution was selected.
ShaderInfo resolveVgfShaderConfiguration(const VgfInfo &vgf, const DispatchVgfData &dispatch,
                                         const ResourceManager &resources, std::string_view moduleName,
                                         std::string_view entryPoint, bool hasEmbeddedCode);

/// Apply image-derived alias layouts before session configuration.
void configureVgfAliasLayouts(const VgfBindings &adapter, workloadlib::Session &session, const DataManager &resources,
                              GroupManager &groups);

/// Merge WL alias-peer requirements into SR backing before allocating resource memory.
void applyVgfAliasMemoryRequirements(const VgfBindings &adapter, const workloadlib::Session &session,
                                     GroupManager &groups);

/// Explicit placement for tensor peers; other peers use the default allocation-relative offset.
std::optional<vk::DeviceSize> vgfAliasPeerOffset(workloadlib::ResourceKind kind, const ResourceMemoryManager &backing);

/// Apply SR's compute-segment settings before configuring the session.
/// Graph executables retain their imported configuration. Replacements may select
/// their own entry point; all intermediate resources remain WL-owned.
void configureVgfExecutables(WorkloadExecution &execution, const VgfInfo &vgf, const DispatchVgfData &dispatch,
                             const ResourceManager &resources);

/// Bind selected graph binaries before configure(), disabling the application
/// pipeline cache only for those executables. Binary mappings are borrowed from
/// resources, which must outlive configuration and, for application storage, the
/// execution. The optional pipeline identifier is copied by workload-lib.
void bindVgfDataGraphBinaries(WorkloadExecution &execution, const DispatchVgfData &dispatch,
                              const DataManager &resources);

/// Bind per-compute-executable updates after configure(), including explicit
/// empty updates. A zero-sized effective layout ignores push data as in SR.
void bindVgfPushConstants(WorkloadExecution &execution, workloadlib::BindingSet &bindings,
                          const DispatchVgfData &dispatch, const DataManager &resources);

} // namespace mlsdk::scenariorunner
