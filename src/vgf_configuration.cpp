/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vgf_configuration.hpp"

#include "data_manager.hpp"
#include "group_manager.hpp"
#include "vgf_bindings.hpp"
#include "vgf_memory_plan.hpp"
#include "workload_bindings.hpp"
#include "workload_configuration.hpp"
#include "workload_data_graph.hpp"
#include "workload_execution.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace mlsdk::scenariorunner {

std::optional<RawDataId> getGraphPushData(const std::vector<ResolvedPushConstantMap> &pushConstants,
                                          std::string_view moduleName) {
    const auto data = std::find_if(pushConstants.begin(), pushConstants.end(),
                                   [&](const auto &candidate) { return candidate.shaderTarget == moduleName; });
    if (data != pushConstants.end()) {
        return data->pushData;
    }
    return std::nullopt;
}

namespace {
bool hasGraphBinding(const workloadlib::Workload &workload, uint32_t resourceIndex) {
    for (const auto executable : workload.executables()) {
        if (executable.type() != workloadlib::ExecutableKind::Graph) {
            continue;
        }
        for (uint32_t i = 0; i < executable.interfaceDescriptorBindingCount(); ++i) {
            if (executable.interfaceDescriptorBinding(i).resourceIndex == resourceIndex) {
                return true;
            }
        }
    }
    return false;
}
} // namespace

namespace workload {

std::optional<vk::DeviceSize> vgfAliasPeerOffset(workloadlib::ResourceKind kind, const ResourceMemoryManager &backing) {
    if (kind == workloadlib::ResourceKind::Tensor) {
        return backing.getSubresourceOffset();
    }
    return std::nullopt;
}

void configureVgfAliasLayouts(const VgfBindings &adapter, workloadlib::Session &session, const DataManager &resources,
                              GroupManager &groups) {
    for (const auto &entry : adapter.resources()) {
        if (!entry.aliasGroup && !groups.isAliased(entry.binding.resource)) {
            continue;
        }

        const auto memory = groups.getMemoryManager(entry.binding.resource);
        bool linear = true;
        if (const auto *image = std::get_if<ImageId>(&entry.binding.resource)) {
            linear = resources.getImage(*image).tiling() == vk::ImageTiling::eLinear;
        } else if (const auto *tensor = std::get_if<TensorId>(&entry.binding.resource)) {
            linear = resources.getTensor(*tensor).tiling() == vk::TensorTilingARM::eLinear;
        }
        if (linear && memory->isImageAliased() && !memory->hasImageMetadata() &&
            std::holds_alternative<TensorId>(entry.binding.resource)) {
            throw std::runtime_error(
                "TODO(VGF_ALIAS_STRIDES): linear tensor backing needs the workload-owned image layout");
        }
        if (!linear || !memory->hasImageMetadata()) {
            continue;
        }

        if (const auto *id = std::get_if<TensorId>(&entry.binding.resource)) {
            const auto declared = entry.resource.requirements().asTensor().stride();
            const auto &actual = resources.getTensor(*id).dimStrides();
            if (!std::equal(declared.begin(), declared.end(), actual.begin(), actual.end()) &&
                hasGraphBinding(session.workload(), entry.resource.index())) {
                throw std::runtime_error("TODO(VGF_ALIAS_STRIDES): graph tensor binding needs public "
                                         "resource stride overrides");
            }
        }
        for (uint32_t i = 0; i < entry.resource.aliasPeerCount(); ++i) {
            const auto peer = entry.resource.aliasPeer(i);
            const auto requirements = peer.requirements();
            if (requirements.kind() == workloadlib::ResourceKind::Tensor) {
                const auto shape = requirements.asTensor().shape();
                session.setTensorStrides(
                    peer, tensorStridesForImage({shape.begin(), shape.end()}, requirements.format(), *memory));
            }
        }
    }
}

void applyVgfAliasMemoryRequirements(const VgfBindings &adapter, const workloadlib::Session &session,
                                     GroupManager &groups) {
    std::unordered_map<ResourceMemoryManager *, VgfMemoryPlan> plans;
    for (const auto &peer : adapter.aliasMemoryRequirements(session)) {
        const auto backing = groups.getMemoryManager(peer.resource);
        // Image-backed tensors start at the image's subresource offset;
        // other peers retain the legacy allocation-relative zero placement.
        const auto offset = vgfAliasPeerOffset(peer.peer.requirements().kind(), *backing).value_or(0);
        plans[backing.get()].addAliasPeer(peer.requirements, 0, offset);
    }
    // Each plan updates independent backing; iteration order is irrelevant.
    // NOLINTNEXTLINE(bugprone-nondeterministic-pointer-iteration-order)
    for (const auto &[backing, plan] : plans) {
        plan.apply(*backing);
    }
}

void configureVgfExecutables(Execution &execution, const PreparedVgfShaders &shaders) {
    auto &session = execution.session();
    for (const auto executable : execution.workload().executables()) {
        if (executable.type() != workloadlib::ExecutableKind::Compute) {
            continue;
        }
        const auto &shader = shaders.at(executable.index()).shader;
        if (shader.src) {
            workloadlib::ModuleImplementation implementation;
            implementation.codeKind = workloadlib::ModuleCodeKind::Spirv;
            implementation.spirv = *shader.src;
            implementation.entryPoint = shader.entry;
            checkBindingStatus(session.bindModule(executable, std::move(implementation)), "bindModule");
        }
        // The direct compute-segment path uses SR settings, including shader
        // defaults and a zero push range, rather than the imported VGF values.
        session.setSpecializationInfo(executable, specializationInfo(shader.specializationConstants));
        session.setPushConstantSize(executable, shader.pushConstantsSize);
    }
}

void bindVgfDataGraphBinaries(Execution &execution, const DispatchVgfData &dispatch, const DataManager &resources) {
    for (const auto &[index, selection] : dispatch.dataGraphBinaries) {
        bindDataGraphBinary(execution.session(), execution.workload().executable(index), selection, resources);
    }
}

void bindVgfPushConstants(Execution &execution, workloadlib::BindingSet &bindings, const DispatchVgfData &dispatch,
                          const DataManager &resources) {
    if (&bindings.workload() != &execution.workload()) {
        throw std::invalid_argument("VGF push bindings belong to a different workload");
    }
    for (const auto executable : execution.workload().executables()) {
        if (executable.type() != workloadlib::ExecutableKind::Compute) {
            continue;
        }
        workloadlib::ArrayView<const std::byte> bytes;
        if (const auto data = getGraphPushData(dispatch.pushConstants, executable.module().name())) {
            const auto payload = resources.getRawData(*data).numpyData();
            if (execution.session().pushConstantSize(executable) != 0) {
                bytes = {reinterpret_cast<const std::byte *>(payload.ptr), payload.size()};
            }
        }
        checkBindingStatus(bindings.bindPushConstants(executable, bytes), "bindPushConstants");
    }
}

} // namespace workload

} // namespace mlsdk::scenariorunner
