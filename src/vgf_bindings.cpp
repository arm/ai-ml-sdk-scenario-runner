/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vgf_bindings.hpp"
#include "vgf_binding_map.hpp"
#include "vgf_view.hpp"
#include "workload_bindings.hpp"

#include <stdexcept>

namespace mlsdk::scenariorunner::workload {

VgfBindings::VgfBindings(const VgfView &source, const workloadlib::Workload &workload, const DataManager &resources,
                         const std::vector<TypedBinding> &externalBindings)
    : _workload(workload), _resources(resources) {
    if (source.getNumSegments() != workload.executableCount()) {
        throw std::invalid_argument("VGF source and workload executable counts differ");
    }
    VgfBindingMap externalResources(source.getModelInterface());
    for (const auto &binding : externalBindings) {
        if (!externalResources.hasInterfaceBinding(binding.id)) {
            continue;
        }
        // Retain SR's contextual validation; VGF-utils supplies binding identity.
        if (!source.resolveExternalBinding(resources, binding)) {
            throw std::invalid_argument("VGF source and model interface differ");
        }
        externalResources.add(binding);
    }

    for (const auto resource : workload.resources()) {
        // Bind supplied resources; workload-lib rejects missing resources used by segments.
        if (!externalResources.hasResourceBinding(resource.index())) {
            continue;
        }
        auto binding = externalResources.at(resource.index());
        // The original VGF resolver uses whole-image views for external resources.
        binding.lod = std::nullopt;
        binding.vkDescriptorType = resource.requirements().descriptorType();
        _bindings.push_back({resource, binding, source.getModelResourceAliasGroup(binding.id)});
    }
}

void VgfBindings::setResourceTilings(workloadlib::Session &session) const {
    if (&session.workload() != &_workload) {
        throw std::invalid_argument("VgfBindings::setResourceTilings: session belongs to a different workload");
    }
    const Bindings adapter(_resources);
    for (const auto &entry : _bindings) {
        adapter.setResourceTiling(session, entry.resource, entry.binding.resource);
    }
}

std::vector<VgfBindings::AliasMemoryRequirement>
VgfBindings::aliasMemoryRequirements(const workloadlib::Session &session) const {
    if (&session.workload() != &_workload) {
        throw std::invalid_argument("VgfBindings::aliasMemoryRequirements: session belongs to a different workload");
    }
    std::vector<AliasMemoryRequirement> requirements;
    for (const auto &entry : _bindings) {
        for (uint32_t i = 0; i < entry.resource.aliasPeerCount(); ++i) {
            const auto peer = entry.resource.aliasPeer(i);
            requirements.push_back({entry.binding.resource, peer, session.aliasPeerMemoryRequirements(peer)});
        }
    }
    return requirements;
}

void VgfBindings::bind(workloadlib::BindingSet &bindings, const MemoryResolver &memory,
                       const std::vector<AliasPeerPlacement> &placements) const {
    if (&bindings.workload() != &_workload) {
        throw std::invalid_argument("VgfBindings::bind: binding set belongs to a different workload");
    }
    const Bindings adapter(_resources);
    for (const auto &entry : _bindings) {
        workloadlib::BoundMemoryInfo info;
        if (entry.resource.requirements().requiresBoundMemoryInfo()) {
            if (!memory) {
                throw std::invalid_argument("VGF alias binding requires allocation metadata");
            }
            info = memory(entry.binding.resource);
        }
        // SR establishes General in command order. WL owns internal transitions
        // and restores this reusable boundary layout after the whole workload.
        adapter.bind(bindings, entry.resource, entry.binding, info, vk::ImageLayout::eGeneral);
    }
    for (const auto &[peer, byteOffset] : placements) {
        checkBindingStatus(bindings.setAliasPeerOffset(peer, byteOffset), "setAliasPeerOffset");
    }
}

} // namespace mlsdk::scenariorunner::workload
