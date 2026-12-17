/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "scenario_runner/types.hpp"

#include "data_manager.hpp"

#include "mlworkloadlib/binding_set.hpp"

#include <optional>
#include <string_view>

namespace mlsdk::scenariorunner::workload {

void checkBindingStatus(workloadlib::Status status, std::string_view operation);

workloadlib::ResourceRequirements imageRequirements(const Image &image, const TypedBinding &binding,
                                                    vk::ImageLayout layout, vk::ImageUsageFlags usage = {});

/// Binds existing SR objects without allocating or transferring ownership.
/// Each feature adapter resolves its own ResourceView explicitly: VGF public
/// indices and standalone descriptor locations are different namespaces.
class Bindings {
  public:
    explicit Bindings(const DataManager &resources) : _resources(resources) {}
    ~Bindings() = default;

    /// Apply runtime tensor/image tiling before configuring the session; buffers need no selection.
    void setResourceTiling(workloadlib::Session &session, workloadlib::ResourceView resource,
                           MemoryResourceId scenarioResource) const;

    /// SR owns boundary transitions and layout tracking. An image entry layout
    /// asks WL to transition for its accesses and restore that layout afterward.
    /// When omitted, SR establishes the workload's required layout before use.
    /// Standalone descriptions can explicitly require SR's General layout,
    /// including for sampled images. Supply memory information when required.
    void bind(workloadlib::BindingSet &bindings, workloadlib::ResourceView resource, const TypedBinding &binding,
              workloadlib::BoundMemoryInfo memory = {},
              std::optional<vk::ImageLayout> imageEntryLayout = std::nullopt) const;

    /// Bind an existing view using the workload's image and sampler requirements.
    static void bindImage(workloadlib::BindingSet &bindings, workloadlib::ResourceView resource, const Image &image,
                          std::optional<uint32_t> lod, workloadlib::BoundMemoryInfo memory = {},
                          std::optional<vk::ImageLayout> imageEntryLayout = std::nullopt);

  private:
    const DataManager &_resources;
};

} // namespace mlsdk::scenariorunner::workload
