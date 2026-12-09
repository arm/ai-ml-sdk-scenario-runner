/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "workload_bindings.hpp"

#include "mlworkloadlib/session.hpp"

#include <stdexcept>
#include <variant>

namespace mlsdk::scenariorunner {

workloadlib::ResourceRequirements imageRequirements(const Image &image, const TypedBinding &binding,
                                                    vk::ImageLayout layout, vk::ImageUsageFlags usage) {
    workloadlib::ResourceRequirements requirements;
    requirements.kind = workloadlib::ResourceKind::Image;
    requirements.descriptorType = binding.vkDescriptorType;
    requirements.format = image.dataType();
    requirements.image.usage = usage;
    requirements.image.extent = image.mipExtent(0);
    requirements.image.imageType = vk::ImageType::e2D;
    requirements.image.requiredLayout = layout;
    requirements.image.range = image.viewRange(binding.lod);
    return requirements;
}

void WorkloadBindings::setResourceTiling(workloadlib::Session &session, workloadlib::ResourceView resource,
                                         MemoryResourceId scenarioResource) const {
    if (const auto *tensor = std::get_if<TensorId>(&scenarioResource)) {
        session.setTensorTiling(resource, _resources.getTensor(*tensor).tiling());
    } else if (const auto *image = std::get_if<ImageId>(&scenarioResource)) {
        session.setImageTiling(resource, _resources.getImage(*image).tiling());
    }
}

void WorkloadBindings::bind(workloadlib::BindingSet &bindings, workloadlib::ResourceView resource,
                            const TypedBinding &binding, workloadlib::BoundMemoryInfo memory,
                            std::optional<vk::ImageLayout> imageEntryLayout) const {
    if (resource.requirements().descriptorType() != binding.vkDescriptorType) {
        throw std::runtime_error("Scenario descriptor type does not match workload resource");
    }
    switch (binding.vkDescriptorType) {
    case vk::DescriptorType::eStorageBuffer:
        bindings.bindBuffer(resource, {_resources.getBuffer(std::get<BufferId>(binding.resource)).buffer(), memory});
        return;
    case vk::DescriptorType::eTensorARM:
        bindings.bindTensor(resource, {_resources.getTensor(std::get<TensorId>(binding.resource)).tensor(), memory});
        return;
    case vk::DescriptorType::eStorageImage:
    case vk::DescriptorType::eCombinedImageSampler:
        bindImage(bindings, resource, _resources.getImage(std::get<ImageId>(binding.resource)), binding.lod, memory,
                  imageEntryLayout);
        return;
    default:
        throw std::runtime_error("Unsupported scenario workload descriptor type");
    }
}

void WorkloadBindings::bindImage(workloadlib::BindingSet &bindings, workloadlib::ResourceView resource,
                                 const Image &image, std::optional<uint32_t> lod, workloadlib::BoundMemoryInfo memory,
                                 std::optional<vk::ImageLayout> imageEntryLayout) {
    workloadlib::ImageBindingInfo info;
    info.image = image.image();
    info.memory = memory;
    info.layout = imageEntryLayout;
    info.subresourceRange = image.viewRange(lod);
    info.imageView = image.imageView(lod);
    if (resource.requirements().asImage().requiresSamplerBinding()) {
        info.sampler = image.sampler();
    }
    bindings.bindImage(resource, info);
}

} // namespace mlsdk::scenariorunner
