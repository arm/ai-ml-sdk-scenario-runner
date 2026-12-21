/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "workload_bindings.hpp"

#include "mlworkloadlib/session.hpp"

#include <stdexcept>
#include <string>
#include <variant>

namespace mlsdk::scenariorunner::workload {

void checkBindingStatus(workloadlib::Status status, std::string_view operation) {
    if (status != workloadlib::Status::Success) {
        throw std::runtime_error(std::string(operation) + ": " + std::string(workloadlib::statusMessage(status)));
    }
}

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

void Bindings::setResourceTiling(workloadlib::Session &session, workloadlib::ResourceView resource,
                                 MemoryResourceId scenarioResource) const {
    if (const auto *tensor = std::get_if<TensorId>(&scenarioResource)) {
        session.setTensorTiling(resource, _resources.getTensor(*tensor).tiling());
    } else if (const auto *image = std::get_if<ImageId>(&scenarioResource)) {
        session.setImageTiling(resource, _resources.getImage(*image).tiling());
    }
}

void Bindings::bind(workloadlib::BindingSet &bindings, workloadlib::ResourceView resource, const TypedBinding &binding,
                    workloadlib::BoundMemoryInfo memory, std::optional<vk::ImageLayout> imageEntryLayout) const {
    if (resource.requirements().descriptorType() != binding.vkDescriptorType) {
        throw std::runtime_error("Scenario descriptor type does not match workload resource");
    }
    switch (binding.vkDescriptorType) {
    case vk::DescriptorType::eStorageBuffer: {
        const auto bufferId = std::get<BufferId>(binding.resource);
        const workloadlib::BufferBindingInfo info{_resources.getBuffer(bufferId).buffer(), memory};
        checkBindingStatus(bindings.bindBuffer(resource, info), "bindBuffer");
        return;
    }
    case vk::DescriptorType::eTensorARM: {
        const auto tensorId = std::get<TensorId>(binding.resource);
        const workloadlib::TensorBindingInfo info{_resources.getTensor(tensorId).tensor(), memory};
        checkBindingStatus(bindings.bindTensor(resource, info), "bindTensor");
        return;
    }
    case vk::DescriptorType::eStorageImage:
    case vk::DescriptorType::eCombinedImageSampler:
        bindImage(bindings, resource, _resources.getImage(std::get<ImageId>(binding.resource)), binding.lod, memory,
                  imageEntryLayout);
        return;
    default:
        throw std::runtime_error("Unsupported scenario workload descriptor type");
    }
}

void Bindings::bindImage(workloadlib::BindingSet &bindings, workloadlib::ResourceView resource, const Image &image,
                         std::optional<uint32_t> lod, workloadlib::BoundMemoryInfo memory,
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
    checkBindingStatus(bindings.bindImage(resource, info), "bindImage");
}

} // namespace mlsdk::scenariorunner::workload
