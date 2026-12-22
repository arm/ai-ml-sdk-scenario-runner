/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "workload_compute.hpp"

#include "data_manager.hpp"
#include "utils.hpp"
#include "workload_bindings.hpp"
#include "workload_configuration.hpp"

#include <stdexcept>
#include <utility>

namespace mlsdk::scenariorunner::workload {
namespace {

workloadlib::ResourceRequirements resourceRequirements(const DataManager &resources, const TypedBinding &binding) {
    workloadlib::ResourceRequirements requirements;
    requirements.descriptorType = binding.vkDescriptorType;
    switch (binding.vkDescriptorType) {
    case vk::DescriptorType::eStorageBuffer:
        requirements.buffer.usage = vk::BufferUsageFlagBits::eStorageBuffer;
        requirements.buffer.byteSize = resources.getBuffer(std::get<BufferId>(binding.resource)).size();
        break;
    case vk::DescriptorType::eTensorARM: {
        const auto &tensor = resources.getTensor(std::get<TensorId>(binding.resource));
        requirements.format = tensor.dataType();
        requirements.tensor.usage = vk::TensorUsageFlagBitsARM::eShader;
        requirements.tensor.shape = tensor.shape();
        requirements.tensor.stride = tensor.dimStrides();
        break;
    }
    case vk::DescriptorType::eStorageImage:
    case vk::DescriptorType::eCombinedImageSampler: {
        const auto &image = resources.getImage(std::get<ImageId>(binding.resource));
        const auto usage = binding.vkDescriptorType == vk::DescriptorType::eStorageImage
                               ? vk::ImageUsageFlagBits::eStorage
                               : vk::ImageUsageFlagBits::eSampled;
        return imageRequirements(image, binding, image.getDispatchLayout(), usage);
    }
    default:
        throw std::runtime_error("Unsupported standalone compute descriptor type");
    }
    return requirements;
}

workloadlib::ComputeShaderDescription computeDescription(const DataManager &resources, const ShaderInfo &shader,
                                                         const DispatchComputeData &dispatch) {
    if (shader.stage != ShaderStage::Compute && shader.stage != ShaderStage::Unknown) {
        throw std::runtime_error("DispatchCompute requires a compute shader stage, given: " +
                                 std::to_string(static_cast<int>(shader.stage)));
    }
    if (!shader.src || shader.src->empty()) {
        throw std::runtime_error("Shader resource missing src: " + shader.debugName);
    }
    // Keep SR validation and diagnostics before handing code to workload-lib.
    spvtools::SpirvTools tools(SPV_ENV_UNIVERSAL_1_6);
    tools.SetMessageConsumer(SPIRVMessageConsumer);
    if (!tools.Validate(shader.src->data(), shader.src->size())) {
        throw std::runtime_error("Failed to validate SPIR-V module");
    }

    workloadlib::ComputeShaderDescription description;
    description.module.codeKind = workloadlib::ModuleCodeKind::Spirv;
    description.module.spirv = *shader.src;
    description.entryPoint = shader.entry;
    description.dispatch = {dispatch.computeDispatch.gwcx, dispatch.computeDispatch.gwcy,
                            dispatch.computeDispatch.gwcz};
    description.pushConstantSize = shader.pushConstantsSize;
    // There is only one executable. SR supplies the optional trailing dependency.
    description.implicitBarrier = false;

    description.specializationInfo = specializationInfo(shader.specializationConstants);
    for (const auto &binding : dispatch.bindings) {
        description.resources.push_back({{},
                                         binding.set,
                                         binding.id,
                                         workloadlib::ResourceAccess::ReadWrite,
                                         resourceRequirements(resources, binding)});
    }
    return description;
}

} // namespace

std::shared_ptr<Execution> prepareComputeExecution(std::shared_ptr<Runtime> runtime, const DataManager &resources,
                                                   const ShaderInfo &shader, const DispatchComputeData &dispatch,
                                                   workloadlib::SessionOptions options) {
    auto description = computeDescription(resources, shader, dispatch);
    auto execution = std::make_shared<Execution>(
        std::move(runtime), [&] { return workloadlib::Workload::fromComputeShader(std::move(description)); }, options);
    auto &session = execution->session();
    const auto &workload = execution->workload();
    const Bindings adapter(resources);
    // Standalone descriptions expose one public resource per supplied binding,
    // in the same order, even when multiple bindings refer to the same SR object.
    for (uint32_t index = 0; index < workload.resourceCount(); ++index) {
        const auto &binding = dispatch.bindings.at(index);
        const auto resource = workload.resource(index);
        adapter.setResourceTiling(session, resource, binding.resource);
    }
    configureSession(session);

    auto bindings = session.createBindingSet();
    for (uint32_t index = 0; index < workload.resourceCount(); ++index) {
        adapter.bind(bindings, workload.resource(index), dispatch.bindings.at(index));
    }
    if (dispatch.pushData) {
        const auto payload = resources.getRawData(*dispatch.pushData).numpyData();
        if (shader.pushConstantsSize != 0) {
            const workloadlib::ArrayView data{reinterpret_cast<const std::byte *>(payload.ptr), payload.size()};
            checkBindingStatus(bindings.bindPushConstants(workload.executable(0), data), "bindPushConstants");
        }
    } else if (shader.pushConstantsSize != 0) {
        checkBindingStatus(bindings.bindPushConstants(workload.executable(0), {}), "bindPushConstants");
    }
    execution->prepare(bindings);
    return execution;
}

} // namespace mlsdk::scenariorunner::workload
