/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "workload_data_graph.hpp"

#include "compute.hpp"
#include "data_manager.hpp"
#include "resource_manager.hpp"
#include "workload_bindings.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace mlsdk::scenariorunner {
namespace wl = workloadlib;
namespace {

wl::DataGraphResource describeTensorBinding(const TypedBinding &binding, const Tensor &tensor,
                                            vk::TensorUsageFlagsARM usage) {
    wl::DataGraphResource result;
    result.set = binding.set;
    result.binding = binding.id;
    result.name = tensor.debugName();
    result.resource.descriptorType = binding.vkDescriptorType;
    result.resource.kind = wl::ResourceKind::Tensor;
    result.resource.format = tensor.dataType();
    result.resource.tensor.usage = usage;
    result.resource.tensor.shape = tensor.shape();
    result.resource.tensor.stride = tensor.dimStrides();
    return result;
}

void prepareDataGraphExecution(WorkloadExecution &execution, const std::vector<TypedBinding> &scenarioBindings,
                               const DataManager &data) {
    const WorkloadBindings binder(data);
    auto &session = execution.session();
    const auto &workload = execution.workload();
    const auto executable = workload.executable(0);

    const auto descriptorCount = executable.interfaceDescriptorBindingCount();
    std::vector<std::pair<wl::ResourceView, const TypedBinding *>> mapping;
    mapping.reserve(descriptorCount);
    for (uint32_t i = 0; i < descriptorCount; ++i) {
        const auto descriptor = executable.interfaceDescriptorBinding(i);
        const auto binding = std::find_if(scenarioBindings.begin(), scenarioBindings.end(), [&](const auto &entry) {
            return entry.set == descriptor.set && entry.id == descriptor.binding;
        });
        if (binding == scenarioBindings.end()) {
            throw std::logic_error("Workload descriptor has no scenario binding");
        }
        mapping.emplace_back(workload.resource(descriptor.resourceIndex), &*binding);
    }

    for (const auto &[resource, binding] : mapping) {
        if (const auto *id = std::get_if<TensorId>(&binding->resource)) {
            session.setTensorTiling(resource, data.getTensor(*id).tiling());
        } else {
            session.setImageTiling(resource, data.getImage(std::get<ImageId>(binding->resource)).tiling());
        }
    }
    session.configure();
    auto bindings = session.createBindingSet();
    for (const auto &[resource, binding] : mapping) {
        binder.bind(bindings, resource, *binding);
    }
    execution.prepare(bindings);
}

} // namespace

wl::DataGraphDescription describeStandaloneDataGraph(const DispatchDataGraphData &dispatch,
                                                     const ResourceManager &resources, const DataManager &data) {
    const auto &shader = resources.get(dispatch.graphShader);
    if (shader.shaderType != ShaderType::SPIR_V) {
        throw std::runtime_error("Shader resource used to create Graph Pipeline must be of type SPIR-V");
    }
    if (!shader.src || shader.src->empty()) {
        throw std::runtime_error("Shader resource missing src: " + shader.debugName);
    }

    wl::DataGraphDescription description;
    description.module.codeKind = wl::ModuleCodeKind::Spirv;
    description.module.spirv = *shader.src;
    description.entryPoint = shader.entry;
    description.implicitBarrier = dispatch.implicitBarrier;
    for (const auto &binding : dispatch.bindings) {
        const auto *id = std::get_if<TensorId>(&binding.resource);
        if (!id || binding.vkDescriptorType != vk::DescriptorType::eTensorARM) {
            throw std::runtime_error("Standalone data graph shaders require tensor bindings");
        }
        description.resources.push_back(
            describeTensorBinding(binding, data.getTensor(*id), vk::TensorUsageFlagBitsARM::eDataGraph));
    }
    for (const auto id : dispatch.graphConstants) {
        // Borrow scenario-owned bytes, never a temporary GraphConstantInfo copy.
        const auto &constant = resources.get(id);
        wl::DataGraphConstant result;
        result.name = constant.debugName;
        result.resource.kind = wl::ResourceKind::Tensor;
        result.resource.format = constant.format;
        result.resource.tensor.usage = vk::TensorUsageFlagBitsARM::eDataGraph;
        result.resource.tensor.shape = constant.dims;
        result.data = constant.data.data();
        result.size = constant.data.size();
        description.constants.push_back(std::move(result));
    }

    return description;
}

wl::DataGraphDescription describeDataGraphBinary(const DispatchDataGraphBinaryData &dispatch, const DataManager &data,
                                                 const Compute &compute) {
    wl::DataGraphDescription description;
    description.module.codeKind = wl::ModuleCodeKind::ExternalDataGraphBinary;
    // SR registers the optional trailing dependency.
    description.implicitBarrier = false;
    description.resources.reserve(dispatch.bindings.size());
    for (const auto &binding : dispatch.bindings) {
        if (const auto *id = std::get_if<TensorId>(&binding.resource)) {
            const auto &tensor = data.getTensor(*id);
            auto resource = describeTensorBinding(binding, tensor, tensor.usage());
#ifdef VK_ARM_tensors2
            if (const auto &scaling = tensor.blockScaling()) {
                resource.resource.tensor.scaledTensorConfig = wl::ScaledTensorConfig{scaling->blockShape};
            }
#endif
            description.resources.push_back(std::move(resource));
        } else {
            const auto &image = data.getImage(std::get<ImageId>(binding.resource));
            wl::DataGraphResource resource;
            resource.name = image.debugName();
            resource.set = binding.set;
            resource.binding = binding.id;
            resource.resource = imageRequirements(image, binding, compute.descriptorImageLayout(image));
            description.resources.push_back(std::move(resource));
        }
    }
    return description;
}

void bindDataGraphBinary(wl::Session &session, wl::ExecutableView executable, const ExternalDataGraphBinary &selection,
                         const DataManager &data) {
    const auto &mapping = data.getRawData(selection.binary).mapping();
    wl::ArrayView<const uint8_t> identifier;
    if (selection.pipelineIdentifier) {
        const auto &bytes = *selection.pipelineIdentifier;
        if (bytes.empty()) {
            throw std::runtime_error("Data graph binary pipeline identifier size is invalid");
        }
        identifier = {bytes.data(), bytes.size()};
    }
    const auto storageMode = selection.useApplicationStorage ? wl::DataGraphBinaryStorageMode::ApplicationBacked
                                                             : wl::DataGraphBinaryStorageMode::ImplementationManaged;
    // Validate the view before using its index and disable the executable cache.
    session.setExecutableOptions(executable, {});
    session.bindDataGraphBinary({static_cast<const std::byte *>(mapping.data()), mapping.size()}, storageMode,
                                identifier, executable.index());
}

std::shared_ptr<WorkloadExecution> prepareStandaloneDataGraph(std::shared_ptr<WorkloadRuntime> runtime,
                                                              const DispatchDataGraphData &dispatch,
                                                              const ResourceManager &resources, const DataManager &data,
                                                              wl::SessionOptions options) {
    auto description = describeStandaloneDataGraph(dispatch, resources, data);
    auto execution = std::make_shared<WorkloadExecution>(
        std::move(runtime), [&] { return wl::Workload::fromDataGraph(std::move(description)); }, options);
    prepareDataGraphExecution(*execution, dispatch.bindings, data);
    return execution;
}

std::shared_ptr<WorkloadExecution> prepareDataGraphBinary(std::shared_ptr<WorkloadRuntime> runtime,
                                                          const DispatchDataGraphBinaryData &dispatch,
                                                          const DataManager &data, const Compute &compute,
                                                          wl::SessionOptions options) {
    auto description = describeDataGraphBinary(dispatch, data, compute);
    auto execution = std::make_shared<WorkloadExecution>(
        std::move(runtime), [&] { return wl::Workload::fromDataGraph(std::move(description)); }, options);
    bindDataGraphBinary(execution->session(), execution->workload().executable(0), dispatch.binaryData, data);
    prepareDataGraphExecution(*execution, dispatch.bindings, data);
    return execution;
}

} // namespace mlsdk::scenariorunner
