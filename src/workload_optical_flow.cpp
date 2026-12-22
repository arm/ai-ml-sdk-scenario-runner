/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "workload_optical_flow.hpp"

#include "data_manager.hpp"
#include "workload_bindings.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace mlsdk::scenariorunner::workload {
namespace wl = workloadlib;
namespace {

ImageId imageId(const TypedBinding &binding) {
    if (const auto *id = std::get_if<ImageId>(&binding.resource)) {
        return *id;
    }
    throw std::runtime_error("Optical flow bindings must reference images");
}

vk::DataGraphOpticalFlowPerformanceLevelARM convertPerformanceLevel(OpticalFlowPerformanceLevel performanceLevel) {
    switch (performanceLevel) {
    case OpticalFlowPerformanceLevel::Unknown:
        return vk::DataGraphOpticalFlowPerformanceLevelARM::eUnknown;
    case OpticalFlowPerformanceLevel::Slow:
        return vk::DataGraphOpticalFlowPerformanceLevelARM::eSlow;
    case OpticalFlowPerformanceLevel::Medium:
        return vk::DataGraphOpticalFlowPerformanceLevelARM::eMedium;
    case OpticalFlowPerformanceLevel::Fast:
        return vk::DataGraphOpticalFlowPerformanceLevelARM::eFast;
    default:
        throw std::runtime_error(
            "Invalid optical flow performance_level value. Expected one of: unknown, slow, medium, fast.");
    }
}

vk::DataGraphOpticalFlowGridSizeFlagBitsARM convertGridSize(OpticalFlowGridSize gridSize) {
    switch (gridSize) {
    case OpticalFlowGridSize::e1x1:
        return vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e1X1;
    case OpticalFlowGridSize::e2x2:
        return vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e2X2;
    case OpticalFlowGridSize::e4x4:
        return vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e4X4;
    case OpticalFlowGridSize::e8x8:
        return vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e8X8;
    default:
        throw std::runtime_error("Invalid optical flow grid_size value. Expected one of: 1x1, 2x2, 4x4, 8x8.");
    }
}

void validateImage(const Image &image, const OpticalFlowImageBinding &binding, wl::ResourceView resource) {
    const auto requirements = resource.requirements();
    const auto imageRequirementsView = requirements.asImage();
    const auto bindingName = [&] {
        return "Optical flow " + std::string(resource.name()) + " image '" + image.debugName() + "'";
    };
    if (image.mipExtent(binding.mip) != imageRequirementsView.extent()) {
        throw std::runtime_error(bindingName() + " dimensions do not match at mip level " +
                                 std::to_string(binding.mip));
    }
    if (image.dataType() != requirements.format()) {
        throw std::runtime_error(bindingName() + " has format " + vk::to_string(image.dataType()) + ", expected " +
                                 vk::to_string(requirements.format()));
    }
    const auto usage = imageRequirementsView.usage(image.tiling());
    if (const auto missing = usage & ~image.usage()) {
        throw std::runtime_error(bindingName() + " lacks image usage " + vk::to_string(missing));
    }
    if (!(image.opticalFlowUsage() & binding.usage)) {
        throw std::runtime_error(bindingName() + " lacks optical flow usage " + vk::to_string(binding.usage));
    }
}

} // namespace

std::vector<OpticalFlowImageBinding> opticalFlowImageBindings(const DispatchOpticalFlowData &dispatch) {
    using Role = wl::OpticalFlowRole;
    using Usage = vk::DataGraphOpticalFlowImageUsageFlagBitsARM;
    std::vector<OpticalFlowImageBinding> images;
    images.reserve(5);
    const auto add = [&](Role role, Usage usage, const TypedBinding &binding) {
        images.push_back({role, usage, imageId(binding), binding.lod.value_or(0)});
    };
    add(Role::TemplateImage, Usage::eInput, dispatch.templateImage);
    add(Role::SearchImage, Usage::eInput, dispatch.searchImage);
    add(Role::OutputFlow, Usage::eOutput, dispatch.outputImage);
    if (dispatch.hintMotionVectors) {
        add(Role::HintMotionVectors, Usage::eHint, *dispatch.hintMotionVectors);
    }
    if (dispatch.outputCost) {
        add(Role::OutputCost, Usage::eCost, *dispatch.outputCost);
    }
    return images;
}

std::shared_ptr<Execution> prepareStandaloneOpticalFlow(std::shared_ptr<Runtime> runtime,
                                                        const DispatchOpticalFlowData &dispatch,
                                                        const DataManager &data, wl::SessionOptions options) {
    wl::OpticalFlowDescription description;
    description.inputExtent = vk::Extent2D(dispatch.width, dispatch.height);
    description.gridSize = convertGridSize(dispatch.gridSize);
    description.performanceLevel = convertPerformanceLevel(dispatch.performanceLevel);
    description.implicitBarrier = dispatch.implicitBarrier;
    description.imageFormat = data.getImage(imageId(dispatch.templateImage)).dataType();
    description.flowVectorFormat = data.getImage(imageId(dispatch.outputImage)).dataType();
    description.enableHints = dispatch.hintMotionVectors.has_value();
    if (dispatch.outputCost) {
        description.costFormat = data.getImage(imageId(*dispatch.outputCost)).dataType();
    }

    auto execution = std::make_shared<Execution>(
        std::move(runtime), [&description] { return wl::Workload::fromOpticalFlow(description); }, options);
    const auto &workload = execution->workload();
    auto &session = execution->session();
    const auto images = opticalFlowImageBindings(dispatch);
    for (const auto &binding : images) {
        const auto resource = workload.resource(binding.role);
        const auto &image = data.getImage(binding.image);
        validateImage(image, binding, resource);
        session.setImageTiling(resource, image.tiling());
    }
    configureSession(session);
    auto bindings = session.createBindingSet();
    for (const auto &binding : images) {
        Bindings::bindImage(bindings, workload.resource(binding.role), data.getImage(binding.image), binding.mip);
    }
    const wl::OpticalFlowDispatchInfo info{vk::DataGraphOpticalFlowExecuteFlagsARM(dispatch.executionFlags),
                                           dispatch.meanFlowL1NormHint};
    checkBindingStatus(bindings.setOpticalFlowDispatchInfo(workload.executable(0), info), "setOpticalFlowDispatchInfo");
    execution->prepare(bindings);
    return execution;
}

} // namespace mlsdk::scenariorunner::workload
