/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scenario_runner/scenario_options.hpp"

#include "compute.hpp"
#include "data_manager.hpp"
#include "device_selection.hpp"
#include "workload_optical_flow.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string_view>

namespace {
using namespace mlsdk::scenariorunner;

TEST(WorkloadOpticalFlow, ReportsAllEmulatedSessionAllocations) {
    const char *layers = testing::internal::posix::GetEnv("VK_INSTANCE_LAYERS");
    if (!layers || std::string_view(layers).find("VK_LAYER_ML_Graph_Emulation") == std::string_view::npos) {
        GTEST_SKIP() << "Requires graph emulation's transient and cache allocations";
    }

    const detail::DeviceRequirements requirements{vk::QueueFlagBits::eDataGraphARM,
                                                  detail::DeviceCapability::DataGraphOpticalFlow};
    Context context({}, requirements);
    DataManager data;
    using Usage = vk::DataGraphOpticalFlowImageUsageFlagBitsARM;
    const auto addImage = [&](uint32_t index, int64_t size, vk::Format format, Usage usage) {
        ImageInfo info{};
        info.shape = {1, size, size, 1};
        info.format = info.targetFormat = format;
        info.mips = 1;
        info.isSampled = usage == Usage::eInput;
        info.isStorage = usage == Usage::eOutput;
        const ImageId id{index};
        data.createImage(id, info);
        auto &image = data.getImageMut(id);
        image.setup(context, std::make_shared<ResourceMemoryManager>(), false, usage);
        image.allocateMemory(context);
        const auto type =
            info.isSampled ? vk::DescriptorType::eCombinedImageSampler : vk::DescriptorType::eStorageImage;
        return TypedBinding{0, index, id, {}, type};
    };
    const auto search = addImage(0, 64, vk::Format::eR8G8B8A8Unorm, Usage::eInput);
    const auto reference = addImage(1, 64, vk::Format::eR8G8B8A8Unorm, Usage::eInput);
    const auto output = addImage(2, 16, vk::Format::eR16G16Sfloat, Usage::eOutput);
    DispatchOpticalFlowData dispatch{search, reference, output};
    dispatch.width = 64;
    dispatch.height = 64;
    dispatch.gridSize = OpticalFlowGridSize::e4x4;
    const auto execution =
        workload::prepareStandaloneOpticalFlow(std::make_shared<workload::Runtime>(context), dispatch, data);

    const auto &session = execution->session();
    uint64_t expectedBytes = 0;
    uint32_t nonemptyAllocations = 0;
    for (uint32_t i = 0; i < session.dataGraphSessionMemoryCount(0); ++i) {
        const auto size = session.dataGraphSessionMemory(0, i).size;
        expectedBytes += size;
        nonemptyAllocations += size > 0;
    }
    EXPECT_GE(nonemptyAllocations, 2U);

    Compute compute(context);
    compute.registerWorkloadExecution(execution, "motion", {"DataGraphDispatch", "motion"}, true);
    const auto report = compute.getMemoryProfilingData();
    ASSERT_EQ(report.usages.size(), 1U);
    EXPECT_EQ(report.usages[0].commandName, "motion");
    EXPECT_EQ(report.usages[0].sessionMemoryBytes, expectedBytes);
}

} // namespace
