/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "device_selection.hpp"
#include "scenario_runner/scenario_builder.hpp"
#include "tensor.hpp"

#include <gtest/gtest.h>

#include <set>
#include <utility>

#ifdef VK_ARM_tensors2
namespace {
using namespace mlsdk::scenariorunner;

TensorInfo scaledInfo(vk::Format format = vk::Format::eR8SfloatFpencodingFloat8E4M3ARM) {
    TensorInfo info{};
    info.debugName = "scaled";
    info.shape = {64};
    info.format = format;
    info.tiling = Tiling::Linear;
    info.blockScaling = BlockScalingInfo{{32}};
    return info;
}

detail::DeviceRequirements scaledRequirements() {
    detail::DeviceRequirements requirements;
    requirements.capabilities = detail::DeviceCapability::Tensors | detail::DeviceCapability::TensorBlockScaled;
    return requirements;
}

TEST(ScaledTensor, QueriesAndBindsBothPlanesOfOneTensor) {
    Context context{ScenarioOptions{}, scaledRequirements()};
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    auto &dispatcher = const_cast<vk::raii::detail::DeviceDispatcher &>(*context.device().getDispatcher());
    static PFN_vkGetTensorMemoryRequirementsARM query;
    static PFN_vkBindTensorMemoryARM bind;
    static std::set<std::pair<VkTensorARM, uint32_t>> queried;
    static std::set<std::pair<VkTensorARM, uint32_t>> bound;
    query = dispatcher.vkGetTensorMemoryRequirementsARM;
    bind = dispatcher.vkBindTensorMemoryARM;
    queried.clear();
    bound.clear();
    // cppcheck-suppress redundantAssignment
    dispatcher.vkGetTensorMemoryRequirementsARM =
        +[](VkDevice device, const VkTensorMemoryRequirementsInfoARM *info, VkMemoryRequirements2 *requirements) {
            const auto *plane = static_cast<const VkTensorPlaneInfoARM *>(info->pNext);
            EXPECT_NE(plane, nullptr);
            if (plane) {
                EXPECT_EQ(plane->sType, VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM);
                queried.emplace(info->tensor, plane->planeIndex);
            }
            query(device, info, requirements);
        };
    dispatcher.vkBindTensorMemoryARM = +[](VkDevice device, uint32_t count, const VkBindTensorMemoryInfoARM *infos) {
        for (uint32_t i = 0; i < count; ++i) {
            const auto *plane = static_cast<const VkTensorPlaneInfoARM *>(infos[i].pNext);
            EXPECT_NE(plane, nullptr);
            if (plane) {
                EXPECT_EQ(plane->sType, VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM);
                bound.emplace(infos[i].tensor, plane->planeIndex);
            }
        }
        return bind(device, count, infos);
    };
    Tensor tensor(scaledInfo());
    tensor.setup(context);
    tensor.allocateMemory(context);
    VkTensorARM handle{tensor.tensor()};
    const std::set<std::pair<VkTensorARM, uint32_t>> expected{{handle, 0}, {handle, 1}};
    EXPECT_EQ(queried, expected);
    EXPECT_EQ(bound, expected);
}

TEST(ScaledTensor, InvalidTensorSetupIsRejected) {
    Context context{ScenarioOptions{}, scaledRequirements()};
    auto info = scaledInfo();
    info.shape = {-1};
    EXPECT_THROW(Tensor{info}.setup(context), std::runtime_error);
    info = scaledInfo();
    info.tiling = Tiling::Optimal;
    EXPECT_THROW(Tensor{info}.setup(context), std::runtime_error);
    info = scaledInfo(vk::Format::eR32Sfloat);
    EXPECT_THROW(Tensor{info}.setup(context), std::runtime_error);
    info = scaledInfo();
    info.blockScaling->format = vk::Format::eR8Uint;
    EXPECT_THROW(Tensor{info}.setup(context), std::runtime_error);
    auto memoryManager = std::make_shared<ResourceMemoryManager>();
    memoryManager->markShared();
    EXPECT_THROW(Tensor{scaledInfo()}.setup(context, memoryManager), std::runtime_error);
}

} // namespace
#endif
