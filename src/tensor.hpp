/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "scenario_runner/resource_data.hpp"
#include "scenario_runner/types.hpp"

#include "context.hpp"
#include "vulkan_memory_manager.hpp"

#include <array>
#include <filesystem>

namespace mlsdk::scenariorunner {

struct TensorDesc;

/// Byte strides for a linear tensor view of an existing image's physical layout.
std::vector<int64_t> tensorStridesForImage(const std::vector<int64_t> &shape, vk::Format format,
                                           const ResourceMemoryManager &memoryManager);

/// @brief Read tensor NumPy files using the source paths and metadata from TensorDesc.
TensorData loadTensorData(const TensorDesc &desc);

/// @brief Write ordinary or paired value/scale NumPy files.
void writeTensorFiles(const TensorData &data, const std::filesystem::path &values,
                      const std::optional<std::filesystem::path> &scales = std::nullopt);

#ifdef VK_ARM_tensors2
// Own the scale dimensions while Vulkan consumes the two plane descriptions.
// The logical value shape must outlive this object; retrieve description() after any move.
struct BlockScaledTensorDescription {
    BlockScaledTensorDescription(const std::vector<int64_t> &shape, vk::Format format, const BlockScalingInfo &scaling,
                                 vk::TensorTilingARM tiling, vk::TensorUsageFlagsARM usage);
    vk::BlockScaledTensorDescriptionARM description() const;
    std::vector<int64_t> scaleShape;
    std::array<vk::TensorDescriptionARM, 2> planes;
};
#endif

class Tensor {
  public:
    /// \brief Constructor
    ///
    /// \param tensorInfo             Tensor info
    explicit Tensor(TensorInfo tensorInfo);
    Tensor() = default;

    /// \brief Setup instance, assumes all aliasing objects have been constructed
    /// \param ctx                    Contextual information about the Vulkan instance
    /// \param memoryManager          Memory manager for this resource
    void setup(const Context &ctx,
               std::shared_ptr<ResourceMemoryManager> memoryManager = std::make_shared<ResourceMemoryManager>());

    /// \brief Tensor accessor
    /// \return The underlying Vulkan tensor
    const vk::TensorARM &tensor() const;

    /// \brief Tensor view accessor
    /// \return The underlying Vulkan tensor view
    const vk::TensorViewARM &tensorView() const;

    /// \brief Get tensor dimensions strides
    /// \return dimensions strides
    const std::vector<int64_t> &dimStrides() const;

    /// \brief Get tensor data type
    /// \return Data type of tensor
    vk::Format dataType() const;

    /// \brief Get tensor shape
    /// \return Vector containing the shape of tensor
    const std::vector<int64_t> &shape() const;

    /// \brief Get tensor tiling setting
    /// \return tiling
    vk::TensorTilingARM tiling() const;

    vk::TensorUsageFlagsARM usage() const { return _usageFlags; }

#ifdef VK_ARM_tensors2
    const std::optional<BlockScalingInfo> &blockScaling() const { return _blockScaling; }
    vk::BlockScaledTensorDescriptionARM blockScaledDescription() const {
        return _blockScaledDescription->description();
    }
#endif

    /// \brief checks if tensor's shape has been converted from dims=[] to dims=[1]
    bool isRankConverted() const { return _rankConverted; };

    void allocateMemory(const Context &ctx);

    void fill(const void *data, size_t size) const;
    void fillZero() const;

    /// \brief Upload in‑memory tensor payload (host -> device)
    /// Validates byte size, shape, and (when provided) format
    /// \param ctx   Vulkan context
    /// \param data  Bytes + shape/format to upload
    void upload(const Context &ctx, const TensorDataView &data) const;
    void validateUpload(const TensorDataView &data) const;

    /// \brief Download tensor data with shape and format metadata (device -> host)
    /// \param ctx Vulkan context
    /// \return TensorData containing bytes + shape + format
    TensorData download(const Context &ctx) const;

    void store(const Context &ctx, const std::string &filename,
               const std::optional<std::filesystem::path> &scales = std::nullopt) const;

    const std::string &debugName() const;

  private:
    uint64_t dataSize() const;

    std::string _debugName;
    vk::raii::TensorARM _tensor{nullptr};
    vk::raii::TensorViewARM _tensorView{nullptr};
    std::vector<int64_t> _shape;
    vk::Format _dataType{vk::Format::eUndefined};
    std::vector<int64_t> _strides;
    std::shared_ptr<ResourceMemoryManager> _memoryManager{nullptr};
    vk::TensorTilingARM _tiling{vk::TensorTilingARM::eLinear};
    vk::TensorUsageFlagsARM _usageFlags;
    vk::DeviceSize _size{0};
    uint64_t _memoryOffset{0};
    bool _rankConverted{false};
    bool _descriptorBufferCaptureReplay{false};
#ifdef VK_ARM_tensors2
    std::optional<BlockScalingInfo> _blockScaling;
    std::optional<BlockScaledTensorDescription> _blockScaledDescription;
    std::shared_ptr<ResourceMemoryManager> _scaleMemoryManager;
    vk::DeviceSize _scaleSize{0};
#endif

    Tensor createStagingTensor(const Context &ctx) const;
    void uploadLinearData(const Context &ctx, const void *data, size_t size) const;
    std::vector<std::byte> getTensorData(const Context &ctx) const;
    std::vector<std::byte> getLinearTensorData(const Context &ctx) const;
};

} // namespace mlsdk::scenariorunner
