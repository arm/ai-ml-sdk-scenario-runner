/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "scenario_runner/resource_data.hpp"
#include "scenario_runner/types.hpp"

#include "context.hpp"
#include "vulkan_memory_manager.hpp"

#include <cstddef>
#include <optional>

namespace mlsdk::scenariorunner {

class Image {
  public:
    /// \brief Constructor
    ///
    /// \param imageInfo ImageInfo struct
    explicit Image(const ImageInfo &imageInfo);
    explicit Image(ImageInfo &&imageInfo);
    Image() = default;

    /// \brief Setup instance, assumes all aliasing objects have been constructed
    /// \param ctx           Contextual information about the Vulkan instance
    /// \param memoryManager Memory manager for this resource
    /// \param generateMipmaps Whether known initialization data requires mip generation
    /// \param opticalUsage Combined optical roles of this image in the scenario
    void setup(const Context &ctx,
               std::shared_ptr<ResourceMemoryManager> memoryManager = std::make_shared<ResourceMemoryManager>(),
               bool generateMipmaps = false, vk::DataGraphOpticalFlowImageUsageFlagsARM opticalUsage = {});

    /// \brief Image accessor
    /// \return The underlying Vulkan® image
    vk::Image image() const;

    /// The full-chain view by default, or the view for a single mip level.
    vk::ImageView imageView(std::optional<uint32_t> lod = std::nullopt) const;
    vk::ImageSubresourceRange viewRange(std::optional<uint32_t> lod = std::nullopt) const;

    /// \brief Image sampler accessor
    /// \return The underlying Vulkan® image sampler
    vk::Sampler sampler() const;

    /// \brief Get image data type
    /// \return Data type of image
    vk::Format dataType() const;

    /// \brief Get image shape
    /// \return Vector containing the shape of image
    const std::vector<int64_t> &shape() const;
    void addTransitionLayoutCommand(vk::raii::CommandBuffer &cmdBuf, vk::ImageLayout expectedLayout) const;
    void transitionLayout(const Context &ctx, vk::ImageLayout expectedLayout) const;
    void allocateMemory(const Context &ctx);
    void setTrackedLayout(vk::ImageLayout layout) const;

    /// \brief Upload packed image data (host -> device)
    /// Validates byte size, shape, mip count, and (when provided) format. Any configured
    /// mip levels not supplied by the payload are generated from the supplied levels.
    /// Partial uploads require linear-filtered blit support for the image's format and tiling;
    /// otherwise they throw std::runtime_error before modifying the image.
    void upload(const Context &ctx, const ImageDataView &data);

    /// \brief Download packed base-mip image data (device -> host)
    ImageData download(const Context &ctx);

    void store(const Context &ctx, const std::string &filename);

    bool isSampled() const;

    vk::ImageLayout getImageLayout() const;

    // An image dispatch uses General after transitioning from the tensor alias.
    vk::ImageLayout getDispatchLayout() const;

    vk::ImageTiling tiling() const;
    vk::Extent3D mipExtent(uint32_t mip) const;
    vk::ImageUsageFlags usage() const { return _usage; }
    vk::DataGraphOpticalFlowImageUsageFlagsARM opticalFlowUsage() const { return _opticalFlowUsage; }

    const std::string &debugName() const;
    const ImageInfo &getInfo() const { return _imageInfo; }

    /// Packed byte size of all configured mip levels.
    uint64_t dataSize() const;

  private:
    vk::ImageCreateInfo createInfoFor(vk::ImageTiling tiling, vk::ImageUsageFlags usage, vk::Extent3D extent,
                                      const vk::DataGraphOpticalFlowImageFormatInfoARM &opticalFormat) const;
    void validateMipLevel(uint32_t mip) const;
    uint64_t baseDataSize() const;
    uint64_t mipChainDataSize(uint32_t mipLevels) const;
    void uploadData(const Context &ctx, const void *data, size_t size, uint32_t mipLevels);
    std::vector<std::byte> getImageData(const Context &ctx);

    vk::raii::Image _image{nullptr};
    vk::raii::ImageView _imageView{nullptr};
    vk::raii::Sampler _sampler{nullptr};
    vk::Format _dataType{};
    ImageInfo _imageInfo{};
    std::shared_ptr<ResourceMemoryManager> _memoryManager;
    std::vector<vk::raii::ImageView> _imageViewMips;
    mutable vk::ImageLayout _targetLayout{};
    vk::ImageTiling _tiling{};
    vk::ImageUsageFlags _usage;
    vk::DataGraphOpticalFlowImageUsageFlagsARM _opticalFlowUsage;
};

} // namespace mlsdk::scenariorunner
