/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pipeline_cache.hpp"
#include "logging.hpp"
#include "utils.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace mlsdk::scenariorunner {

bool PipelineCache::isValidPipelineCache(const void *cacheDataPtr, size_t cacheDataSize, uint32_t expectedVendorID,
                                         uint32_t expectedDeviceID) {
    if (cacheDataSize < sizeof(VkPipelineCacheHeaderVersionOne)) {
        return false;
    }
    const auto &header = *reinterpret_cast<const VkPipelineCacheHeaderVersionOne *>(cacheDataPtr);
    if (header.headerSize != sizeof(VkPipelineCacheHeaderVersionOne)) {
        mlsdk::logging::warning("Pipeline validation: Incorrect pipeline cache header size");
        return false;
    }
    if (header.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE) {
        std::ostringstream oss;
        oss << "Pipeline validation: Incorrect pipeline header version (" << header.headerVersion << "). Expected ("
            << VK_PIPELINE_CACHE_HEADER_VERSION_ONE << ")";
        mlsdk::logging::warning(oss.str());
        return false;
    }
    if (header.vendorID != expectedVendorID || header.deviceID != expectedDeviceID) {
        std::ostringstream oss;
        oss << "Pipeline validation: Incorrect device used with cache. (VendorID, DeviceID) = (" << header.vendorID
            << ", " << header.deviceID << "). Expected (" << expectedVendorID << ", " << expectedDeviceID << ")";
        mlsdk::logging::warning(oss.str());
        return false;
    }
    return true;
}

PipelineCache::PipelineCache(const Context &ctx, const std::filesystem::path &pipelineCachePath, bool clearCache,
                             bool failOnMiss)
    : _pipelineCachePath(pipelineCachePath), _failOnMiss(failOnMiss) {
    vk::PipelineCacheCreateInfo cacheCreateInfo;
    cacheCreateInfo.sType = vk::StructureType::ePipelineCacheCreateInfo;
    cacheCreateInfo.flags = vk::PipelineCacheCreateFlagBits::eExternallySynchronized;

    if (clearCache) {
        std::filesystem::remove(pipelineCachePath);
        mlsdk::logging::info("Pipeline Cache cleared");
    } else if (std::filesystem::exists(pipelineCachePath)) {
        // Use cache file, if existing
        if (std::filesystem::file_size(pipelineCachePath) == 0) {
            mlsdk::logging::warning("Pipeline Cache skipped: size invalid");
        } else {
            auto cacheData = std::make_unique<MemoryMap>(mapFile(pipelineCachePath));
            auto props = ctx.physicalDevice().getProperties();
            if (!isValidPipelineCache(cacheData->data(), cacheData->size(), props.vendorID, props.deviceID)) {
                mlsdk::logging::warning("Pipeline Cache skipped: failed to validate.");
            } else {
                _cacheData = std::move(cacheData);
                cacheCreateInfo.initialDataSize = _cacheData->size();
                cacheCreateInfo.pInitialData = _cacheData->data();
                mlsdk::logging::info("Pipeline Cache loaded and validated.");
            }
        }
    }
    _pipelineCache = vk::raii::PipelineCache(ctx.device(), cacheCreateInfo);

    getCacheFeedbackCreateInfo(PipelineType::Unknown);
}

vk::PipelineCreationFeedbackCreateInfo *PipelineCache::getCacheFeedbackCreateInfo(PipelineType pipelineType) {
    uint32_t stageCount = 0;
    switch (pipelineType) {
    case PipelineType::Compute:
        stageCount = 1;
        break;
    case PipelineType::Graphics:
        stageCount = 2;
        break;
    case PipelineType::GraphCompute:
    case PipelineType::Unknown:
        break;
    }
    _feedback = vk::PipelineCreationFeedback(vk::PipelineCreationFeedbackFlagBits::eValid, 0);
    _stagedFeedback.assign(stageCount, vk::PipelineCreationFeedback(vk::PipelineCreationFeedbackFlagBits::eValid, 0));
    _feedbackCreateInfo = vk::PipelineCreationFeedbackCreateInfo(
        &_feedback, static_cast<uint32_t>(_stagedFeedback.size()), _stagedFeedback.data());
    return &_feedbackCreateInfo;
}

bool PipelineCache::wasPipelineCacheHit() const {
    const auto cacheHit = vk::PipelineCreationFeedbackFlagBits::eApplicationPipelineCacheHit;
    if (static_cast<bool>(_feedback.flags & cacheHit)) {
        return true;
    }
    return std::any_of(_stagedFeedback.begin(), _stagedFeedback.end(), [cacheHit](const auto &stageFeedback) {
        return static_cast<bool>(stageFeedback.flags & cacheHit);
    });
}

void PipelineCache::save() {
    if (failOnCacheMiss()) {
        mlsdk::logging::info("Pipeline Cache not stored");
        return;
    }

    // Release read-only mapping before truncating the file.
    _cacheData.reset();

    // Save updated cache to disk
    std::ofstream fstream(_pipelineCachePath.string(), std::ofstream::binary | std::ofstream::trunc);
    if (!fstream.is_open()) {
        throw std::runtime_error("Error storing pipeline cache into: " + _pipelineCachePath.string());
    }
    fstream.exceptions(std::ios::badbit | std::ios::failbit);
    const auto data = _pipelineCache.getData();
    fstream.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size()));
    fstream.close();
    mlsdk::logging::info("Pipeline Cache stored");
}

} // namespace mlsdk::scenariorunner
