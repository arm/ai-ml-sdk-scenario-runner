/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vgf_view.hpp"

#include "data_manager.hpp"
#include "iresource.hpp"
#include "utils.hpp"

#include "mlworkloadlib/workload.hpp"
#include "vgf/vulkan_helpers.generated.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <optional>
#include <string_view>

namespace mlsdk::scenariorunner {

std::vector<uint32_t> VgfView::tensorImageAliasGroups() const {
    std::vector<uint32_t> groups;
    for (uint32_t i = 0; i < resourceTableDecoder->size(); ++i) {
        const auto alias = resourceTableDecoder->getAliasGroupId(i);
        const auto type = resourceTableDecoder->getDescriptorType(i);
        if (alias && type &&
            (*type == static_cast<int32_t>(vk::DescriptorType::eTensorARM) ||
             *type == static_cast<int32_t>(vk::DescriptorType::eStorageImage) ||
             *type == static_cast<int32_t>(vk::DescriptorType::eCombinedImageSampler))) {
            if (std::find(groups.begin(), groups.end(), *alias) == groups.end()) {
                groups.push_back(*alias);
            }
        }
    }
    return groups;
}

workloadlib::Workload VgfView::createWorkload() const {
    if (hasResolvedOverrides()) {
        throw std::runtime_error("Resolved VGF sources require the direct executor until resolved import is supported");
    }
    return workloadlib::Workload::fromVGF({static_cast<const std::byte *>(mapped->data()), mapped->size()});
}

namespace {

// Translate checked mapping errors at this component's existing error boundary.
const void *mappedRange(const MemoryMap &mapping, size_t offset, size_t length) {
    std::string_view bytes;
    if (const auto error = mapping.view(offset, length, bytes)) {
        throw std::system_error(error, "Mapped file range is out of bounds");
    }
    return bytes.data();
}

std::string_view categoryToSuffix(vgflib::ResourceCategory category) {
    switch (category) {
    case vgflib::ResourceCategory::INPUT:
        return "_input";
    case vgflib::ResourceCategory::OUTPUT:
        return "_output";
    case vgflib::ResourceCategory::INTERMEDIATE:
        return "_intermediate";
    case vgflib::ResourceCategory::CONSTANT:
        return "_constant";
    default:
        throw std::runtime_error("Unknown resource category");
    }
}

std::string createResourceName(uint32_t index, vgflib::ResourceCategory category) {
    return std::string("Resource_").append(std::to_string(index)).append(categoryToSuffix(category));
}

uint32_t bufferElementCount(const vgflib::DataView<int64_t> &shape) {
    return static_cast<uint32_t>(
        std::abs(std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<>())));
}

uint32_t bufferSize(const vgflib::DataView<int64_t> &shape, vk::Format format) {
    return bufferElementCount(shape) * elementSizeFromVkFormat(format);
}

constexpr vgflib::DescriptorType DESCRIPTOR_TYPE_UNKNOWN = 0;
constexpr vgflib::DescriptorType DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER = 1;
constexpr vgflib::DescriptorType DESCRIPTOR_TYPE_STORAGE_IMAGE = 3;
constexpr vgflib::DescriptorType DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6;
constexpr vgflib::DescriptorType DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr vgflib::DescriptorType DESCRIPTOR_TYPE_TENSOR_ARM = 1000460000;

constexpr vk::DescriptorType getVkDescriptorType(vgflib::DescriptorType descriptorType) {
    switch (descriptorType) {
    case DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        return vk::DescriptorType::eCombinedImageSampler;
    case DESCRIPTOR_TYPE_STORAGE_IMAGE:
        return vk::DescriptorType::eStorageImage;
    case DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case DESCRIPTOR_TYPE_STORAGE_BUFFER:
        return vk::DescriptorType::eStorageBuffer;
    case DESCRIPTOR_TYPE_TENSOR_ARM:
        return vk::DescriptorType::eTensorARM;
    default:
        throw std::runtime_error("Descriptor type from VGF file not found");
    }
}

std::vector<int64_t> getScenarioImageShape(const vgflib::DataView<int64_t> &vgfShape, vk::Format format) {
    if (vgfShape.size() != 3 && vgfShape.size() != 4) {
        throw std::runtime_error("VGF image resources must have shape [H, W, C] or [1, H, W, C]");
    }

    const auto heightIndex = static_cast<uint32_t>(vgfShape.size() - 3);
    if (vgfShape.size() == 4 && vgfShape[0] != 1) {
        throw std::runtime_error("VGF image resources must have a batch size of 1");
    }

    const auto channels = vgfShape[heightIndex + 2];
    const auto formatChannels = static_cast<int64_t>(numComponentsFromVkFormat(format));
    if (channels != formatChannels) {
        throw std::runtime_error("VGF image channel count " + std::to_string(channels) +
                                 " does not match format component count " + std::to_string(formatChannels));
    }

    // VGF stores the logical HWC or NHWC shape for all views of a value,
    // including aliased tensor and image resources. Convert it to ImageInfo's
    // [N, W, H, depth] layout; the image channel count is encoded in the format.
    return {1, vgfShape[heightIndex + 1], vgfShape[heightIndex], 1};
}

struct ModelInterfaceLookup {
    uint32_t mrtIndex;
    bool isOutput;
    uint32_t slotIndex;
};

std::optional<ModelInterfaceLookup> findModelInterfaceResource(const vgfutils::ModelInterface &modelInterface,
                                                               uint32_t bindingId) {
    const auto findInBindings = [&](const std::vector<vgfutils::ModelInterfaceEntry> &bindings,
                                    bool isOutput) -> std::optional<ModelInterfaceLookup> {
        for (const auto &entry : bindings) {
            const auto &binding = entry.bindingSlot;
            if (binding.mBinding == bindingId) {
                return ModelInterfaceLookup{binding.mMrtIndex, isOutput, binding.mIndex};
            }
        }
        return std::nullopt;
    };

    if (const auto input = findInBindings(modelInterface.inputs, false)) {
        return input;
    }
    return findInBindings(modelInterface.outputs, true);
}

std::optional<uint32_t> findModelInterfaceMrtIndex(const vgfutils::ModelInterface &modelInterface, uint32_t bindingId) {
    const auto result = findModelInterfaceResource(modelInterface, bindingId);
    return result ? std::optional<uint32_t>{result->mrtIndex} : std::nullopt;
}

std::runtime_error unsupportedVgfSamplerValue(const std::string &field, const std::string &value) {
    return std::runtime_error("Unsupported VGF sampler " + field + ": " + value);
}

FilterMode vgfSamplerFilterToFilterMode(uint32_t filter) {
    const auto vgfFilter = vgflib::ToFilterType(static_cast<VkFilter>(filter));
    if (!vgflib::ValidateDecodedFilterType(vgfFilter)) {
        throw unsupportedVgfSamplerValue("filter", vgflib::FilterTypeToName(vgfFilter));
    }

    const auto vkFilter = static_cast<vk::Filter>(vgflib::ToVkFilter(vgfFilter));
    switch (vkFilter) {
    case vk::Filter::eNearest:
        return FilterMode::Nearest;
    case vk::Filter::eLinear:
        return FilterMode::Linear;
    default:
        throw unsupportedVgfSamplerValue("filter", vk::to_string(vkFilter));
    }
}

AddressMode vgfSamplerAddressModeToAddressMode(uint32_t addressMode) {
    const auto vgfAddressMode = vgflib::ToSamplerAddressModeType(static_cast<VkSamplerAddressMode>(addressMode));
    if (!vgflib::ValidateDecodedSamplerAddressModeType(vgfAddressMode)) {
        throw unsupportedVgfSamplerValue("address mode", vgflib::SamplerAddressModeTypeToName(vgfAddressMode));
    }

    const auto vkAddressMode = static_cast<vk::SamplerAddressMode>(vgflib::ToVkSamplerAddressMode(vgfAddressMode));
    switch (vkAddressMode) {
    case vk::SamplerAddressMode::eClampToBorder:
        return AddressMode::ClampBorder;
    case vk::SamplerAddressMode::eClampToEdge:
        return AddressMode::ClampEdge;
    case vk::SamplerAddressMode::eRepeat:
        return AddressMode::Repeat;
    case vk::SamplerAddressMode::eMirroredRepeat:
        return AddressMode::MirroredRepeat;
    default:
        throw unsupportedVgfSamplerValue("address mode", vk::to_string(vkAddressMode));
    }
}

BorderColor vgfBorderColorToBorderColor(uint32_t borderColor) {
    const auto vgfBorderColor = vgflib::ToBorderColorType(static_cast<VkBorderColor>(borderColor));
    if (!vgflib::ValidateDecodedBorderColorType(vgfBorderColor)) {
        throw unsupportedVgfSamplerValue("border color", vgflib::BorderColorTypeToName(vgfBorderColor));
    }

    const auto vkBorderColor = static_cast<vk::BorderColor>(vgflib::ToVkBorderColor(vgfBorderColor));
    switch (vkBorderColor) {
    case vk::BorderColor::eFloatTransparentBlack:
        return BorderColor::FloatTransparentBlack;
    case vk::BorderColor::eFloatOpaqueBlack:
        return BorderColor::FloatOpaqueBlack;
    case vk::BorderColor::eFloatOpaqueWhite:
        return BorderColor::FloatOpaqueWhite;
    case vk::BorderColor::eIntTransparentBlack:
        return BorderColor::IntTransparentBlack;
    case vk::BorderColor::eIntOpaqueBlack:
        return BorderColor::IntOpaqueBlack;
    case vk::BorderColor::eIntOpaqueWhite:
        return BorderColor::IntOpaqueWhite;
    case vk::BorderColor::eFloatCustomEXT:
        return BorderColor::FloatCustomEXT;
    case vk::BorderColor::eIntCustomEXT:
        return BorderColor::IntCustomEXT;
    default:
        throw unsupportedVgfSamplerValue("border color", vk::to_string(vkBorderColor));
    }
}

void applyVgfSamplerConfigIfPresent(const vgflib::ModelResourceTableDecoder &decoder, uint32_t resourceIndex,
                                    ImageInfo &info) {
    const auto *const samplerConfigHandle = decoder.getSamplerConfigHandle(resourceIndex);
    if (samplerConfigHandle == nullptr) {
        return;
    }

    const auto addressModeU = decoder.getSamplerConfigAddressModeU(samplerConfigHandle);
    const auto addressModeV = decoder.getSamplerConfigAddressModeV(samplerConfigHandle);

    info.samplerSettings.minFilter =
        vgfSamplerFilterToFilterMode(decoder.getSamplerConfigMinFilter(samplerConfigHandle));
    info.samplerSettings.magFilter =
        vgfSamplerFilterToFilterMode(decoder.getSamplerConfigMagFilter(samplerConfigHandle));
    info.samplerSettings.borderColor =
        vgfBorderColorToBorderColor(decoder.getSamplerConfigBorderColor(samplerConfigHandle));
    info.samplerSettings.addressModeU = vgfSamplerAddressModeToAddressMode(addressModeU);
    info.samplerSettings.addressModeV = vgfSamplerAddressModeToAddressMode(addressModeV);
}

} // namespace

VgfView::VgfView(std::string vgfFileName, std::unique_ptr<MemoryMap> mapped,
                 std::unique_ptr<vgflib::ModuleTableDecoder> moduleTableDecoder,
                 std::unique_ptr<vgflib::ModelSequenceTableDecoder> sequenceDecoder,
                 std::unique_ptr<vgflib::ModelResourceTableDecoder> resourceDecoder,
                 std::unique_ptr<vgflib::ConstantDecoder> constantTableDecoder)
    : _vgfFileName(std::move(vgfFileName)), mapped(std::move(mapped)),
      moduleTableDecoder(std::move(moduleTableDecoder)), sequenceTableDecoder(std::move(sequenceDecoder)),
      resourceTableDecoder(std::move(resourceDecoder)), constantTableDecoder(std::move(constantTableDecoder)),
      modelInterface(vgfutils::parseModelInterface(*sequenceTableDecoder, *resourceTableDecoder)) {}

VgfView VgfView::createVgfView(std::string vgfFile) {

    auto mapped = std::make_unique<MemoryMap>(mapFile(vgfFile));
    auto headerDecoder = vgflib::CreateHeaderDecoder(mapped->data(), vgflib::HeaderSize(), mapped->size());
    if (!headerDecoder) {
        throw std::runtime_error("Invalid VGF header");
    }

    const auto moduleTableOffset = headerDecoder->GetModuleTableOffset();
    const auto moduleTableSize = headerDecoder->GetModuleTableSize();

    const auto resourceTableOffset = headerDecoder->GetModelResourceTableOffset();
    const auto resourceTableSize = headerDecoder->GetModelResourceTableSize();

    const auto sequenceTableOffset = headerDecoder->GetModelSequenceTableOffset();
    const auto sequenceTableSize = headerDecoder->GetModelSequenceTableSize();

    const auto constantsOffset = headerDecoder->GetConstantsOffset();
    const auto constantsSize = headerDecoder->GetConstantsSize();

    auto moduleTableDecoder =
        vgflib::CreateModuleTableDecoder(mappedRange(*mapped, moduleTableOffset, moduleTableSize), moduleTableSize);
    if (!moduleTableDecoder) {
        throw std::runtime_error("Invalid module table section");
    }
    auto sequenceTableDecoder = vgflib::CreateModelSequenceTableDecoder(
        mappedRange(*mapped, sequenceTableOffset, sequenceTableSize), sequenceTableSize);
    if (!sequenceTableDecoder) {
        throw std::runtime_error("Invalid model sequence table section");
    }
    auto resourceTableDecoder = vgflib::CreateModelResourceTableDecoder(
        mappedRange(*mapped, resourceTableOffset, resourceTableSize), resourceTableSize);
    if (!resourceTableDecoder) {
        throw std::runtime_error("Invalid model resource table section");
    }
    auto constantTableDecoder =
        vgflib::CreateConstantDecoder(mappedRange(*mapped, constantsOffset, constantsSize), constantsSize);
    if (!constantTableDecoder) {
        throw std::runtime_error("Invalid constant section");
    }

    VgfView vgfView(std::move(vgfFile), std::move(mapped), std::move(moduleTableDecoder),
                    std::move(sequenceTableDecoder), std::move(resourceTableDecoder), std::move(constantTableDecoder));
    return vgfView;
}

std::shared_ptr<const VgfView> loadVgfView(const std::string &sourcePath) {
    return std::make_shared<const VgfView>(VgfView::createVgfView(sourcePath));
}

size_t VgfView::getNumSegments() const { return sequenceTableDecoder->modelSequenceTableSize(); }

ModuleType VgfView::getSegmentType(uint32_t segmentIndex) const {
    switch (sequenceTableDecoder->getSegmentType(segmentIndex)) {
    case vgflib::ModuleType::GRAPH:
        return ModuleType::GRAPH;
    case vgflib::ModuleType::COMPUTE:
        return ModuleType::SHADER;
    default:
        throw std::runtime_error("Unknown module type");
    }
}

std::string VgfView::getSegmentName(uint32_t segmentIndex) const {
    std::string segmentName(sequenceTableDecoder->getSegmentName(segmentIndex));
    if (!segmentName.empty()) {
        return segmentName;
    }
    return "segment_" + std::to_string(segmentIndex);
}

bool VgfView::hasTensorIntermediates(bool scaledOnly) const {
    return findTensorIntermediate(scaledOnly, /*unresolvedOnly=*/false).has_value();
}

std::optional<uint32_t> VgfView::findUnresolvedTensorIntermediate() const {
    return findTensorIntermediate(/*scaledOnly=*/false, /*unresolvedOnly=*/true);
}

std::optional<uint32_t> VgfView::findTensorIntermediate(bool scaledOnly, bool unresolvedOnly) const {
    for (uint32_t resourceIndex = 0; resourceIndex < resourceTableDecoder->size(); ++resourceIndex) {
        if (resourceTableDecoder->getCategory(resourceIndex) == vgflib::ResourceCategory::INTERMEDIATE &&
            isTensorResource(resourceIndex) &&
            (!scaledOnly || resourceTableDecoder->getScaledTensorConfigHandle(resourceIndex)) &&
            (!unresolvedOnly || !isConcreteShape(getTensorShape(resourceIndex)))) {
            return resourceIndex;
        }
    }
    return std::nullopt;
}

bool VgfView::isTensorResource(uint32_t mrtIndex) const {
    return resourceTableDecoder->getDescriptorType(mrtIndex) == DESCRIPTOR_TYPE_TENSOR_ARM;
}

bool VgfView::hasSPVModule(uint32_t segmentIndex) const {
    uint32_t moduleIndex = sequenceTableDecoder->getSegmentModuleIndex(segmentIndex);
    return moduleTableDecoder->hasSPIRVCode(moduleIndex);
}

bool VgfView::hasGLSLModule(uint32_t segmentIndex) const {
    uint32_t moduleIndex = sequenceTableDecoder->getSegmentModuleIndex(segmentIndex);
    return moduleTableDecoder->hasGLSLCode(moduleIndex);
}

bool VgfView::hasHLSLModule(uint32_t segmentIndex) const {
    uint32_t moduleIndex = sequenceTableDecoder->getSegmentModuleIndex(segmentIndex);
    return moduleTableDecoder->hasHLSLCode(moduleIndex);
}

bool VgfView::isExternalDataGraphBinary(uint32_t segmentIndex) const {
    const auto moduleIndex = sequenceTableDecoder->getSegmentModuleIndex(segmentIndex);
    return moduleTableDecoder->isExternalDataGraphBinary(moduleIndex);
}

std::string VgfView::getModuleName(uint32_t segmentIndex) const {
    uint32_t moduleIndex = sequenceTableDecoder->getSegmentModuleIndex(segmentIndex);
    return std::string(moduleTableDecoder->getModuleName(moduleIndex));
}

std::string VgfView::getModuleEntryPoint(uint32_t segmentIndex) const {
    uint32_t moduleIndex = sequenceTableDecoder->getSegmentModuleIndex(segmentIndex);
    return std::string(moduleTableDecoder->getModuleEntryPoint(moduleIndex));
}

vgflib::DataView<uint32_t> VgfView::getSPVModuleCode(uint32_t segmentIndex) const {
    if (const auto shapedModule = shapedSpirvModules.find(segmentIndex); shapedModule != shapedSpirvModules.end()) {
        return {shapedModule->second.data(), shapedModule->second.size()};
    }

    uint32_t moduleIndex = sequenceTableDecoder->getSegmentModuleIndex(segmentIndex);
    return moduleTableDecoder->getSPIRVModuleCode(moduleIndex);
}

void VgfView::setSPVModuleCode(uint32_t segmentIndex, std::vector<uint32_t> moduleCode) {
    shapedSpirvModules[segmentIndex] = std::move(moduleCode);
}

std::string VgfView::getGLSLModuleCode(uint32_t segmentIndex) const {
    uint32_t moduleIndex = sequenceTableDecoder->getSegmentModuleIndex(segmentIndex);
    return std::string(moduleTableDecoder->getGLSLModuleCode(moduleIndex));
}

std::string VgfView::getHLSLModuleCode(uint32_t segmentIndex) const {
    uint32_t moduleIndex = sequenceTableDecoder->getSegmentModuleIndex(segmentIndex);
    return std::string(moduleTableDecoder->getHLSLModuleCode(moduleIndex));
}

vgflib::DataView<uint32_t> VgfView::getDispatchShape(uint32_t segmentIndex) const {
    return sequenceTableDecoder->getSegmentDispatchShape(segmentIndex);
}

std::vector<vgflib::GraphConstantBinding> VgfView::getSegmentConstantBindings(uint32_t segmentIndex) const {
    const auto *handle = sequenceTableDecoder->getSegmentConstantBindingsHandle(segmentIndex);
    const auto size = sequenceTableDecoder->getGraphConstantBindingsSize(handle);

    std::vector<vgflib::GraphConstantBinding> bindings;
    bindings.reserve(size);
    for (uint32_t bindingIdx = 0; bindingIdx < size; ++bindingIdx) {
        bindings.push_back(sequenceTableDecoder->getGraphConstantBinding(handle, bindingIdx));
    }
    return bindings;
}

vgflib::FormatType VgfView::getConstantFormat(uint32_t constantIndex) const {
    uint32_t mrtIndex = constantTableDecoder->getConstantMrtIndex(constantIndex);
    if (mrtIndex == vgflib::CONSTANT_INVALID_MRT_INDEX) {
        throw std::runtime_error("Invalid constant metadata at index " + std::to_string(constantIndex));
    }
    if (resourceTableDecoder->getCategory(mrtIndex) != vgflib::ResourceCategory::CONSTANT) {
        throw std::runtime_error("Resource not marked as constant");
    }
    return resourceTableDecoder->getVkFormat(mrtIndex);
}

int64_t VgfView::getConstantSparsityDimension(uint32_t constantIndex) const {
    return constantTableDecoder->getConstantSparsityDimension(constantIndex);
}

vgflib::DataView<int64_t> VgfView::getConstantShape(uint32_t constantIndex) const {
    uint32_t mrtIndex = constantTableDecoder->getConstantMrtIndex(constantIndex);
    if (mrtIndex == vgflib::CONSTANT_INVALID_MRT_INDEX) {
        throw std::runtime_error("Invalid constant metadata at index " + std::to_string(constantIndex));
    }
    if (resourceTableDecoder->getCategory(mrtIndex) != vgflib::ResourceCategory::CONSTANT) {
        throw std::runtime_error("Resource not marked as constant");
    }
    return resourceTableDecoder->getTensorShape(mrtIndex);
}

vgflib::DataView<uint8_t> VgfView::getConstantData(uint32_t constantIndex) const {
    return constantTableDecoder->getConstant(constantIndex);
}

vgflib::DataView<int64_t> VgfView::getConstantStrides(uint32_t constantIndex) const {
    const auto mrtIndex = constantTableDecoder->getConstantMrtIndex(constantIndex);
    if (mrtIndex == vgflib::CONSTANT_INVALID_MRT_INDEX) {
        throw std::runtime_error("Invalid constant metadata at index " + std::to_string(constantIndex));
    }
    if (resourceTableDecoder->getCategory(mrtIndex) != vgflib::ResourceCategory::CONSTANT) {
        throw std::runtime_error("Resource not marked as constant");
    }
    return resourceTableDecoder->getTensorStride(mrtIndex);
}

std::optional<VgfView::ScaledConstantConfig> VgfView::getConstantScaledTensorConfig(uint32_t constantIndex) const {
    const auto mrtIndex = constantTableDecoder->getConstantMrtIndex(constantIndex);
    if (mrtIndex == vgflib::CONSTANT_INVALID_MRT_INDEX) {
        throw std::runtime_error("Invalid constant metadata at index " + std::to_string(constantIndex));
    }
    if (resourceTableDecoder->getCategory(mrtIndex) != vgflib::ResourceCategory::CONSTANT) {
        throw std::runtime_error("Resource not marked as constant");
    }
    const auto *config = resourceTableDecoder->getScaledTensorConfigHandle(mrtIndex);
    if (config == nullptr) {
        return std::nullopt;
    }
    return ScaledConstantConfig{resourceTableDecoder->getScaledTensorConfigBlockShape(config),
                                resourceTableDecoder->getScaledTensorConfigScaleFormat(config)};
}

std::vector<VgfView::VgfBinding> VgfView::getBindings(uint32_t segmentIndex) const {
    // Get segment binding infos
    std::vector<VgfBinding> bindings;
    auto descSetSize = sequenceTableDecoder->getSegmentDescriptorSetInfosSize(segmentIndex);
    // For each segment descriptor set entry:
    for (uint32_t descIdx = 0; descIdx < descSetSize; ++descIdx) {
        const uint32_t set = sequenceTableDecoder->getSegmentDescriptorSetIndex(segmentIndex, descIdx);
        const auto *handle = sequenceTableDecoder->getDescriptorBindingSlotsHandle(segmentIndex, descIdx);
        // For each descriptor set binding:
        for (uint32_t slot = 0; slot < sequenceTableDecoder->getBindingsSize(handle); ++slot) {
            auto mrtIndex = sequenceTableDecoder->getBindingSlotMrtIndex(handle, slot);
            const auto expectedType = resourceTableDecoder->getDescriptorType(mrtIndex);
            const auto vkDescriptorType = getVkDescriptorType(expectedType.value_or(DESCRIPTOR_TYPE_UNKNOWN));
            auto bindingId = sequenceTableDecoder->getBindingSlotBinding(handle, slot);
            bindings.push_back({set, bindingId, mrtIndex, vkDescriptorType});
        }
    }

    return bindings;
}

VgfView::DescriptorBindingMrtMap VgfView::getSegmentMrtIndexes(uint32_t segmentIndex) const {
    DescriptorBindingMrtMap mrtIndexes;
    for (const auto &binding : getBindings(segmentIndex)) {
        mrtIndexes[{binding.set, binding.id}] = binding.resourceIndex;
    }
    return mrtIndexes;
}

bool VgfView::hasImageBindings(uint32_t segmentIndex) const {
    const auto bindings = getBindings(segmentIndex);
    return std::any_of(bindings.begin(), bindings.end(), [](const auto &binding) { return binding.isImage(); });
}

std::optional<uint32_t> VgfView::getModelInterfaceMrtIndex(uint32_t bindingId) const {
    return findModelInterfaceMrtIndex(modelInterface, bindingId);
}

#ifdef VK_ARM_tensors2
std::optional<BlockScalingInfo> VgfView::getTensorBlockScaling(uint32_t mrtIndex) const {
    const auto *config = resourceTableDecoder->getScaledTensorConfigHandle(mrtIndex);
    if (!config) {
        return std::nullopt;
    }
    if (!resourceTableDecoder->getTensorStride(mrtIndex).empty()) {
        throw std::runtime_error("Block-scaled VGF tensors require implicit dense strides");
    }
    if (resourceTableDecoder->getScaledTensorConfigScaleFormat(config) != vgflib::ScaleFormat::E8M0) {
        throw std::runtime_error("Block-scaled VGF tensors require E8M0 scales");
    }
    const auto blocks = resourceTableDecoder->getScaledTensorConfigBlockShape(config);
    BlockScalingInfo scaling;
    scaling.blockShape.assign(blocks.begin(), blocks.end());
    return scaling;
}
#endif

vgflib::DataView<int64_t> VgfView::getTensorShape(uint32_t mrtIndex) const {
    if (const auto resolvedShape = resolvedMrtShapes.find(mrtIndex); resolvedShape != resolvedMrtShapes.end()) {
        return {resolvedShape->second.data(), resolvedShape->second.size()};
    }

    return resourceTableDecoder->getTensorShape(mrtIndex);
}

void VgfView::setTensorShape(uint32_t mrtIndex, std::vector<int64_t> shape) {
    resolvedMrtShapes[mrtIndex] = std::move(shape);
}

std::optional<uint32_t> VgfView::resolveExternalBinding(const DataManager &dataManager,
                                                        const TypedBinding &binding) const {
    const auto lookup = findModelInterfaceResource(modelInterface, binding.id);
    if (!lookup) {
        return std::nullopt;
    }
    const DataManagerResourceViewer viewer(dataManager, binding.resource);
    validateResource(viewer, lookup->mrtIndex, lookup->isOutput ? "output" : "input", lookup->slotIndex);
    return lookup->mrtIndex;
}

std::vector<TypedBinding>
VgfView::resolveBindings(uint32_t segmentIndex, const DataManager &dataManager,
                         const std::vector<TypedBinding> &externalBindings,
                         const std::unordered_map<uint32_t, MemoryResourceId> &intermediates) const {
    // Add model inputs and outputs to the MRT-index mapping created for intermediate resources.
    auto resolvedResources = intermediates;
    for (const auto &externalBinding : externalBindings) {
        if (const auto index = resolveExternalBinding(dataManager, externalBinding)) {
            resolvedResources.insert_or_assign(*index, externalBinding.resource);
        }
    }

    // Resolve each segment descriptor binding's MRT index to its typed runtime resource ID.
    const auto vgfBindings = getBindings(segmentIndex);
    std::vector<TypedBinding> bindings;
    bindings.reserve(vgfBindings.size());
    for (const auto &vgfBinding : vgfBindings) {
        const auto resource = resolvedResources.find(vgfBinding.resourceIndex);
        if (resource == resolvedResources.end()) {
            throw std::runtime_error("No resource found for VGF binding");
        }
        bindings.push_back({vgfBinding.set, vgfBinding.id, resource->second, std::nullopt, vgfBinding.descriptorType});
    }
    return bindings;
}

std::optional<uint32_t> VgfView::getModelResourceAliasGroup(uint32_t bindingId) const {
    const auto resourceIndex = findModelInterfaceMrtIndex(modelInterface, bindingId);
    if (!resourceIndex.has_value()) {
        throw std::runtime_error("No model interface resource found for binding ID " + std::to_string(bindingId));
    }
    return resourceTableDecoder->getAliasGroupId(*resourceIndex);
}

void VgfView::validateResource(const IResourceViewer &resourceViewer, uint32_t vgfMrtIndex,
                               std::string_view vgfDirection, uint32_t vgfSlotIndex) const {
    std::optional<vgflib::DescriptorType> expectedType = resourceTableDecoder->getDescriptorType(vgfMrtIndex);
    if (!expectedType.has_value()) {
        throw std::runtime_error("Descriptor type not found from VGF file");
    }

    auto format = resourceTableDecoder->getVkFormat(vgfMrtIndex);
    const auto descriptorType = expectedType.value();
    const auto getVgfContext = [this, vgfDirection, vgfSlotIndex]() {
        return "VGF '" + _vgfFileName + "' " + std::string(vgfDirection) + " idx " + std::to_string(vgfSlotIndex);
    };
    switch (descriptorType) {
    case DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case DESCRIPTOR_TYPE_STORAGE_BUFFER: {
        const auto &buffer = resourceViewer.getBuffer();

        // Check if buffer sizes match
        auto shape = getTensorShape(vgfMrtIndex);
        auto expectedBufferSize = bufferSize(shape, vk::Format(format));
        if (buffer.size() != expectedBufferSize) {
            throw std::runtime_error(getVgfContext() + " expects buffer size " + std::to_string(expectedBufferSize) +
                                     " but scenario buffer '" + buffer.debugName() + "' has size " +
                                     std::to_string(buffer.size()));
        }
    } break;
    case DESCRIPTOR_TYPE_TENSOR_ARM: {
        const auto &tensor = resourceViewer.getTensor();
        const std::vector<int64_t> actualTensorShape =
            tensor.isRankConverted() ? std::vector<int64_t>(0) : tensor.shape();

        auto dims = getTensorShape(vgfMrtIndex);
        const std::vector<int64_t> expectedTensorShape(dims.begin(), dims.end());

        // Check if tensor shapes match
        if (actualTensorShape != expectedTensorShape) {
            throw std::runtime_error(getVgfContext() + " has shape " + formatShape(expectedTensorShape) +
                                     " but scenario tensor '" + tensor.debugName() + "' has shape " +
                                     formatShape(actualTensorShape));
        }

        // Check if tensor data formats match
        if (static_cast<int32_t>(tensor.dataType()) != format) {
            throw std::runtime_error(getVgfContext() + " has format " + vk::to_string(vk::Format(format)) +
                                     " but scenario tensor '" + tensor.debugName() + "' has format " +
                                     vk::to_string(tensor.dataType()));
        }
#ifdef VK_ARM_tensors2
        const auto scaling = getTensorBlockScaling(vgfMrtIndex);
        const auto &actualScaling = tensor.blockScaling();
        if (scaling.has_value() != actualScaling.has_value() ||
            (scaling &&
             (scaling->blockShape != actualScaling->blockShape || scaling->format != actualScaling->format))) {
            throw std::runtime_error(getVgfContext() + " block scaling does not match the scenario tensor");
        }
#else
        if (resourceTableDecoder->getScaledTensorConfigHandle(vgfMrtIndex)) {
            throw std::runtime_error("Block-scaled VGF tensors require VK_ARM_tensors2 headers");
        }
#endif
    } break;
    case DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case DESCRIPTOR_TYPE_STORAGE_IMAGE: {
        const auto &image = resourceViewer.getImage();
        const auto &actualImageShape = image.shape();

        auto dims = getTensorShape(vgfMrtIndex);
        const auto expectedImageShape = getScenarioImageShape(dims, vk::Format(format));
        if (actualImageShape != expectedImageShape) {
            throw std::runtime_error(getVgfContext() + " has shape " + formatShape(expectedImageShape) +
                                     " but scenario image '" + image.debugName() + "' has shape " +
                                     formatShape(actualImageShape));
        }

        if (static_cast<int32_t>(image.dataType()) != format) {
            throw std::runtime_error(getVgfContext() + " has format " + vk::to_string(vk::Format(format)) +
                                     " but scenario image '" + image.debugName() + "' has format " +
                                     vk::to_string(image.dataType()));
        }
    } break;
    default:
        throw std::runtime_error(getVgfContext() +
                                 "No resource validation should be performed for resources different from tensors, "
                                 "buffers, and images. Found descriptor type: " +
                                 std::to_string(descriptorType));
    }
}

VgfResourceCreationResult VgfView::createIntermediateResources(IResourceCreator &creator) const {
    // Iterate over all VGF resources, recording aliases and creating intermediates.
    size_t numResources = resourceTableDecoder->size();
    VgfResourceCreationResult result;
    for (uint32_t resourceIndex = 0; resourceIndex < numResources; ++resourceIndex) {
        auto resourceCategory = resourceTableDecoder->getCategory(resourceIndex);
        if (resourceCategory == vgflib::ResourceCategory::INTERMEDIATE) {
            const auto addResource = [&](MemoryResourceId id) {
                result.intermediateResources.emplace(resourceIndex, id);
                if (const auto aliasGroupId = resourceTableDecoder->getAliasGroupId(resourceIndex)) {
                    result.memoryGroups[*aliasGroupId].push_back(id);
                }
            };
            auto debugName = createResourceName(resourceIndex, resourceCategory);
            const auto shape = getTensorShape(resourceIndex);
            const auto type = resourceTableDecoder->getDescriptorType(resourceIndex);
            const auto descriptorType = type.value_or(DESCRIPTOR_TYPE_UNKNOWN);
            switch (descriptorType) {
            case DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case DESCRIPTOR_TYPE_STORAGE_BUFFER: {
                auto expectedBufferSize =
                    bufferSize(shape, vk::Format(resourceTableDecoder->getVkFormat(resourceIndex)));

                // Create Scenario Runner buffer resource
                BufferInfo info{std::move(debugName), expectedBufferSize};
                addResource(creator.createBuffer(std::move(info)));
            } break;
            case DESCRIPTOR_TYPE_TENSOR_ARM: {
                auto format = resourceTableDecoder->getVkFormat(resourceIndex);

                TensorInfo info{};
                info.debugName = std::move(debugName);
                info.shape.assign(shape.begin(), shape.end());
                info.format = vk::Format(format);
#ifdef VK_ARM_tensors2
                info.blockScaling = getTensorBlockScaling(resourceIndex);
                if (info.blockScaling) {
                    info.tiling = Tiling::Linear;
                }
#else
                if (resourceTableDecoder->getScaledTensorConfigHandle(resourceIndex)) {
                    throw std::runtime_error("Block-scaled VGF tensors require VK_ARM_tensors2 headers");
                }
#endif

                // Create Scenario Runner tensor
                addResource(creator.createTensor(std::move(info)));
            } break;
            case DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case DESCRIPTOR_TYPE_STORAGE_IMAGE: {
                auto format = resourceTableDecoder->getVkFormat(resourceIndex);

                ImageInfo info{};
                info.debugName = std::move(debugName);
                info.shape = getScenarioImageShape(shape, vk::Format(format));
                info.format = vk::Format(format);
                info.targetFormat = info.format;
                info.isInput = false;
                info.mips = 1;
                info.isSampled = (descriptorType == DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                info.isStorage = (descriptorType == DESCRIPTOR_TYPE_STORAGE_IMAGE);
                if (descriptorType == DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                    applyVgfSamplerConfigIfPresent(*resourceTableDecoder, resourceIndex, info);
                }

                addResource(creator.createImage(std::move(info)));
            } break;
            default:
                throw std::runtime_error("Unknown resource type: " + std::to_string(descriptorType) +
                                         " read from VGF file for resource: " + debugName);
            }
        }
    }
    return result;
}

} // namespace mlsdk::scenariorunner
