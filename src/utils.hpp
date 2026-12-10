/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "scenario_runner/types.hpp"

#include "context.hpp"

#include "spirv-tools/libspirv.hpp"
#include "vgf-utils/memory_map.hpp"
#include "vgf-utils/numpy.hpp"
#include "vulkan/vulkan_raii.hpp"
#include <algorithm>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace mlsdk::scenariorunner {

/// Map an input file read-only; throw std::system_error with path context on failure.
MemoryMap mapFile(const std::filesystem::path &filename);

/// Add unsigned integers, rejecting wraparound.
template <typename T> constexpr T checkedAdd(T first, T second) {
    static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>, "checkedAdd requires unsigned integers");
    if (second > std::numeric_limits<T>::max() - first) {
        throw std::overflow_error("Unsigned addition overflows");
    }
    return static_cast<T>(first + second);
}

inline constexpr uint64_t WAIT_FOR_FENCE_TIMEOUT = std::numeric_limits<uint64_t>::max();

/** Data format components (channels) count.
 *
 *  @param[in] format vk::format enum value.
 *
 *  @return number of components.
 *
 */
uint32_t numComponentsFromVkFormat(vk::Format format);

/** Reject value encodings that the tensor runtime cannot size or transfer yet.
 *
 *  @param[in] format vk::Format enum value.
 *  @throws std::runtime_error if runtime support is not implemented.
 */
void rejectUnsupportedMXFPFormats(vk::Format format);

/** Size in bytes of a given vk::format data type.
 *
 *  @param[in] format vk::format enum value.
 *
 *  @return size of the format in bytes.
 *
 */
uint32_t elementSizeFromVkFormat(vk::Format format);

/** Get vk::Format enum element from its string description.
 *
 *  @param[in] format String description of the VkFormat.
 *
 *  @return vk::Format enum element
 *
 */
vk::Format getVkFormatFromString(const std::string &format);

/** Get NumPy dtype from vk::Format description.
 *
 *  @param[in] format vk::Format enum element.
 *
 *  @return NumPy dtype
 *
 */
vgfutils::numpy::DType getDTypeFromVkFormat(vk::Format format);

/** Calculates the total number of elements of a vector that represents a shape.
 *
 * @param[in] shape Vector representing the shape of a tensor.
 *
 * @return Total number of elements from the given shape.
 *
 */
uint64_t totalElementsFromShape(const std::vector<int64_t> &shape);

template <typename Shape> bool isConcreteShape(const Shape &shape) {
    return std::all_of(shape.begin(), shape.end(), [](int64_t dim) { return dim > 0; });
}

std::string formatShape(const std::vector<int64_t> &shape);

/** Find the memory index in a device that fulfills the required
 * properties
 *
 * @param[in] ctx Internal runner context
 * @param[in] memTypeBits Memory type flag bits
 * @param[in] required   Required memory properties
 * @return The index of a matching memory type
 * @throws std::runtime_error if no memory type matches the required properties
 */
uint32_t findMemoryIdx(const Context &ctx, uint32_t memTypeBits, vk::MemoryPropertyFlags required);

/** Throw an error that identifies the shader and preserves its compiler diagnostics.
 *
 * @param[in] shaderName Name of the shader that failed to compile.
 * @param[in] compilerLog Diagnostics returned by the shader compiler.
 */
[[noreturn]] void throwShaderCompilationError(const std::string &shaderName, const std::string &compilerLog);

/** Get lowercase file extension for a given path (including leading dot).
 *
 * @param[in] path Path string to get the extension from
 * @return Lowercased extension or empty string if none
 */
std::string lowercaseExtension(const std::string &path);

/** Consumer function for messages communicated from the SPIRV-Tools library
 *
 *  @param[in] level    Message level
 *  @param[in] position Message position
 *  @param[in] source   Message source
 *  @param[in] message  Message string
 */
void SPIRVMessageConsumer(spv_message_level_t level, const char *source, const spv_position_t &position,
                          const char *message);

/** A naive scope exit runner
 *
 */
template <typename F> class ScopeExit {
  public:
    explicit ScopeExit(const std::function<F> &f) : _f(f) {}
    ~ScopeExit() noexcept { _f(); }
    ScopeExit(const ScopeExit &) = delete;
    ScopeExit &operator=(const ScopeExit &) = delete;
    ScopeExit(ScopeExit &&) = delete;
    ScopeExit &operator=(ScopeExit &&) = delete;

  private:
    std::function<F> _f;
};

} // namespace mlsdk::scenariorunner
