/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "scenario_runner/resource_data.hpp"

#include "guid.hpp"
#include "json_reader.hpp"
#include "resource_desc.hpp"
#include "scenario_desc.hpp"
#include "tensor.hpp"
#include "utils.hpp"

#include "vgf-utils/memory_map.hpp"
#include "vgf-utils/numpy.hpp"
#include "vgf-utils/temp_folder.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

/**
 * @brief Test the JSON parser.
 *
 */

using namespace mlsdk::scenariorunner;
using namespace nlohmann::json_literals;

namespace {
const std::string jsonData =
    R""(
{
    "commands": [
        {
            "dispatch_vgf": {
                "bindings": [
                    {
                        "id": 0,
                        "resource_ref": "InBuffer1",
                        "set": 0
                    }
                ],
                "graph_ref": "graph1"
            }
        },
        {
            "dispatch_compute": {
                "bindings": [
                    {
                        "id": 0,
                        "resource_ref": "InBuffer1",
                        "set": 0
                    },
                    {
                        "id": 1,
                        "resource_ref": "InBuffer2",
                        "set": 0
                    },
                    {
                        "id": 2,
                        "resource_ref": "OutBuffer",
                        "set": 0
                    }
                ],
                "push_data_ref": "RawData",
                "rangeND": [10, 1, 1],
                "shader_ref": "add_shader"
            }
        }
    ],
    "resources": [
        {
            "shader": {
                "build_options": "-DQUANTIZE",
                "entry": "main",
                "specialization_constants": [
                    {
                        "id": 0,
                        "value": 8.0
                    },
                    {
                        "id": 1,
                        "value": 8.0
                    }
                ],
                "src": "./shaders/add_shader.spv",
                "type": "SPIR-V",
                "uid": "matmul_shader"
            }
        },
        {
            "buffer": {
                "shader_access": "readonly",
                "size": 0,
                "src": "./shader_data/inbuffer1.npy",
                "uid": "InBuffer1"
            }
        },
        {
            "buffer": {
                "shader_access": "readonly",
                "size": 0,
                "src": "./shader_data/inbuffer2.npy",
                "uid": "InBuffer2"
            }
        },
        {
            "buffer": {
                "dst": "./shader_data/outbuffer.npy",
                "shader_access": "readwrite",
                "size": 0,
                "uid": "OutBuffer"
            }
        },
        {
            "raw_data": {
                "src": "./graph_data/rawdata.npy",
                "uid": "RawData"
            }
        },
        {
            "graph": {
                "push_constants_size": 10,
                "shader_substitutions": [
                    {
                        "shader_ref": "prep_shader",
                        "target": "tfl_custom_pre_node"
                    },
                    {
                        "shader_ref": "post_shader",
                        "target": "tfl_custom_post_node"
                    }
                ],
                "specialization_constants": [
                    {
                        "specialization_constants": [
                            {
                                "id": 0,
                                "value": 8.0
                            },
                            {   "id": 1,
                                "value": 8.0
                            }
                        ],
                        "shader_target": "add_shader"
                    }
                ],
                "src": "./graphs/graph1.vgf",
                "uid": "graph1"
            }
        },
        {
            "tensor": {
                "src": "./graph_data/intensor1.npy",
                "dims": [1, 4, 8, 16],
                "format": "VK_FORMAT_R8_SINT",
                "shader_access": "readonly",
                "uid": "InTensor1"
            }
        },
        {
            "image": {
                "border_address_mode": "CLAMP_EDGE",
                "border_color": "INT_TRANSPARENT_BLACK",
                "dims": [
                    256,
                    256
                ],
                "dst": "",
                "format": "VK_FORMAT_R8G8B8A8_SRGB",
                "mag_filter": "LINEAR",
                "min_filter": "LINEAR",
                "mip_filter": "LINEAR",
                "mips": false,
                "shader_access": "readonly",
                "src": "./color.dds",
                "uid": "InputColorBuffer0"
            }
        },
        {
            "image": {
                "border_address_mode": "CLAMP_BORDER",
                "border_color": "FLOAT_CUSTOM_EXT",
                "custom_border_color": [
                    1,
                    2,
                    3,
                    4
                ],
                "dims": [
                    256,
                    256
                ],
                "dst": "",
                "format": "VK_FORMAT_R8G8B8A8_SRGB",
                "mag_filter": "LINEAR",
                "min_filter": "LINEAR",
                "mip_filter": "LINEAR",
                "mips": false,
                "shader_access": "readonly",
                "src": "./color.dds",
                "uid": "InputColorBuffer1"
            }
        },
        {
            "image": {
                "border_address_mode": "CLAMP_BORDER",
                "border_color": "INT_CUSTOM_EXT",
                "custom_border_color": [
                    5,
                    6,
                    7,
                    8
                ],
                "dims": [
                    256,
                    256
                ],
                "dst": "",
                "format": "VK_FORMAT_R8G8B8A8_SRGB",
                "mag_filter": "LINEAR",
                "min_filter": "LINEAR",
                "mip_filter": "LINEAR",
                "mips": false,
                "shader_access": "readonly",
                "src": "./color.dds",
                "uid": "InputColorBuffer2"
            }
        }
    ]
}
)"";

// Helper utility to parse a json object.
template <typename T> T MakeFromJSON(const json &j) {
    T obj;
    from_json(j, obj);
    return obj;
}

// Helper utility to create an object from a json string.
template <typename T> T MakeFromJSON(const std::string &s) {
    const auto j = json::parse(s);
    return MakeFromJSON<T>(j);
}

std::string ReplaceAll(std::string input, std::string_view placeholder, std::string_view replacement) {
    std::string::size_type pos = 0;
    while ((pos = input.find(placeholder.data(), pos, placeholder.size())) != std::string::npos) {
        input.replace(pos, placeholder.size(), replacement.data(), replacement.size());
        pos += replacement.size();
    }
    return input;
}

} // namespace

TEST(JsonParser, FrameBoundaryInvalidResourcesType) {
    const std::string jsonScenario =
        R""(
    {
        "commands": [
            {
                "frame_boundary": {
                    "resources": {}
                }
            }
        ],
        "resources": []
    }
    )"";

    ASSERT_THROW(ScenarioSpec{jsonScenario}, nlohmann::json::type_error);
}

TEST(JsonParser, DispatchComputeInvalidShaderRefType) {
    const auto jsonInput =
        R"(
    {
        "bindings": [],
        "rangeND": [1, 1, 1],
        "shader_ref": 123
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchComputeDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, DispatchComputeInvalidPushDataRefType) {
    const auto jsonInput =
        R"(
    {
        "bindings": [],
        "rangeND": [1, 1, 1],
        "shader_ref": "shader",
        "push_data_ref": 5
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchComputeDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, DispatchVgfInvalidGraphRefType) {
    const auto jsonInput =
        R"(
    {
        "bindings": [],
        "graph_ref": 10
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchVgfDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, DispatchVgfPushConstantsInvalidType) {
    const auto jsonInput =
        R"(
    {
        "bindings": [],
        "graph_ref": "graph1",
        "push_constants": {}
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchVgfDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, VgfInvalidSpecializationConstantsMapType) {
    const auto jsonInput =
        R"(
    {
        "uid": "g",
        "src": "./graphs/g.vgf",
        "specialization_constants_map": 5
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<VgfDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, DispatchOpticalFlowMeanFlowHintAcceptsLessThanMaxDimension) {
    const std::string jsonInput =
        R""(
    {
        "width": 8,
        "height": 8,
        "grid_size": "4x4",
        "mean_flow_l1_norm_hint": 7,
        "bindings": {
            "search_image": {
                "id": 0,
                "set": 0,
                "resource_ref": "input_search"
            },
            "template_image": {
                "id": 1,
                "set": 0,
                "resource_ref": "input_template"
            },
            "output_image": {
                "id": 2,
                "set": 0,
                "resource_ref": "output_flow"
            }
        }
    }
    )"";

    const auto cmd = MakeFromJSON<DispatchOpticalFlowDesc>(jsonInput);
    ASSERT_EQ(cmd.meanFlowL1NormHint, 7u);
}

TEST(JsonParser, DispatchOpticalFlowMeanFlowHintRejectsMaxDimension) {
    const std::string jsonInput =
        R""(
    {
        "width": 8,
        "height": 8,
        "grid_size": "4x4",
        "mean_flow_l1_norm_hint": 8,
        "bindings": {
            "search_image": {
                "id": 0,
                "set": 0,
                "resource_ref": "input_search"
            },
            "template_image": {
                "id": 1,
                "set": 0,
                "resource_ref": "input_template"
            },
            "output_image": {
                "id": 2,
                "set": 0,
                "resource_ref": "output_flow"
            }
        }
    }
    )"";

    ASSERT_THROW(MakeFromJSON<DispatchOpticalFlowDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, DispatchOpticalFlowRejectsIntegerGridSize) {
    const std::string jsonInput =
        R""(
    {
        "width": 8,
        "height": 8,
        "grid_size": 2,
        "bindings": {
            "search_image": {
                "id": 0,
                "set": 0,
                "resource_ref": "input_search"
            },
            "template_image": {
                "id": 1,
                "set": 0,
                "resource_ref": "input_template"
            },
            "output_image": {
                "id": 2,
                "set": 0,
                "resource_ref": "output_flow"
            }
        }
    }
    )"";

    ASSERT_THROW(MakeFromJSON<DispatchOpticalFlowDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, DispatchOpticalFlowRejectsIntegerPerformanceLevel) {
    const std::string jsonInput =
        R""(
    {
        "width": 8,
        "height": 8,
        "grid_size": "4x4",
        "performance_level": 2,
        "bindings": {
            "search_image": {
                "id": 0,
                "set": 0,
                "resource_ref": "input_search"
            },
            "template_image": {
                "id": 1,
                "set": 0,
                "resource_ref": "input_template"
            },
            "output_image": {
                "id": 2,
                "set": 0,
                "resource_ref": "output_flow"
            }
        }
    }
    )"";

    ASSERT_THROW(MakeFromJSON<DispatchOpticalFlowDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, DispatchOpticalFlowRejectsIntegerExecutionFlag) {
    const std::string jsonInput =
        R""(
    {
        "width": 8,
        "height": 8,
        "grid_size": "4x4",
        "execution_flags": [2],
        "bindings": {
            "search_image": {
                "id": 0,
                "set": 0,
                "resource_ref": "input_search"
            },
            "template_image": {
                "id": 1,
                "set": 0,
                "resource_ref": "input_template"
            },
            "output_image": {
                "id": 2,
                "set": 0,
                "resource_ref": "output_flow"
            }
        }
    }
    )"";

    ASSERT_THROW(MakeFromJSON<DispatchOpticalFlowDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, DispatchOpticalFlowAcceptsSearchImageLod) {
    const std::string jsonInput =
        R""(
    {
        "width": 64,
        "height": 64,
        "grid_size": "4x4",
        "bindings": {
            "search_image": {
                "id": 0,
                "set": 0,
                "resource_ref": "input_search",
                "lod": 1
            },
            "template_image": {
                "id": 1,
                "set": 0,
                "resource_ref": "input_template"
            },
            "output_image": {
                "id": 2,
                "set": 0,
                "resource_ref": "output_flow"
            }
        }
    }
    )"";

    const auto cmd = MakeFromJSON<DispatchOpticalFlowDesc>(jsonInput);
    ASSERT_TRUE(cmd.searchImage.lod.has_value());
    ASSERT_EQ(cmd.searchImage.lod.value(), 1);
}

// Test the JSON parser:
// 1. Deserialize a JSON test case
// 2. Validate the number of commands and resources
TEST(JsonParser, DeSerialization) {
    ScenarioSpec spec{jsonData};

    ASSERT_TRUE(spec.commands.size() == 2);
    ASSERT_TRUE(spec.resources.size() == 10);
}

using namespace mlsdk::scenariorunner;

TEST(JsonParser, Empty) {
    ASSERT_NO_THROW(ScenarioSpec("{ \"resources\": [], \"commands\": [] }"));

    ASSERT_THROW(ScenarioSpec(""), nlohmann::json::parse_error);
}

TEST(JsonParser, NoCommands) {
    const std::string jsonInput =
        R""(
    {
    "resources": [
        {
        "buffer": {
                "shader_access": "readonly",
                "size": 0,
                "src": "./shader_data/inbuffer1.npy",
                "uid": "InBuffer1"
            }
        }
    ]
    }
    )"";

    ASSERT_THROW(ScenarioSpec{jsonInput}, nlohmann::json::out_of_range);
}

TEST(JsonParser, NoResources) {
    const std::string jsonInput =
        R""(
    {
    "commands": [
        {
            "dispatch_vgf": {
                "bindings": [
                    {
                        "id": 0,
                        "resource_ref": "InBuffer1",
                        "set": 0
                    }
                ],
                "graph_ref": "graph1"
            }
        }
    ]
    }
    )"";

    ASSERT_THROW(ScenarioSpec{jsonInput}, nlohmann::json::out_of_range);
}

TEST(JsonParser, UnknownResource) {
    const std::string jsonInput =
        R""(
    {
    "resources": [
            {
        "unknown resource": {
                "shader_access": "readonly",
                "size": 0,
                "src": "./shader_data/inbuffer1.npy",
                "uid": "InBuffer1"
            }
        }
    ],
    "commands": []
    }
    )"";

    ASSERT_THROW(ScenarioSpec{jsonInput}, std::runtime_error); // "Unknown Resource type"
}

TEST(JsonParser, UnknownCommand) {
    const std::string jsonInput =
        R""(
    {
    "commands": [
            {
        "unknown command": {
                "bindings": [
                    {
                        "id": 0,
                        "resource_ref": "InBuffer1",
                        "set": 0
                    }
                ],
                "graph_ref": "graph1"
            }
        }
    ],
    "resources": []
    }
    )"";

    ASSERT_THROW(ScenarioSpec{jsonInput}, std::runtime_error); // "Unknown Command type"
}

TEST(JsonParser, Resources) {
    const std::string jsonInputTemplate =
        R""(
    {
    "resources": [
        {RESOURCE}
    ],
    "commands": []
    }
    )"";
    constexpr std::string_view resourceRegex = "{RESOURCE}";

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
        "buffer": {
                "shader_access": "readonly",
                "size": 0,
                "src": "./shader_data/inbuffer1.npy",
                "uid": "InBuffer1"
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::Buffer);
        const auto &buffer = reinterpret_cast<const std::unique_ptr<BufferDesc> &>(resource);
        ASSERT_TRUE(buffer->size == 0);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
        "image": {
            "uid": "string",
            "dims": [1, 2, 3],
            "mips": 1,
            "format": "VkFormat enum",
            "shader_access": "readonly"

            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::Image);
        const auto &resourcePtr = reinterpret_cast<const std::unique_ptr<ImageDesc> &>(resource);
        ASSERT_TRUE(resourcePtr->dims.size() == 3);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
            "tensor": {
                "shader_access": "readonly",
                "dims": [1, 16, 16, 16],
                "format": "VK_FORMAT_R8_SINT",
                "uid": "input-0"
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::Tensor);
        const auto &resourcePtr = reinterpret_cast<const std::unique_ptr<TensorDesc> &>(resource);
        ASSERT_TRUE(resourcePtr->dims.size() == 4);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
            "raw_data": {
                "uid": "string",
                "src": "path"
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::RawData);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
            "shader": {
                "uid": "string",
                "src": "path",
                "type": "SPIR-V",
                "entry": "main"
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::Shader);
        const auto &resourcePtr = reinterpret_cast<const std::unique_ptr<ShaderDesc> &>(resource);
        ASSERT_TRUE(resourcePtr->shaderType == ShaderType::SPIR_V);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
            "graph": {
                "uid": "my_network",
                "src": "path"
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::Vgf);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
            "memory_barrier": {
                "uid": "string",
                "src_access": "memory_read",
                "dst_access": "memory_write",
                "src_stage": ["graph"],
                "dst_stage": ["all"]
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::MemoryBarrier);
        const auto &resourcePtr = reinterpret_cast<const std::unique_ptr<MemoryBarrierDesc> &>(resource);
        ASSERT_TRUE(resourcePtr->srcAccess == MemoryAccess::MemoryRead);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
            "buffer_barrier": {
                "uid": "string",
                "src_access": "memory_read",
                "dst_access": "memory_write",
                "src_stage": ["graph"],
                "dst_stage": ["all"],
                "buffer_resource": "string",
                "offset": 1,
                "size": 1
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::BufferBarrier);
        const auto &resourcePtr = reinterpret_cast<const std::unique_ptr<BufferBarrierDesc> &>(resource);
        ASSERT_TRUE(resourcePtr->offset == 1);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
            "image_barrier": {
                "uid": "string",
                "src_access": "memory_read",
                "dst_access": "memory_write",
                "src_stage": ["graph"],
                "dst_stage": ["all"],
                "old_layout": "general",
                "new_layout": "undefined",
                "image_resource": "string",
                "image_range": {
                    "subresource_range": {
                        "base_mip_level": 0
                    }
                }
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::ImageBarrier);
        const auto &resourcePtr = reinterpret_cast<const std::unique_ptr<ImageBarrierDesc> &>(resource);
        ASSERT_TRUE(resourcePtr->oldLayout == ImageLayout::General);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, resourceRegex,
                               R""(
        {
            "tensor_barrier": {
                "uid": "string",
                "src_access": "memory_read",
                "dst_access": "memory_write",
                "src_stage": ["graph"],
                "dst_stage": ["all"],
                "tensor_resource": "string"
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &resource = scenarioSpec.resources.at(0);
        ASSERT_TRUE(resource->resourceType == ResourceType::TensorBarrier);
        const auto &resourcePtr = reinterpret_cast<const std::unique_ptr<TensorBarrierDesc> &>(resource);
        ASSERT_TRUE(resourcePtr->tensorResource == "string");
    }
}

TEST(JsonParser, Commands) {
    const std::string jsonInputTemplate =
        R""(
    {
    "commands": [
        {COMMAND}
    ],
    "resources": []
    }
    )"";
    constexpr std::string_view commandRegex = "{COMMAND}";

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, commandRegex,
                               R""(
        {
            "dispatch_vgf": {
                "bindings": [
                    {
                        "id": 0,
                        "resource_ref": "InBuffer1",
                        "set": 0
                    }
                ],
                "graph_ref": "graph1",
                "push_constants": [
                    {
                        "push_data_ref": "RawData1",
                        "shader_target": "Shader1"
                    }
                ]
            }
        }

        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &command = scenarioSpec.commands.at(0);
        ASSERT_TRUE(command->commandType == CommandType::DispatchVgf);
        const auto &commandPtr = reinterpret_cast<const std::unique_ptr<DispatchVgfDesc> &>(command);

        const auto &binding = commandPtr->bindings.at(0);
        ASSERT_TRUE(binding.id == 0);

        const auto &pushConstant = commandPtr->pushConstants.at(0);
        ASSERT_TRUE(pushConstant.pushDataRef == Guid("RawData1"));
        ASSERT_TRUE(pushConstant.shaderTarget == "Shader1");
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, commandRegex,
                               R""(
        {
            "dispatch_compute": {
                "shader_ref": "Shader",
                "push_data_ref": "RawData",
                   "bindings": [
                    {
                        "id": 0,
                        "resource_ref": "InBuffer1",
                        "set": 0
                    },
                    {
                        "id": 1,
                        "resource_ref": "InBuffer2",
                        "set": 0
                    },
                    {
                        "id": 2,
                        "resource_ref": "OutBuffer",
                        "set": 0
                    },
                    {
                        "id": 3,
                        "resource_ref": "InImage",
                        "set": 0,
                        "descriptor_type": "VK_DESCRIPTOR_TYPE_AUTO"
                    },
                    {
                        "id": 4,
                        "resource_ref": "OutImage",
                        "set": 0,
                        "descriptor_type": "VK_DESCRIPTOR_TYPE_STORAGE_IMAGE"
                    }
                ],
                "push_data_ref": "RawData",
                "rangeND": [10, 1, 1],
                "implicit_barrier": false

            }
        }

        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &command = scenarioSpec.commands.at(0);
        ASSERT_TRUE(command->commandType == CommandType::DispatchCompute);
        const auto &commandPtr = reinterpret_cast<const std::unique_ptr<DispatchComputeDesc> &>(command);

        const auto &binding1 = commandPtr->bindings.at(1);
        ASSERT_TRUE(binding1.id == 1);
        ASSERT_TRUE(binding1.resourceRef == Guid("InBuffer2"));
        ASSERT_TRUE(binding1.descriptorType == DescriptorType::Auto);

        const auto &binding2 = commandPtr->bindings.at(2);
        ASSERT_TRUE(binding2.id == 2);
        ASSERT_TRUE(binding2.resourceRef == Guid("OutBuffer"));
        ASSERT_TRUE(binding2.descriptorType == DescriptorType::Auto);

        const auto &binding3 = commandPtr->bindings.at(3);
        ASSERT_TRUE(binding3.id == 3);
        ASSERT_TRUE(binding3.resourceRef == Guid("InImage"));
        ASSERT_TRUE(binding3.descriptorType == DescriptorType::Auto);

        const auto &binding4 = commandPtr->bindings.at(4);
        ASSERT_TRUE(binding4.id == 4);
        ASSERT_TRUE(binding4.resourceRef == Guid("OutImage"));
        ASSERT_TRUE(binding4.descriptorType == DescriptorType::StorageImage);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, commandRegex,
                               R""(
        {
            "pipeline_barrier": {
                "image_barrier_refs": ["string"],
                "memory_barrier_refs": ["string", "string"],
                "buffer_barrier_refs": ["string"],
                "tensor_barrier_refs": ["string"]
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &command = scenarioSpec.commands.at(0);
        ASSERT_TRUE(command->commandType == CommandType::PipelineBarrier);
        const auto &commandPtr = reinterpret_cast<const std::unique_ptr<PipelineBarrierDesc> &>(command);

        ASSERT_TRUE(commandPtr->imageBarriersRef.size() == 1);
        ASSERT_TRUE(commandPtr->memoryBarriersRef.size() == 2);
        ASSERT_TRUE(commandPtr->bufferBarriersRef.size() == 1);
        ASSERT_TRUE(commandPtr->tensorBarriersRef.size() == 1);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, commandRegex,
                               R""(
        {
            "frame_boundary": {
                "resources": ["string"]
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &command = scenarioSpec.commands.at(0);
        ASSERT_TRUE(command->commandType == CommandType::FrameBoundary);
        const auto &commandPtr = reinterpret_cast<const std::unique_ptr<FrameBoundaryDesc> &>(command);

        ASSERT_TRUE(commandPtr->resources.size() == 1);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, commandRegex,
                               R""(
        {
            "frame_boundary": {
                "resources": ["string"]
            }
        }
        )"");

        ScenarioSpec scenarioSpec{jsonInput};
        const auto &command = scenarioSpec.commands.at(0);
        ASSERT_TRUE(command->commandType == CommandType::FrameBoundary);
        const auto &commandPtr = reinterpret_cast<const std::unique_ptr<FrameBoundaryDesc> &>(command);

        ASSERT_TRUE(commandPtr->resources.size() == 1);
    }
}
TEST(JsonParser, CommandKeywordAliases) {
    const auto *const legacyJson = R"(
    {
        "commands": [
            { "dispatch_graph": { "bindings": [], "graph_ref": "graph" } },
            { "dispatch_spirv_graph": { "bindings": [], "graph_ref": "shader" } },
            { "dispatch_barrier": {
                "image_barrier_refs": [], "tensor_barrier_refs": [],
                "buffer_barrier_refs": [], "memory_barrier_refs": []
            } },
            { "mark_boundary": { "resources": [] } }
        ],
        "resources": []
    })";
    ScenarioSpec legacySpec{legacyJson};

    ASSERT_EQ(legacySpec.commands.size(), 4);
    EXPECT_EQ(legacySpec.commands[0]->commandType, CommandType::DispatchVgf);
    EXPECT_EQ(legacySpec.commands[1]->commandType, CommandType::DispatchDataGraph);
    EXPECT_EQ(legacySpec.commands[2]->commandType, CommandType::PipelineBarrier);
    EXPECT_EQ(legacySpec.commands[3]->commandType, CommandType::FrameBoundary);

    const auto *const canonicalJson = R"(
    {
        "commands": [
            { "dispatch_vgf": { "bindings": [], "graph_ref": "graph" } },
            { "dispatch_data_graph": { "bindings": [], "graph_ref": "shader" } },
            { "pipeline_barrier": {
                "image_barrier_refs": [], "tensor_barrier_refs": [],
                "buffer_barrier_refs": [], "memory_barrier_refs": []
            } },
            { "frame_boundary": { "resources": [] } }
        ],
        "resources": []
    })";
    ScenarioSpec canonicalSpec{canonicalJson};

    ASSERT_EQ(canonicalSpec.commands.size(), 4);
    EXPECT_EQ(canonicalSpec.commands[0]->commandType, CommandType::DispatchVgf);
    EXPECT_EQ(canonicalSpec.commands[1]->commandType, CommandType::DispatchDataGraph);
    EXPECT_EQ(canonicalSpec.commands[2]->commandType, CommandType::PipelineBarrier);
    EXPECT_EQ(canonicalSpec.commands[3]->commandType, CommandType::FrameBoundary);

    EXPECT_THROW(ScenarioSpec(R"(
        {
            "commands": [{
                "pipeline_barrier": {},
                "dispatch_barrier": {}
            }],
            "resources": []
        })"),
                 std::runtime_error);
}

TEST(JsonParser, DispatchVgf) {
    const auto jsonInput =
        R"(
    {
        "bindings": [
            {
                "id": 0,
                "resource_ref": "InBuffer1",
                "set": 3
            }
        ],
        "graph_ref": "graph1"
    }
    )"_json;

    auto desc = MakeFromJSON<DispatchVgfDesc>(jsonInput);

    ASSERT_TRUE(desc.vgfRef.isValid());

    ASSERT_TRUE(desc.bindings.size() == 1);
    ASSERT_TRUE(desc.bindings[0].id == 0);
    ASSERT_TRUE(desc.bindings[0].set == 3);
    ASSERT_TRUE(desc.bindings[0].resourceRef.isValid());
}

TEST(JsonParser, DispatchVgfDataGraphBinaries) {
    const auto jsonInput = R"(
    {
        "bindings": [],
        "graph_ref": "graph",
        "data_graph_binaries": [
            {
                "segment_id": 0,
                "binary_ref": "shared_binary"
            },
            {
                "segment_id": 2,
                "binary_ref": "shared_binary",
                "pipeline_identifier": [17, 34],
                "use_application_storage": true
            },
            {
                "segment_id": 4,
                "binary_ref": "other_binary"
            }
        ]
    }
    )"_json;
    const auto desc = MakeFromJSON<DispatchVgfDesc>(jsonInput);

    ASSERT_EQ(desc.dataGraphBinaries.size(), 3);
    EXPECT_EQ(desc.dataGraphBinaries.at(0).binaryRef, Guid("shared_binary"));
    EXPECT_FALSE(desc.dataGraphBinaries.at(0).pipelineIdentifier.has_value());
    EXPECT_EQ(desc.dataGraphBinaries.at(2).binaryRef, Guid("shared_binary"));
    EXPECT_EQ(desc.dataGraphBinaries.at(2).pipelineIdentifier, (std::vector<uint8_t>{17, 34}));
    EXPECT_TRUE(desc.dataGraphBinaries.at(2).useApplicationStorage);
    EXPECT_EQ(desc.dataGraphBinaries.at(4).binaryRef, Guid("other_binary"));
}

TEST(JsonParser, DispatchVgfRejectsDuplicateBinarySegmentIds) {
    const auto jsonInput = R"(
    {
        "bindings": [],
        "graph_ref": "graph",
        "data_graph_binaries": [
            {"segment_id": 0, "binary_ref": "first"},
            {"segment_id": 0, "binary_ref": "second"}
        ]
    }
    )"_json;
    EXPECT_THROW(MakeFromJSON<DispatchVgfDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, DispatchVgfAcceptsEmptyDataGraphBinaries) {
    const auto jsonInput = R"(
    {
        "bindings": [],
        "graph_ref": "graph",
        "data_graph_binaries": []
    }
    )"_json;
    const auto desc = MakeFromJSON<DispatchVgfDesc>(jsonInput);
    EXPECT_TRUE(desc.dataGraphBinaries.empty());
}

TEST(JsonParser, DispatchDataGraphBinary) {
    const std::string jsonInput =
        R""(
    {
        "commands": [
            {
                "dispatch_data_graph_binary": {
                    "bindings": [],
                    "binary_ref": "binary1"
                }
            }
        ],
        "resources": [
            {"raw_data": {"uid": "binary1", "src": "model.dgb"}}
        ]
    }
    )"";

    ScenarioSpec scenarioSpec{jsonInput};
    const auto &command = scenarioSpec.commands.at(0);
    ASSERT_EQ(command->commandType, CommandType::DispatchDataGraphBinary);
    const auto &desc = static_cast<const DispatchDataGraphBinaryDesc &>(*command);
    ASSERT_EQ(desc.binaryData.binaryRef, Guid("binary1"));
    ASSERT_FALSE(desc.binaryData.useApplicationStorage);
    ASSERT_EQ(scenarioSpec.resources.at(0)->resourceType, ResourceType::RawData);
    ASSERT_EQ(std::filesystem::path(scenarioSpec.resources.at(0)->getSource().value()).filename(), "model.dgb");
}

TEST(JsonParser, DipatchCompute) {

    const auto jsonInput =
        R"(
    {
        "bindings": [
            {
                "id": 0,
                "resource_ref": "InBuffer1",
                "set": 0
            },
            {
                "id": 1,
                "resource_ref": "InBuffer2",
                "set": 0
            },
            {
                "id": 2,
                "resource_ref": "OutBuffer",
                "set": 0
            }
        ],
        "push_data_ref": "RawData",
        "rangeND": [10, 1, 1],
        "shader_ref": "add_shader"
    }
    )"_json;

    auto desc = MakeFromJSON<DispatchComputeDesc>(jsonInput);

    ASSERT_TRUE(desc.shaderRef == Guid("add_shader"));

    ASSERT_TRUE(desc.bindings.size() == 3);
    ASSERT_TRUE(desc.bindings[2].id == 2);
    ASSERT_TRUE(desc.bindings[2].set == 0);
    ASSERT_TRUE(desc.bindings[2].resourceRef == Guid("OutBuffer"));

    ASSERT_TRUE(desc.rangeND.size() == 3);
    ASSERT_TRUE(desc.rangeND[0] == 10);
    ASSERT_TRUE(desc.rangeND[1] == 1);
    ASSERT_TRUE(desc.rangeND[2] == 1);

    ASSERT_TRUE(desc.pushDataRef.has_value());
    ASSERT_TRUE(desc.pushDataRef.value() == Guid("RawData"));
}

TEST(JsonParser, DispatchDataGraph) {
    const auto jsonInput =
        R"(
    {
        "bindings": [
            {
                "id": 0,
                "resource_ref": "InputTensor",
                "set": 0
            },
            {
                "id": 1,
                "resource_ref": "OutputTensor",
                "set": 0
            }
        ],
        "graph_ref": "graph1"
    }
    )"_json;

    auto desc = MakeFromJSON<DispatchDataGraphDesc>(jsonInput);

    ASSERT_TRUE(desc.dataGraphRef.isValid());

    ASSERT_TRUE(desc.bindings.size() == 2);
    ASSERT_TRUE(desc.bindings[0].id == 0);
    ASSERT_TRUE(desc.bindings[0].set == 0);
    ASSERT_TRUE(desc.bindings[0].resourceRef.isValid());

    ASSERT_TRUE(desc.bindings[1].id == 1);
    ASSERT_TRUE(desc.bindings[1].set == 0);
    ASSERT_TRUE(desc.bindings[1].resourceRef.isValid());
}

TEST(JsonParser, DispatchDataGraphBinaryOptions) {
    const auto jsonInput = R"({"bindings": [], "binary_ref": "binary1", "pipeline_identifier": [0, 255],
                              "use_application_storage": true})"_json;
    const auto desc = MakeFromJSON<DispatchDataGraphBinaryDesc>(jsonInput);

    EXPECT_EQ(desc.binaryData.binaryRef, Guid("binary1"));
    EXPECT_EQ(desc.binaryData.pipelineIdentifier, (std::vector<uint8_t>{0, 255}));
    EXPECT_TRUE(desc.binaryData.useApplicationStorage);
}

TEST(JsonParser, DispatchDataGraphBinaryRejectsEmptyReference) {
    const auto jsonInput = R"({"bindings": [], "binary_ref": ""})"_json;
    EXPECT_THROW(MakeFromJSON<DispatchDataGraphBinaryDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, DispatchDataGraphBinaryRejectsInvalidIdentifierByte) {
    const auto jsonInput = R"({"bindings": [], "binary_ref": "binary1", "pipeline_identifier": [256]})"_json;
    EXPECT_THROW(MakeFromJSON<DispatchDataGraphBinaryDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, DispatchDataGraphInvalidGraphRefType) {
    const auto jsonInput =
        R"(
    {
        "bindings": [],
        "graph_ref": 1
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchDataGraphDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, DispatchDataGraphMissingBindings) {
    const auto jsonInput =
        R"(
    {
        "graph_ref": "graph1"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchDataGraphDesc>(jsonInput), nlohmann::json::out_of_range);
}

TEST(JsonParser, DispatchDataGraphGraphConstantsInvalidType) {
    const auto jsonInput =
        R"(
    {
        "bindings": [],
        "graph_ref": "graph1",
        "graph_constants": "const0"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchDataGraphDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, DispatchDataGraphGraphConstantsItemsInvalidType) {
    const auto jsonInput =
        R"(
    {
        "bindings": [],
        "graph_ref": "graph1",
        "graph_constants": [1]
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchDataGraphDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, BufferResource) {
    {
        const auto jsonInput =
            R"(
        {
            "shader_access": "readonly",
            "size": 48,
            "src": "./shader_data/inbuffer2.npy",
            "uid": "InBuffer2"
        }
        )"_json;

        auto desc = MakeFromJSON<BufferDesc>(jsonInput);

        ASSERT_TRUE(desc.guid == Guid("InBuffer2"));
        ASSERT_TRUE(desc.size == 48);
        ASSERT_TRUE(desc.shaderAccess == ShaderAccessType::ReadOnly);
        ASSERT_TRUE(desc.src.has_value() == true);
        ASSERT_TRUE(desc.src.value() == "./shader_data/inbuffer2.npy");
        ASSERT_TRUE(desc.dst.has_value() == false);
    }

    {
        const auto jsonInput =
            R"(
        {
            "shader_access": "writeonly",
            "size": 52,
            "dst": "./shader_data/outbuffer.npy",
            "uid": "OutBuffer"
        }
        )"_json;

        auto desc = MakeFromJSON<BufferDesc>(jsonInput);

        ASSERT_TRUE(desc.guid == Guid("OutBuffer"));
        ASSERT_TRUE(desc.size == 52);
        ASSERT_TRUE(desc.shaderAccess == ShaderAccessType::WriteOnly);
        ASSERT_TRUE(desc.dst.has_value() == true);
        ASSERT_TRUE(desc.dst.value() == "./shader_data/outbuffer.npy");
        ASSERT_TRUE(desc.src.has_value() == false);
    }

    {
        const auto jsonInput =
            R"(
        {
            "shader_access": "readwrite",
            "size": 16,
            "uid": "InOutBuffer"
        }
        )"_json;

        auto desc = MakeFromJSON<BufferDesc>(jsonInput);

        ASSERT_TRUE(desc.guid == Guid("InOutBuffer"));
        ASSERT_TRUE(desc.size == 16);
        ASSERT_TRUE(desc.shaderAccess == ShaderAccessType::ReadWrite);
        ASSERT_TRUE(desc.dst.has_value() == false);
        ASSERT_TRUE(desc.src.has_value() == false);
    }

    {
        const auto jsonInput =
            R"(
        {
            "shader_access": "something not recognised",
            "size": 16,
            "uid": "InOutBuffer"
        }
        )"_json;

        ASSERT_THROW(MakeFromJSON<BufferDesc>(jsonInput), std::runtime_error); // "Unknown shader_access value"
    }
}

TEST(JsonParser, ShaderResource) {

    const auto jsonInput =
        R"(
    {
        "build_options": "-DQUANTIZE",
        "entry": "main",
        "specialization_constants": [
            {
                "id": 0,
                "value": 8.0
            },
            {
                "id": 1,
                "value": 12.0
            }
        ],
        "src": "./shaders/add_shader.spv",
        "type": "SPIR-V",
        "uid": "matmul_shader"
    }
    )"_json;

    auto desc = MakeFromJSON<ShaderDesc>(jsonInput);

    ASSERT_TRUE(desc.guid == Guid("matmul_shader"));
    ASSERT_TRUE(desc.src == "./shaders/add_shader.spv");
    ASSERT_TRUE(desc.entry == "main");
    ASSERT_TRUE(desc.shaderType == ShaderType::SPIR_V);
    ASSERT_TRUE(desc.pushConstantsSize == 0);
    ASSERT_TRUE(desc.specializationConstants.size() == 2);
    ASSERT_TRUE(desc.specializationConstants[0].id == 0);
    ASSERT_TRUE(desc.specializationConstants[0].value.f == 8.0f);
    ASSERT_TRUE(desc.specializationConstants[1].id == 1);
    ASSERT_TRUE(desc.specializationConstants[1].value.f == 12.0f);
    ASSERT_TRUE(desc.buildOpts == "-DQUANTIZE");
}

TEST(JsonParser, RawDataResource) {

    const auto jsonInput =
        R"(
    {
        "src": "./graph_data/rawdata.npy",
        "uid": "RawData"
    }
    )"_json;

    auto desc = MakeFromJSON<RawDataDesc>(jsonInput);

    ASSERT_TRUE(desc.guid == Guid("RawData"));
    ASSERT_TRUE(desc.src == "./graph_data/rawdata.npy");
}

TEST(JsonParser, GraphConstantResource) {
    const auto jsonInput =
        R"(
    {
        "uid": "weights0",
        "dims": [16,2,2,2,2,16],
        "format": "VK_FORMAT_R8_SINT",
        "src": "graph_constant.npy"
    }
    )"_json;

    auto desc = MakeFromJSON<GraphConstantDesc>(jsonInput);

    ASSERT_TRUE(desc.guid == Guid("weights0"));
    ASSERT_TRUE(desc.guid == Guid("weights0"));
    ASSERT_TRUE(desc.dims.size() == 6);

    ASSERT_TRUE(desc.dims[0] == 16);
    ASSERT_TRUE(desc.dims[1] == 2);
    ASSERT_TRUE(desc.dims[2] == 2);
    ASSERT_TRUE(desc.dims[3] == 2);
    ASSERT_TRUE(desc.dims[4] == 2);
    ASSERT_TRUE(desc.dims[5] == 16);

    ASSERT_TRUE(desc.src.has_value());
    ASSERT_TRUE(desc.src.value() == "graph_constant.npy");

    ASSERT_TRUE(desc.format == "VK_FORMAT_R8_SINT");
}

TEST(JsonParser, TensorResource) {

    const auto jsonInput =
        R"(
    {
        "src": "./graph_data/intensor1.npy",
        "dims": [1, 4, 8, 16],
        "format": "VK_FORMAT_R8_SINT",
        "shader_access": "readonly",
        "uid": "InTensor1",
        "tiling": "OPTIMAL"
    }
    )"_json;

    auto desc = MakeFromJSON<TensorDesc>(jsonInput);

    ASSERT_TRUE(desc.guid == Guid("InTensor1"));
    ASSERT_TRUE(desc.src.has_value());
    ASSERT_TRUE(desc.src.value() == "./graph_data/intensor1.npy");
    ASSERT_TRUE(desc.dims.size() == 4);
    ASSERT_TRUE(desc.dims[0] == 1);
    ASSERT_TRUE(desc.dims[1] == 4);
    ASSERT_TRUE(desc.dims[2] == 8);
    ASSERT_TRUE(desc.dims[3] == 16);
    ASSERT_TRUE(desc.format == "VK_FORMAT_R8_SINT");
    ASSERT_TRUE(desc.shaderAccess == ShaderAccessType::ReadOnly);
    ASSERT_TRUE(desc.tiling.has_value());
    ASSERT_TRUE(desc.tiling.value() == Tiling::Optimal);
}

TEST(JsonParser, TensorResourceFormatNames) {
    auto jsonInput = R"({
        "tensor": {
            "uid": "tensor",
            "dims": [64],
            "shader_access": "readonly"
        }
    })"_json;
    const std::pair<const char *, vk::Format> formats[] = {
        {"VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM", static_cast<vk::Format>(1000729000)},
        {"VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM", static_cast<vk::Format>(1000729001)},
        {"VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM", static_cast<vk::Format>(1000729002)},
        {"VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM", static_cast<vk::Format>(1000729004)},
        {"VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM", vk::Format::eR8SfloatFpencodingFloat8E4M3ARM},
        {"VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM", vk::Format::eR8SfloatFpencodingFloat8E5M2ARM},
    };
    for (const auto &[name, format] : formats) {
        SCOPED_TRACE(name);
        jsonInput["tensor"]["format"] = name;
        const auto desc = MakeFromJSON<TensorDesc>(jsonInput["tensor"]);
        EXPECT_EQ(desc.format, name);
        EXPECT_EQ(getVkFormatFromString(desc.format), format);
    }
    EXPECT_EQ(getVkFormatFromString("VK_FORMAT_R8_SINT"), vk::Format::eR8Sint);
    for (const auto *name :
         {"VK_FORMAT_R6_SFLOAT_FPENCODING_FLOAT6E2M3_ARM", "VK_FORMAT_R6_SFLOAT_FPENCODING_FLOAT6E3M2_ARM",
          "VK_FORMAT_R4_SFLOAT_FPENCODING_FLOAT4E2M1_ARM"}) {
        SCOPED_TRACE(name);
        EXPECT_THROW(getVkFormatFromString(name), std::runtime_error);
    }
    try {
        getVkFormatFromString("VK_FORMAT_UNKNOWN");
        FAIL() << "Expected an unknown VkFormat error";
    } catch (const std::runtime_error &error) {
        EXPECT_EQ(std::string(error.what()), "Unknown VkFormat: VK_FORMAT_UNKNOWN");
    }
}

#ifdef VK_ARM_tensors2
TEST(JsonParser, BlockScaledFilesRoundtripWithoutVulkan) {
    namespace vgfutils = mlsdk::vgfutils;
    TempFolder folder{"parsed_tensor_io"};
    const auto inputs = folder.relative("inputs");
    const auto outputs = folder.relative("outputs");
    std::filesystem::create_directory(inputs);
    std::filesystem::create_directory(outputs);
    const std::vector<std::byte> scales{std::byte{0x7e}, std::byte{0x81}};
    auto scenario = R"({"commands": [], "resources": [
        {"tensor": {"uid": "input", "dims": [2, 32], "shader_access": "readonly", "src": "values.npy",
            "block_scaling": {"block_shape": [32], "format": "E8M0", "src": "scales.npy"}}},
        {"tensor": {"uid": "output", "dims": [2, 32], "shader_access": "writeonly", "dst": "values.npy",
            "block_scaling": {"block_shape": [32], "format": "E8M0", "dst": "scales.npy"}}}
    ]})"_json;
    const std::array<std::tuple<const char *, int64_t, char, char>, 6> formats{{
        {"VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM", 32, 'V', '<'},
        {"VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM", 32, 'u', '|'},
        {"VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM", 32, 'u', '|'},
        {"VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM", 16, 'u', '|'},
        {"VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM", 24, 'u', '|'},
        {"VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM", 24, 'u', '|'},
    }};
    for (const auto &[name, bytesPerRow, kind, byteorder] : formats) {
        SCOPED_TRACE(name);
        std::vector<std::byte> values(static_cast<size_t>(2 * bytesPerRow));
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<std::byte>(i * 37);
        }
        values[3] = std::byte{0xff};
        for (auto &resource : scenario["resources"]) {
            resource["tensor"]["format"] = name;
        }
        auto inputAndOutput = scenario["resources"][0]["tensor"];
        inputAndOutput["dst"] = "output_values.npy";
        inputAndOutput["block_scaling"]["dst"] = "output_scales.npy";
        EXPECT_THROW(MakeFromJSON<TensorDesc>(inputAndOutput), std::runtime_error);

        ScenarioSpec spec{scenario.dump(), inputs, outputs};
        const auto &input = static_cast<const TensorDesc &>(*spec.resources[0]);
        const auto &output = static_cast<const TensorDesc &>(*spec.resources[1]);
        EXPECT_EQ(input.src, (inputs / "values.npy").string());
        EXPECT_EQ(input.blockScaling->src, (inputs / "scales.npy").string());
        EXPECT_EQ(output.dst, (outputs / "values.npy").string());
        EXPECT_EQ(output.blockScaling->dst, (outputs / "scales.npy").string());
        vgfutils::numpy::write(*input.src, vgfutils::numpy::DataPtr{reinterpret_cast<const char *>(values.data()),
                                                                    {2, bytesPerRow},
                                                                    {kind, 1, byteorder}});
        vgfutils::numpy::write(
            *input.blockScaling->src,
            vgfutils::numpy::DataPtr{reinterpret_cast<const char *>(scales.data()), {2, 1}, {'V', 1, '<'}});
        const auto loaded = loadTensorData(input);
        EXPECT_EQ(loaded.data, values);
        EXPECT_EQ(loaded.shape, (std::vector<int64_t>{2, 32}));
        EXPECT_EQ(loaded.scales, scales);
        ASSERT_TRUE(loaded.blockScaling);
        EXPECT_EQ(loaded.blockScaling->format, vk::Format::eR8UfloatFpencodingFloat8Unsignede8M0ARM);
        writeTensorFiles(loaded, *output.dst, *output.blockScaling->dst);
        for (const auto isScale : {false, true}) {
            MemoryMap mapped;
            ASSERT_FALSE(MemoryMap::open(isScale ? *output.blockScaling->dst : *output.dst, mapped));
            const auto saved = vgfutils::numpy::parse(mapped);
            const auto &bytes = isScale ? scales : values;
            EXPECT_EQ(saved.shape, (isScale ? std::vector<int64_t>{2, 1} : std::vector<int64_t>{2, bytesPerRow}));
            EXPECT_EQ(saved.dtype.byteorder, isScale ? '<' : byteorder);
            EXPECT_EQ(saved.dtype.kind, isScale ? 'V' : kind);
            EXPECT_EQ(saved.dtype.itemsize, 1);
            ASSERT_EQ(saved.size(), bytes.size());
            EXPECT_EQ(std::memcmp(saved.ptr, bytes.data(), bytes.size()), 0);
        }
        for (const auto isScale : {false, true}) {
            SCOPED_TRACE(isScale ? "scales" : "values");
            const auto &path = isScale ? *input.blockScaling->src : *input.src;
            const auto &bytes = isScale ? scales : values;
            const auto shape = isScale ? std::vector<int64_t>{1, 2} : std::vector<int64_t>{bytesPerRow, 2};
            const auto dtype =
                isScale ? vgfutils::numpy::DType{'V', 1, '<'} : vgfutils::numpy::DType{kind, 1, byteorder};
            // Preserve the payload length while changing its logical shape.
            vgfutils::numpy::write(
                path, vgfutils::numpy::DataPtr{reinterpret_cast<const char *>(bytes.data()), shape, dtype});
            EXPECT_THROW(loadTensorData(input), std::runtime_error);
            std::filesystem::copy_file(isScale ? *output.blockScaling->dst : *output.dst, path,
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }
}

TEST(JsonParser, BlockScaledFP8AllowsOtherBlockShapes) {
    namespace vgfutils = mlsdk::vgfutils;
    TempFolder folder{"scaled_fp8_block_16"};
    TensorData data;
    data.shape = {2, 32};
    data.format = vk::Format::eR8SfloatFpencodingFloat8E4M3ARM;
    data.blockScaling = BlockScalingInfo{{16}, vk::Format::eR8UfloatFpencodingFloat8Unsignede8M0ARM};
    data.data.resize(64);
    data.scales.resize(4);

    const auto values = folder.relative("values.npy");
    const auto scales = folder.relative("scales.npy");
    writeTensorFiles(data, values, scales);

    MemoryMap mapped;
    ASSERT_FALSE(MemoryMap::open(scales, mapped));
    EXPECT_EQ(vgfutils::numpy::parse(mapped).shape, (std::vector<int64_t>{2, 2}));

    TensorDesc input;
    input.dims = data.shape;
    input.format = "VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM";
    input.src = values.string();
    input.blockScaling = TensorBlockScalingDesc{*data.blockScaling, scales.string(), std::nullopt};
    const auto loaded = loadTensorData(input);
    EXPECT_EQ(loaded.data, data.data);
    EXPECT_EQ(loaded.scales, data.scales);
}

#else
TEST(JsonParser, BlockScaledTensorRequiresTensors2Headers) {
    const auto tensor = R"({
        "uid": "input",
        "dims": [2, 32],
        "format": "VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM",
        "shader_access": "readonly",
        "src": "values.npy",
        "block_scaling": {"block_shape": [32], "format": "E8M0", "src": "scales.npy"}
    })"_json;
    EXPECT_THROW(MakeFromJSON<TensorDesc>(tensor), std::runtime_error);
}
#endif

TEST(JsonParser, TensorResourceMissingDims) {

    const auto jsonInput =
        R"(
    {
        "src": "./graph_data/intensor1.npy",
        "format": "VK_FORMAT_R8_SINT",
        "shader_access": "readonly",
        "uid": "InTensor1",
        "tiling": "OPTIMAL"
    }
    )"_json;

    auto desc = MakeFromJSON<TensorDesc>(jsonInput);
    ASSERT_TRUE(desc.dims.empty());
}

TEST(JsonParser, TensorResourceDimsInvalidType) {

    const auto jsonInput =
        R"(
    {
        "src": "./graph_data/intensor1.npy",
        "dims": "1",
        "format": "VK_FORMAT_R8_SINT",
        "shader_access": "readonly",
        "uid": "InTensor1",
        "tiling": "OPTIMAL"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<TensorDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, TensorResourceDimsInvalidString) {

    const auto jsonInput =
        R"(
    {
        "src": "./graph_data/intensor1.npy",
        "dims": [1, "unknown", 8, 16],
        "format": "VK_FORMAT_R8_SINT",
        "shader_access": "readonly",
        "uid": "InTensor1",
        "tiling": "OPTIMAL"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<TensorDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, ImageResourceMissingDims) {

    const auto jsonInput =
        R"(
    {
        "format": "VK_FORMAT_R8G8B8A8_SRGB",
        "shader_access": "readwrite",
        "uid": "InputColorBuffer0",
        "mips": false
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<ImageDesc>(jsonInput), nlohmann::json::out_of_range);
}

TEST(JsonParser, ImageResourceDimsInvalidType) {

    const auto jsonInput =
        R"(
    {
        "dims": "256",
        "format": "VK_FORMAT_R8G8B8A8_SRGB",
        "shader_access": "readwrite",
        "uid": "InputColorBuffer0",
        "mips": false
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<ImageDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, FrameBoundaryMissingResources) {
    const std::string jsonScenario =
        R""(
    {
        "commands": [
            {
                "frame_boundary": {
                }
            }
        ]
    }
    )"";

    ASSERT_THROW(ScenarioSpec{jsonScenario}, nlohmann::json::out_of_range);
}

TEST(JsonParser, DispatchComputeMissingRangeND) {

    const auto jsonInput =
        R"(
    {
        "bindings": [
            {
                "id": 0,
                "resource_ref": "InBuffer1",
                "set": 0
            }
        ],
        "shader_ref": "add_shader"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchComputeDesc>(jsonInput), nlohmann::json::out_of_range);
}

TEST(JsonParser, DispatchComputeRangeNDInvalidType) {

    const auto jsonInput =
        R"(
    {
        "bindings": [
            {
                "id": 0,
                "resource_ref": "InBuffer1",
                "set": 0
            }
        ],
        "rangeND": "10",
        "shader_ref": "add_shader"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchComputeDesc>(jsonInput), nlohmann::json::type_error);
}

TEST(JsonParser, DispatchComputeMissingBindings) {

    const auto jsonInput =
        R"(
    {
        "rangeND": [1, 1, 1],
        "shader_ref": "add_shader"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchComputeDesc>(jsonInput), nlohmann::json::out_of_range);
}

TEST(JsonParser, DispatchVgfMissingBindings) {

    const auto jsonInput =
        R"(
    {
        "graph_ref": "graph1"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<DispatchVgfDesc>(jsonInput), nlohmann::json::out_of_range);
}

TEST(JsonParser, ImageResource) {

    const std::string jsonInputTemplate =
        R""(
    {
        "border_address_mode": "{BORDER_ADDRESS_MODE}",
        "border_color": "{BORDER_COLOR}",
        "dims": [
            256,
            512
        ],
        "dst": "",
        "format": "VK_FORMAT_R8G8B8A8_SRGB",
        "mag_filter": "NEAREST",
        "min_filter": "LINEAR",
        "mip_filter": "LINEAR",
        "mips": false,
        "shader_access": "readwrite",
        "src": "./color.dds",
        "uid": "InputColorBuffer0",
        "tiling": "{TILING}"
    }
    )"";
    constexpr std::string_view borderColor = "{BORDER_COLOR}";
    constexpr std::string_view borderAddressMode = "{BORDER_ADDRESS_MODE}";
    constexpr std::string_view tiling = "{TILING}";

    {

        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderColor, "INT_TRANSPARENT_BLACK");
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "REPEAT");
        jsonInput = ReplaceAll(jsonInput, tiling, "LINEAR");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.guid == Guid("InputColorBuffer0"));
        ASSERT_TRUE(desc.dims.size() == 2);
        ASSERT_TRUE(desc.dims[0] == 256);
        ASSERT_TRUE(desc.dims[1] == 512);
        ASSERT_TRUE(desc.format == "VK_FORMAT_R8G8B8A8_SRGB");
        ASSERT_TRUE(desc.shaderAccess == ShaderAccessType::ReadWrite);
        ASSERT_TRUE(desc.dst.has_value());
        ASSERT_TRUE(desc.dst.value().empty());
        ASSERT_TRUE(desc.src.has_value());
        ASSERT_TRUE(desc.src.value() == "./color.dds");

        ASSERT_TRUE(desc.mips == 1);
        ASSERT_TRUE(desc.minFilter.has_value());
        ASSERT_TRUE(desc.minFilter.value() == FilterMode::Linear);
        ASSERT_TRUE(desc.magFilter.has_value());
        ASSERT_TRUE(desc.magFilter.value() == FilterMode::Nearest);
        ASSERT_TRUE(desc.mipFilter.has_value());
        ASSERT_TRUE(desc.mipFilter.value() == FilterMode::Linear);

        ASSERT_TRUE(desc.borderAddressMode.has_value());
        ASSERT_TRUE(desc.borderAddressMode.value() == AddressMode::Repeat);
        ASSERT_TRUE(desc.borderColor.has_value());
        ASSERT_TRUE(desc.borderColor.value() == BorderColor::IntTransparentBlack);

        ASSERT_TRUE(desc.tiling.has_value());
        ASSERT_TRUE(desc.tiling.value() == Tiling::Linear);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "MIRRORED_REPEAT");
        jsonInput = ReplaceAll(jsonInput, borderColor, "INT_TRANSPARENT_BLACK");
        jsonInput = ReplaceAll(jsonInput, tiling, "LINEAR");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.borderAddressMode.has_value());
        ASSERT_TRUE(desc.borderAddressMode.value() == AddressMode::MirroredRepeat);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "CLAMP_EDGE");
        jsonInput = ReplaceAll(jsonInput, borderColor, "INT_TRANSPARENT_BLACK");
        jsonInput = ReplaceAll(jsonInput, tiling, "LINEAR");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.borderAddressMode.has_value());
        ASSERT_TRUE(desc.borderAddressMode.value() == AddressMode::ClampEdge);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "CLAMP_BORDER");
        jsonInput = ReplaceAll(jsonInput, tiling, "LINEAR");

        jsonInput = ReplaceAll(jsonInput, borderColor, "INT_TRANSPARENT_BLACK");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.borderColor.has_value());
        ASSERT_TRUE(desc.borderColor.value() == BorderColor::IntTransparentBlack);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "CLAMP_BORDER");
        jsonInput = ReplaceAll(jsonInput, tiling, "LINEAR");
        jsonInput = ReplaceAll(jsonInput, borderColor, "INT_OPAQUE_BLACK");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.borderColor.has_value());
        ASSERT_TRUE(desc.borderColor.value() == BorderColor::IntOpaqueBlack);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "CLAMP_BORDER");
        jsonInput = ReplaceAll(jsonInput, tiling, "LINEAR");
        jsonInput = ReplaceAll(jsonInput, borderColor, "INT_OPAQUE_WHITE");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.borderColor.has_value());
        ASSERT_TRUE(desc.borderColor.value() == BorderColor::IntOpaqueWhite);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "CLAMP_BORDER");
        jsonInput = ReplaceAll(jsonInput, tiling, "LINEAR");
        jsonInput = ReplaceAll(jsonInput, borderColor, "FLOAT_TRANSPARENT_BLACK");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.borderColor.has_value());
        ASSERT_TRUE(desc.borderColor.value() == BorderColor::FloatTransparentBlack);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "CLAMP_BORDER");
        jsonInput = ReplaceAll(jsonInput, tiling, "LINEAR");
        jsonInput = ReplaceAll(jsonInput, borderColor, "FLOAT_OPAQUE_BLACK");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.borderColor.has_value());
        ASSERT_TRUE(desc.borderColor.value() == BorderColor::FloatOpaqueBlack);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "CLAMP_BORDER");
        jsonInput = ReplaceAll(jsonInput, tiling, "LINEAR");
        jsonInput = ReplaceAll(jsonInput, borderColor, "FLOAT_OPAQUE_WHITE");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.borderColor.has_value());
        ASSERT_TRUE(desc.borderColor.value() == BorderColor::FloatOpaqueWhite);
    }

    {
        std::string jsonInput = jsonInputTemplate;
        jsonInput = ReplaceAll(jsonInput, borderColor, "INT_TRANSPARENT_BLACK");
        jsonInput = ReplaceAll(jsonInput, borderAddressMode, "REPEAT");
        jsonInput = ReplaceAll(jsonInput, tiling, "OPTIMAL");

        auto desc = MakeFromJSON<ImageDesc>(jsonInput);
        ASSERT_TRUE(desc.tiling.has_value());
        ASSERT_TRUE(desc.tiling.value() == Tiling::Optimal);
    }
}

TEST(JsonParser, ImageBarrier) {
    constexpr std::string_view stagesRegex = "{STAGES}";

    const std::string jsonBarrierInput = R""(
    {
        "uid": "uid",
        "src_access": "compute_shader_write",
        "dst_access": "compute_shader_read",
        {STAGES}
        "old_layout": "general",
        "new_layout": "general",
        "image_resource": "resource"
    }
    )"";

    {
        const std::string barrierStages = R""(
        "src_stage": ["compute"],
        "dst_stage": ["compute"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<ImageBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::Compute});
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::Compute});
        ASSERT_TRUE(desc.oldLayout == ImageLayout::General);
        ASSERT_TRUE(desc.newLayout == ImageLayout::General);
        ASSERT_TRUE(desc.imageResource == "resource");
    }

    {
        const std::string barrierStages = R""(
        "src_stage": ["all"],
        "dst_stage": ["all"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<ImageBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.oldLayout == ImageLayout::General);
        ASSERT_TRUE(desc.newLayout == ImageLayout::General);
        ASSERT_TRUE(desc.imageResource == "resource");
    }

    {
        const std::string barrierStages = R""(
        "src_stage": ["compute", "graph"],
        "dst_stage": ["compute", "graph"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<ImageBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>({PipelineStage::Compute, PipelineStage::Graph}));
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>({PipelineStage::Compute, PipelineStage::Graph}));
        ASSERT_TRUE(desc.oldLayout == ImageLayout::General);
        ASSERT_TRUE(desc.newLayout == ImageLayout::General);
        ASSERT_TRUE(desc.imageResource == "resource");
    }

    {

        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, "");
        auto desc = MakeFromJSON<ImageBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.oldLayout == ImageLayout::General);
        ASSERT_TRUE(desc.newLayout == ImageLayout::General);
        ASSERT_TRUE(desc.imageResource == "resource");
    }
}

TEST(JsonParser, TensorBarrier) {
    constexpr std::string_view stagesRegex = "{STAGES}";

    const std::string jsonBarrierInput = R""(
    {
        "uid": "uid",
        "src_access": "graph_write",
        "dst_access": "compute_shader_read",
        {STAGES}
        "tensor_resource": "resource"
      }
    )"";

    {
        const std::string barrierStages = R""(
        "src_stage": ["graph"],
        "dst_stage": ["compute"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<TensorBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::GraphWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::Graph});
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::Compute});
        ASSERT_TRUE(desc.tensorResource == "resource");
    }

    {
        const std::string barrierStages = R""(
        "src_stage": ["all"],
        "dst_stage": ["all"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<TensorBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::GraphWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.tensorResource == "resource");
    }

    {
        const std::string barrierStages = R""(
        "src_stage": ["compute", "graph"],
        "dst_stage": ["graph", "compute"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<TensorBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::GraphWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>({PipelineStage::Compute, PipelineStage::Graph}));
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>({PipelineStage::Graph, PipelineStage::Compute}));
        ASSERT_TRUE(desc.tensorResource == "resource");
    }

    {

        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, "");
        auto desc = MakeFromJSON<TensorBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::GraphWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.tensorResource == "resource");
    }
}

TEST(JsonParser, BufferBarrier) {
    constexpr std::string_view stagesRegex = "{STAGES}";

    const std::string jsonBarrierInput = R""(
    {
        "uid": "uid",
        "src_access": "compute_shader_write",
        "dst_access": "compute_shader_read",
        {STAGES}
        "buffer_resource": "buffer",
        "offset": 1024,
        "size": 2048
      }
    )"";

    {
        const std::string barrierStages = R""(
        "src_stage": ["compute"],
        "dst_stage": ["compute"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<BufferBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::Compute});
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::Compute});
        ASSERT_TRUE(desc.offset == 1024);
        ASSERT_TRUE(desc.size == 2048);
    }

    {
        const std::string barrierStages = R""(
        "src_stage": ["all"],
        "dst_stage": ["all"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<BufferBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.offset == 1024);
        ASSERT_TRUE(desc.size == 2048);
    }

    {
        const std::string barrierStages = R""(
        "src_stage": ["compute", "graph"],
        "dst_stage": ["graph", "compute"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<BufferBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>({PipelineStage::Compute, PipelineStage::Graph}));
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>({PipelineStage::Graph, PipelineStage::Compute}));
        ASSERT_TRUE(desc.offset == 1024);
        ASSERT_TRUE(desc.size == 2048);
    }

    {

        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, "");
        auto desc = MakeFromJSON<BufferBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.offset == 1024);
        ASSERT_TRUE(desc.size == 2048);
    }
}

TEST(JsonParser, GlobalMemBarrier) {
    constexpr std::string_view stagesRegex = "{STAGES}";

    const std::string jsonBarrierInput = R""(
    {
        "uid": "uid",
        {STAGES}
        "src_access": "compute_shader_write",
        "dst_access": "compute_shader_read"
      }
    )"";

    {
        const std::string barrierStages = R""(
        "src_stage": ["graph"],
        "dst_stage": ["compute"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<MemoryBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::Graph});
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::Compute});
    }

    {
        const std::string barrierStages = R""(
        "src_stage": ["all"],
        "dst_stage": ["all"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<MemoryBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::All});
    }

    {
        const std::string barrierStages = R""(
        "src_stage": ["compute", "graph"],
        "dst_stage": ["graph", "compute"],
        )"";
        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, barrierStages);
        auto desc = MakeFromJSON<MemoryBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>({PipelineStage::Compute, PipelineStage::Graph}));
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>({PipelineStage::Graph, PipelineStage::Compute}));
    }

    {

        auto json = ReplaceAll(jsonBarrierInput, stagesRegex, "");
        auto desc = MakeFromJSON<MemoryBarrierDesc>(json);

        ASSERT_TRUE(desc.guid == Guid("uid"));
        ASSERT_TRUE(desc.srcAccess == MemoryAccess::ComputeShaderWrite);
        ASSERT_TRUE(desc.dstAccess == MemoryAccess::ComputeShaderRead);
        ASSERT_TRUE(desc.dstStages == std::vector<PipelineStage>{PipelineStage::All});
        ASSERT_TRUE(desc.srcStages == std::vector<PipelineStage>{PipelineStage::All});
    }
}

TEST(JsonParser, GraphConstantResourceInvalidDimsTooShort) {
    const auto jsonInput =
        R"(
    {
        "uid": "graph_constant_0_ref",
        "dims": [],
        "format": "VK_FORMAT_R8_SINT",
        "src": "constant-0.npy"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<GraphConstantDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, GraphConstantResourceInvalidDimsTooLong) {
    const auto jsonInput =
        R"(
    {
        "uid": "graph_constant_0_ref",
        "dims": [1,2,3,4,5,6,7],
        "format": "VK_FORMAT_R8_SINT",
        "src": "constant-0.npy"
    }
    )"_json;

    ASSERT_THROW(MakeFromJSON<GraphConstantDesc>(jsonInput), std::runtime_error);
}

TEST(JsonParser, BindingIndicesRejectInvalidNumbers) {
    const std::vector<json> invalid{
        -1, 0.5, true, 4294967296.0, uint64_t{4294967296}, std::numeric_limits<uint64_t>::max()};
    for (const auto *field : {"set", "id", "lod"}) {
        for (const auto &value : invalid) {
            SCOPED_TRACE(std::string(field) + "=" + value.dump());
            json binding{{"set", 0}, {"id", 0}, {"resource_ref", "tensor"}};
            binding[field] = value;
            EXPECT_THROW(binding.get<BindingDesc>(), std::runtime_error);
        }
    }
}

TEST(JsonParser, BindingIndicesAcceptUint32Maximum) {
    const json binding{{"set", uint64_t{4294967295}},
                       {"id", uint64_t{4294967295}},
                       {"lod", uint64_t{4294967295}},
                       {"resource_ref", "tensor"}};
    const auto desc = binding.get<BindingDesc>();
    EXPECT_EQ(desc.set, std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(desc.id, std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(desc.lod.value(), std::numeric_limits<uint32_t>::max());
}

TEST(JsonParser, TensorDimensionsRejectInvalidNumbers) {
    const std::vector<json> invalid{
        0.5, true, "4", 9223372036854775808.0, -18446744073709551616.0, uint64_t{9223372036854775808ULL}};
    for (const auto &value : invalid) {
        SCOPED_TRACE(value.dump());
        const json tensor{{"uid", "tensor"},
                          {"dims", json::array({value})},
                          {"format", "VK_FORMAT_R32_SFLOAT"},
                          {"shader_access", "readonly"}};
        EXPECT_THROW(tensor.get<TensorDesc>(), std::runtime_error);
    }
}

TEST(JsonParser, IntegerFieldsAcceptIntegralFloatingPointNumbers) {
    const auto binding = R"({"set": 0.0, "id": 1e0, "lod": 2.0, "resource_ref": "tensor"})"_json.get<BindingDesc>();
    EXPECT_EQ(binding.set, 0u);
    EXPECT_EQ(binding.id, 1u);
    EXPECT_EQ(binding.lod.value(), 2u);

    const auto tensor = R"({"uid": "tensor", "dims": [1.0, 2e0, 9223372036854775807],
                           "format": "VK_FORMAT_R32_SFLOAT", "shader_access": "readonly"})"_json.get<TensorDesc>();
    EXPECT_EQ(tensor.dims, (std::vector<int64_t>{1, 2, std::numeric_limits<int64_t>::max()}));
}
