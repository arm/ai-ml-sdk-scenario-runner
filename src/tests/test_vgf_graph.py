#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#
import io
import subprocess

import numpy as np
import pytest
import vgfpy as vgf

"""Tests for VGF graph."""

DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
DESCRIPTOR_TYPE_TENSOR_ARM = 1000460000
VK_FORMAT_R8_UINT = 13
VK_FORMAT_R8_SINT = 14
VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM = 1000460002
pretendVulkanHeaderVersion = 123

pytestmark = pytest.mark.vgf_graph


def test_conv2d_vgf(sdk_tools, resources_helper, numpy_helper):

    conv2d_spv_path = sdk_tools.assemble_spirv(
        "test_vgf_graph/conv2d.spvasm",
        {
            "INPUT_SET": "0",
            "INPUT_BINDING": "0",
            "OUTPUT_SET": "0",
            "OUTPUT_BINDING": "1",
        },
    )
    sdk_tools.validate_spirv(conv2d_spv_path)
    conv2dCode = np.fromfile(conv2d_spv_path, dtype=np.uint32)

    encoder = vgf.CreateEncoder(pretendVulkanHeaderVersion)

    module0 = encoder.AddModule(vgf.ModuleType.Graph, "conv2d", "main", conv2dCode)

    conv2dInput = encoder.AddInputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 16, 16, 16], []
    )
    conv2dOutput = encoder.AddOutputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 8, 8, 16], []
    )

    conv2dInputBinding = encoder.AddBindingSlot(0, conv2dInput)
    conv2dOutputBinding = encoder.AddBindingSlot(1, conv2dOutput)

    conv2dDescSetInfo = encoder.AddDescriptorSetInfo(
        [conv2dInputBinding, conv2dOutputBinding]
    )

    encoder.AddModelSequenceInputsOutputs(
        [conv2dInputBinding],
        ["conv2dInput"],
        [conv2dOutputBinding],
        ["conv2dOutput"],
    )

    const0Shape = [16, 2, 2, 16]
    constantResource0 = encoder.AddConstantResource(VK_FORMAT_R8_SINT, const0Shape, [])
    constantData0 = np.full((16 * 2 * 2 * 16), 1, dtype=np.int8)

    constantRef0 = encoder.AddConstant(constantResource0, constantData0)

    segment0 = encoder.AddSegmentInfo(
        module0,
        "conv2d_graph_segment",
        [conv2dDescSetInfo],
        [conv2dInputBinding],
        [conv2dOutputBinding],
        [constantRef0],
    )

    encoder.Finish()

    vgfStream = io.FileIO(resources_helper.get_testenv_path("conv2d.vgf"), mode="wb")
    assert encoder.WriteTo(vgfStream)
    vgfStream.close()

    vgfStream = io.FileIO(resources_helper.get_testenv_path("conv2d.vgf"), mode="rb")
    buffer = memoryview(vgfStream.read())

    assert buffer.nbytes >= vgf.HeaderSize()

    headerDecoder = vgf.CreateHeaderDecoder(buffer, vgf.HeaderSize(), buffer.nbytes)
    assert headerDecoder is not None

    moduleDecoder = vgf.CreateModuleTableDecoder(
        buffer[headerDecoder.GetModuleTableOffset() :],
        headerDecoder.GetModuleTableSize(),
    )
    assert moduleDecoder is not None

    assert moduleDecoder.getSPIRVModuleCode(module0.reference) == memoryview(conv2dCode)

    vgfStream.close()

    input = numpy_helper.generate(
        [1, 16, 16, 16], dtype=np.int8, filename="conv2dInput.npy"
    )

    sdk_tools.run_scenario("test_vgf_graph/conv2d.json")


@pytest.mark.parametrize(
    "resource_type, resource_data_type, resource_shape",
    [
        (DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R8_SINT, [1, 16, 16, 16]),
        (DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_UINT, [1, 16, 16, 16]),
        (DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 8, 8, 16]),
    ],
)
def test_conv2d_vgf_mismatching_resource_type_or_resource_data_type_or_resource_shape(
    sdk_tools,
    resources_helper,
    numpy_helper,
    resource_type,
    resource_data_type,
    resource_shape,
):

    conv2d_spv_path = sdk_tools.assemble_spirv(
        "test_vgf_graph/conv2d.spvasm",
        {
            "INPUT_SET": "0",
            "INPUT_BINDING": "0",
            "OUTPUT_SET": "0",
            "OUTPUT_BINDING": "1",
        },
    )
    sdk_tools.validate_spirv(conv2d_spv_path)
    conv2dCode = np.fromfile(conv2d_spv_path, dtype=np.uint32)

    encoder = vgf.CreateEncoder(pretendVulkanHeaderVersion)

    module0 = encoder.AddModule(vgf.ModuleType.Graph, "conv2d", "main", conv2dCode)

    conv2dInput = encoder.AddInputResource(
        resource_type, resource_data_type, resource_shape, []
    )
    conv2dOutput = encoder.AddOutputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 8, 8, 16], []
    )

    conv2dInputBinding = encoder.AddBindingSlot(0, conv2dInput)
    conv2dOutputBinding = encoder.AddBindingSlot(1, conv2dOutput)

    conv2dDescSetInfo = encoder.AddDescriptorSetInfo(
        [conv2dInputBinding, conv2dOutputBinding]
    )

    encoder.AddModelSequenceInputsOutputs(
        [conv2dInputBinding],
        ["conv2dInput"],
        [conv2dOutputBinding],
        ["conv2dOutput"],
    )

    const0Shape = [16, 2, 2, 16]
    constantResource0 = encoder.AddConstantResource(VK_FORMAT_R8_SINT, const0Shape, [])
    constantData0 = np.full((16 * 2 * 2 * 16), 1, dtype=np.int8)

    constantRef0 = encoder.AddConstant(constantResource0, constantData0)

    segment0 = encoder.AddSegmentInfo(
        module0,
        "conv2d_graph_segment",
        [conv2dDescSetInfo],
        [conv2dInputBinding],
        [conv2dOutputBinding],
        [constantRef0],
    )

    encoder.Finish()

    vgfStream = io.FileIO(resources_helper.get_testenv_path("conv2d.vgf"), mode="wb")
    assert encoder.WriteTo(vgfStream)
    vgfStream.close()

    vgfStream = io.FileIO(resources_helper.get_testenv_path("conv2d.vgf"), mode="rb")
    buffer = memoryview(vgfStream.read())

    assert buffer.nbytes >= vgf.HeaderSize()

    headerDecoder = vgf.CreateHeaderDecoder(buffer, vgf.HeaderSize(), buffer.nbytes)
    assert headerDecoder is not None

    moduleDecoder = vgf.CreateModuleTableDecoder(
        buffer[headerDecoder.GetModuleTableOffset() :],
        headerDecoder.GetModuleTableSize(),
    )
    assert moduleDecoder is not None

    assert moduleDecoder.getSPIRVModuleCode(module0.reference) == memoryview(conv2dCode)

    vgfStream.close()

    input = numpy_helper.generate(
        [1, 16, 16, 16], dtype=np.int8, filename="conv2dInput.npy"
    )

    with pytest.raises(subprocess.CalledProcessError):
        sdk_tools.run_scenario("test_vgf_graph/conv2d.json")


def test_external_binding_collision_ignores_intermediate_resource(
    sdk_tools, resources_helper, numpy_helper
):
    conv2d_spv_path = sdk_tools.assemble_spirv(
        "test_vgf_graph/conv2d.spvasm",
        {
            "INPUT_SET": "0",
            "INPUT_BINDING": "0",
            "OUTPUT_SET": "0",
            "OUTPUT_BINDING": "1",
        },
    )
    sdk_tools.validate_spirv(conv2d_spv_path)
    conv2dCode = np.fromfile(conv2d_spv_path, dtype=np.uint32)

    sdk_tools.compile_shader(
        "test_vgf_graph/colliding_intermediate.comp",
        output="colliding_intermediate.spv",
    )

    encoder = vgf.CreateEncoder(pretendVulkanHeaderVersion)

    graphModule = encoder.AddModule(vgf.ModuleType.Graph, "conv2d", "main", conv2dCode)
    shaderModule = encoder.AddModule(
        vgf.ModuleType.Compute, "colliding_intermediate", "main"
    )

    conv2dInput = encoder.AddInputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 16, 16, 16], []
    )
    conv2dOutput = encoder.AddOutputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 8, 8, 16], []
    )
    shaderIntermediate = encoder.AddIntermediateResource(
        DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R8_SINT, [1024], []
    )
    shaderOutput = encoder.AddOutputResource(
        DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R8_SINT, [1024], []
    )

    conv2dInputBinding = encoder.AddBindingSlot(0, conv2dInput)
    conv2dOutputBinding = encoder.AddBindingSlot(1, conv2dOutput)
    shaderIntermediateBinding = encoder.AddBindingSlot(0, shaderIntermediate)
    shaderOutputBinding = encoder.AddBindingSlot(2, shaderOutput)

    conv2dDescSetInfo = encoder.AddDescriptorSetInfo(
        [conv2dInputBinding, conv2dOutputBinding]
    )
    shaderDescSetInfo = encoder.AddDescriptorSetInfo(
        [shaderIntermediateBinding, shaderOutputBinding]
    )

    encoder.AddModelSequenceInputsOutputs(
        [conv2dInputBinding],
        ["conv2dInput"],
        [conv2dOutputBinding, shaderOutputBinding],
        ["conv2dOutput", "shaderOutput"],
    )

    const0Shape = [16, 2, 2, 16]
    constantResource0 = encoder.AddConstantResource(VK_FORMAT_R8_SINT, const0Shape, [])
    constantData0 = np.full((16 * 2 * 2 * 16), 1, dtype=np.int8)
    constantRef0 = encoder.AddConstant(constantResource0, constantData0)

    encoder.AddSegmentInfo(
        graphModule,
        "conv2d_graph_segment",
        [conv2dDescSetInfo],
        [conv2dInputBinding],
        [conv2dOutputBinding],
        [constantRef0],
    )
    encoder.AddSegmentInfo(
        shaderModule,
        "colliding_shader_segment",
        [shaderDescSetInfo],
        [shaderIntermediateBinding],
        [shaderOutputBinding],
        [],
        [1024, 1, 1],
    )

    encoder.Finish()

    vgfStream = io.FileIO(
        resources_helper.get_testenv_path("external_binding_collision.vgf"), mode="wb"
    )
    assert encoder.WriteTo(vgfStream)
    vgfStream.close()

    numpy_helper.generate([1, 16, 16, 16], dtype=np.int8, filename="conv2dInput.npy")

    sdk_tools.run_scenario(
        "test_vgf_graph/external_binding_ignores_intermediate_collision.json"
    )


def test_external_binding_resolves_model_output_with_shader_local_binding(
    sdk_tools, resources_helper
):
    sdk_tools.compile_shader(
        "test_vgf_graph/colliding_intermediate.comp",
        output="interface_output_binding_mismatch.spv",
    )

    encoder = vgf.CreateEncoder(pretendVulkanHeaderVersion)

    shaderModule = encoder.AddModule(
        vgf.ModuleType.Compute, "interface_output_binding_mismatch", "main"
    )

    shaderInput = encoder.AddIntermediateResource(
        DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R8_SINT, [1024], []
    )
    shaderOutput = encoder.AddOutputResource(
        DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R8_SINT, [1024], []
    )

    shaderInputBinding = encoder.AddBindingSlot(0, shaderInput)
    shaderLocalOutputBinding = encoder.AddBindingSlot(2, shaderOutput)
    modelOutputBinding = encoder.AddBindingSlot(17, shaderOutput)

    shaderDescSetInfo = encoder.AddDescriptorSetInfo(
        [shaderInputBinding, shaderLocalOutputBinding]
    )

    encoder.AddModelSequenceInputsOutputs(
        [], [], [modelOutputBinding], ["shaderOutput"]
    )

    encoder.AddSegmentInfo(
        shaderModule,
        "interface_output_binding_mismatch_segment",
        [shaderDescSetInfo],
        [shaderInputBinding],
        [modelOutputBinding],
        [],
        [1024, 1, 1],
    )

    encoder.Finish()

    vgfStream = io.FileIO(
        resources_helper.get_testenv_path("interface_output_binding_mismatch.vgf"),
        mode="wb",
    )
    assert encoder.WriteTo(vgfStream)
    vgfStream.close()

    sdk_tools.run_scenario(
        "test_vgf_graph/external_binding_resolves_model_output_with_shader_local_binding.json"
    )


def test_maxpool_conv2d_parallel_vgf(sdk_tools, resources_helper, numpy_helper):

    maxpool_spv_path = sdk_tools.assemble_spirv(
        "test_vgf_graph/maxpool.spvasm",
        {
            "INPUT_SET": "0",
            "INPUT_BINDING": "0",
            "OUTPUT_SET": "0",
            "OUTPUT_BINDING": "2",
        },
    )
    sdk_tools.validate_spirv(maxpool_spv_path)
    maxpoolCode = np.fromfile(maxpool_spv_path, dtype=np.uint32)

    conv2d_spv_path = sdk_tools.assemble_spirv(
        "test_vgf_graph/conv2d.spvasm",
        {
            "INPUT_SET": "0",
            "INPUT_BINDING": "1",
            "OUTPUT_SET": "0",
            "OUTPUT_BINDING": "3",
        },
    )
    sdk_tools.validate_spirv(conv2d_spv_path)
    conv2dCode = np.fromfile(conv2d_spv_path, dtype=np.uint32)

    encoder = vgf.CreateEncoder(pretendVulkanHeaderVersion)

    module0 = encoder.AddModule(vgf.ModuleType.Graph, "maxpool", "main", maxpoolCode)
    module1 = encoder.AddModule(vgf.ModuleType.Graph, "conv2d", "main", conv2dCode)

    maxpoolInput = encoder.AddInputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 16, 16, 16], []
    )
    conv2dInput = encoder.AddInputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 16, 16, 16], []
    )
    maxpoolOutput = encoder.AddOutputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 8, 8, 16], []
    )
    conv2dOutput = encoder.AddOutputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, [1, 8, 8, 16], []
    )

    maxpoolInputBinding = encoder.AddBindingSlot(0, maxpoolInput)
    conv2dInputBinding = encoder.AddBindingSlot(1, conv2dInput)
    maxpoolOutputBinding = encoder.AddBindingSlot(2, maxpoolOutput)
    conv2dOutputBinding = encoder.AddBindingSlot(3, conv2dOutput)

    maxpoolDescSetInfo = encoder.AddDescriptorSetInfo(
        [maxpoolInputBinding, maxpoolOutputBinding]
    )

    conv2dDescSetInfo = encoder.AddDescriptorSetInfo(
        [conv2dInputBinding, conv2dOutputBinding]
    )

    encoder.AddModelSequenceInputsOutputs(
        [maxpoolInputBinding, conv2dInputBinding],
        ["maxpoolInput", "conv2dInput"],
        [maxpoolOutputBinding, conv2dOutputBinding],
        ["maxpoolOutput", "conv2dOutput"],
    )

    const0Shape = [16, 2, 2, 16]
    constantResource0 = encoder.AddConstantResource(VK_FORMAT_R8_SINT, const0Shape, [])
    constantData0 = np.full((16 * 2 * 2 * 16), 1, dtype=np.int8)

    constantRef0 = encoder.AddConstant(constantResource0, constantData0)

    segment0 = encoder.AddSegmentInfo(
        module0,
        "maxpool_graph_segment",
        [maxpoolDescSetInfo],
        [maxpoolInputBinding],
        [maxpoolOutputBinding],
        [],
    )

    segment1 = encoder.AddSegmentInfo(
        module1,
        "conv2d_graph_segment",
        [conv2dDescSetInfo],
        [conv2dInputBinding],
        [conv2dOutputBinding],
        [constantRef0],
    )

    encoder.Finish()

    vgfStream = io.FileIO(
        resources_helper.get_testenv_path("multiple_modules.vgf"), mode="wb"
    )
    assert encoder.WriteTo(vgfStream)
    vgfStream.close()

    vgfStream = io.FileIO(
        resources_helper.get_testenv_path("multiple_modules.vgf"), mode="rb"
    )
    buffer = memoryview(vgfStream.read())

    assert buffer.nbytes >= vgf.HeaderSize()

    headerDecoder = vgf.CreateHeaderDecoder(buffer, vgf.HeaderSize(), buffer.nbytes)
    assert headerDecoder is not None

    moduleDecoder = vgf.CreateModuleTableDecoder(
        buffer[headerDecoder.GetModuleTableOffset() :],
        headerDecoder.GetModuleTableSize(),
    )
    assert moduleDecoder is not None

    assert moduleDecoder.size() == 2
    assert moduleDecoder.getModuleType(module0.reference) == vgf.ModuleType.Graph
    assert moduleDecoder.getModuleType(module1.reference) == vgf.ModuleType.Graph
    assert moduleDecoder.isSPIRV(module0.reference)
    assert moduleDecoder.isSPIRV(module1.reference)
    assert moduleDecoder.getModuleEntryPoint(module0.reference) == "main"
    assert moduleDecoder.getModuleEntryPoint(module1.reference) == "main"
    assert moduleDecoder.getSPIRVModuleCode(module0.reference) == memoryview(
        maxpoolCode
    )
    assert moduleDecoder.getSPIRVModuleCode(module1.reference) == memoryview(conv2dCode)

    vgfStream.close()

    maxpoolInput = numpy_helper.generate(
        [1, 16, 16, 16], dtype=np.int8, filename="maxpoolInput.npy"
    )
    conv2dInput = numpy_helper.generate(
        [1, 16, 16, 16], dtype=np.int8, filename="conv2dInput.npy"
    )

    sdk_tools.run_scenario("test_vgf_graph/maxpool_conv2d.json")


def test_block_scaled_vgf(sdk_tools, resources_helper):
    encoder = vgf.CreateEncoder(pretendVulkanHeaderVersion)
    blockScaledInput = encoder.AddInputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM,
        VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM,
        [2, 32],
        [],
    )
    blockScaledOutput = encoder.AddOutputResource(
        DESCRIPTOR_TYPE_TENSOR_ARM,
        VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM,
        [2, 32],
        [],
    )
    encoder.AddScaledTensorConfig(blockScaledInput, [16], vgf.ScaleFormat.E8M0)
    encoder.AddScaledTensorConfig(blockScaledOutput, [32], vgf.ScaleFormat.E8M0)
    blockScaledInputBinding = encoder.AddBindingSlot(0, blockScaledInput)
    blockScaledOutputBinding = encoder.AddBindingSlot(1, blockScaledOutput)
    encoder.AddModelSequenceInputsOutputs(
        [blockScaledInputBinding],
        ["blockScaledInput"],
        [blockScaledOutputBinding],
        ["blockScaledOutput"],
    )
    encoder.Finish()

    vgfStream = io.FileIO(resources_helper.get_testenv_path("graph.vgf"), mode="wb")
    assert encoder.WriteTo(vgfStream)
    vgfStream.close()

    vgfStream = io.FileIO(resources_helper.get_testenv_path("graph.vgf"), mode="rb")
    buffer = memoryview(vgfStream.read())
    assert buffer.nbytes >= vgf.HeaderSize()

    headerDecoder = vgf.CreateHeaderDecoder(buffer, vgf.HeaderSize(), buffer.nbytes)
    assert headerDecoder is not None

    resourceDecoder = vgf.CreateModelResourceTableDecoder(
        buffer[headerDecoder.GetModelResourceTableOffset() :],
        headerDecoder.GetModelResourceTableSize(),
    )
    assert resourceDecoder is not None
    for resource, blockShape in ((blockScaledInput, [16]), (blockScaledOutput, [32])):
        config = resourceDecoder.getScaledTensorConfigHandle(resource.reference)
        assert config is not None
        assert (
            list(resourceDecoder.getScaledTensorConfigBlockShape(config)) == blockShape
        )
        assert (
            resourceDecoder.getScaledTensorConfigScaleFormat(config)
            == vgf.ScaleFormat.E8M0
        )
    vgfStream.close()

    np.save(
        resources_helper.get_testenv_path("blockScaledInput.npy"),
        np.arange(64, dtype=np.uint8).reshape(2, 32).view("V1"),
    )
    np.save(
        resources_helper.get_testenv_path("blockScaledInputScale.npy"),
        np.arange(4, dtype=np.uint8).reshape(2, 2).view("V1"),
    )
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        sdk_tools.run_scenario("test_vgf_graph/block_scaled_tensor.json")
    # Builds without tensors2 headers reject block_scaling during JSON parsing.
    assert any(
        message in (exc_info.value.stderr or "")
        for message in (
            "Block-scaled tensor execution requires block shape [32]",
            "Tensor block_scaling is not supported: blockScaledInput",
        )
    )
