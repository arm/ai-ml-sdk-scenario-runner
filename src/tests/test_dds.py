#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#
import platform
import subprocess

import numpy as np
import pytest

"""Tests DDS files processing."""


pytestmark = pytest.mark.dds


@pytest.mark.parametrize(
    "dxgi_format, format_id, texel_size",
    [
        ("DXGI_FORMAT_R16G16B16A16_SINT", 14, 8),
        ("DXGI_FORMAT_R8G8B8A8_SNORM", 31, 4),
        ("DXGI_FORMAT_R8G8B8_SINT_CUSTOM", 134, 3),
        ("DXGI_FORMAT_R8G8B8_SNORM_CUSTOM", 133, 3),
        ("DXGI_FORMAT_R8G8_UINT", 50, 2),
        ("DXGI_FORMAT_R8G8_UNORM", 49, 2),
        ("DXGI_FORMAT_R8_SNORM", 63, 1),
        ("DXGI_FORMAT_R8_UNORM", 61, 1),
    ],
)
def test_generate_dds_format(sdk_tools, dxgi_format, format_id, texel_size):
    width, height = 5, 3
    dds_file = sdk_tools.generate_dds_file(
        height, width, "u8", texel_size, dxgi_format, "image.dds"
    )
    data = dds_file.read_bytes()

    # The DX10 header follows the 4-byte magic and 124-byte DDS header.
    dx10_offset = 4 + 124
    assert int.from_bytes(data[dx10_offset : dx10_offset + 4], "little") == format_id
    assert len(data) == dx10_offset + 20 + width * height * texel_size


@pytest.mark.parametrize(
    "width, height, dsize, data_type, dxgi_format, shader, scenario",
    [
        (
            256,
            100,
            8,
            "fp16",
            "DXGI_FORMAT_R16G16B16A16_FLOAT",
            "passthrough_RGBA16.comp",
            "passthrough_RGBA16.json",
        ),
        (
            64,
            64,
            4,
            "fp16",
            "DXGI_FORMAT_R16G16_FLOAT",
            "passthrough_RG16.comp",
            "passthrough_R16G16_FLOAT.json",
        ),
        (
            64,
            64,
            4,
            "fp16",
            "DXGI_FORMAT_R16G16_FLOAT",
            "passthrough_glsl_sampler.comp",
            "passthrough_sampler.json",
        ),
        (
            64,
            64,
            2,
            "fp16",
            "DXGI_FORMAT_R16_FLOAT",
            "passthrough_glsl_sampler_R16.comp",
            "passthrough_sampler_R16.json",
        ),
        (
            1,
            16,
            4,
            "fp16",
            "DXGI_FORMAT_R16G16_FLOAT",
            "passthrough_glsl_sampler_small_width.comp",
            "passthrough_sampler_small_width.json",
        ),
        (
            16,
            1,
            4,
            "fp16",
            "DXGI_FORMAT_R16G16_FLOAT",
            "passthrough_glsl_sampler_small_height.comp",
            "passthrough_sampler_small_height.json",
        ),
        (
            256,
            100,
            8,
            "fp16",
            "DXGI_FORMAT_R16G16B16A16_FLOAT",
            "passthrough_glsl_sampler_RGBA16.comp",
            "passthrough_sampler_RGBA16.json",
        ),
        (
            64,
            64,
            4,
            "u32",
            "DXGI_FORMAT_R32_UINT",
            "passthrough_R32_UINT.comp",
            "passthrough_R32_UINT.json",
        ),
        (
            32,
            32,
            4,
            "u32",
            "DXGI_FORMAT_R11G11B10_FLOAT",
            "passthrough_R11G11B10.comp",
            "passthrough_R11G11B10_FLOAT.json",
        ),
        (
            64,
            64,
            4,
            "u8",
            "DXGI_FORMAT_B8G8R8A8_UNORM",
            "passthrough_BGRA8.comp",
            "passthrough_B8G8R8A8_UNORM.json",
        ),
        (
            256,
            100,
            8,
            "fp16",
            "DXGI_FORMAT_R16G16B16A16_FLOAT",
            "passthrough_RGBA16.hlsl",
            "passthrough_RGBA16.json",
        ),
        (
            64,
            64,
            4,
            "fp16",
            "DXGI_FORMAT_R16G16_FLOAT",
            "passthrough_RG16.hlsl",
            "passthrough_R16G16_FLOAT.json",
        ),
        (
            64,
            64,
            4,
            "fp16",
            "DXGI_FORMAT_R16G16_FLOAT",
            "passthrough_glsl_sampler.hlsl",
            "passthrough_sampler.json",
        ),
        (
            64,
            64,
            2,
            "fp16",
            "DXGI_FORMAT_R16_FLOAT",
            "passthrough_glsl_sampler_R16.hlsl",
            "passthrough_sampler_R16.json",
        ),
        (
            1,
            16,
            4,
            "fp16",
            "DXGI_FORMAT_R16G16_FLOAT",
            "passthrough_glsl_sampler_small_width.hlsl",
            "passthrough_sampler_small_width.json",
        ),
        (
            16,
            1,
            4,
            "fp16",
            "DXGI_FORMAT_R16G16_FLOAT",
            "passthrough_glsl_sampler_small_height.hlsl",
            "passthrough_sampler_small_height.json",
        ),
        (
            256,
            100,
            8,
            "fp16",
            "DXGI_FORMAT_R16G16B16A16_FLOAT",
            "passthrough_glsl_sampler_RGBA16.hlsl",
            "passthrough_sampler_RGBA16.json",
        ),
        (
            64,
            64,
            4,
            "u32",
            "DXGI_FORMAT_R32_UINT",
            "passthrough_R32_UINT.hlsl",
            "passthrough_R32_UINT.json",
        ),
        (
            32,
            32,
            4,
            "u32",
            "DXGI_FORMAT_R11G11B10_FLOAT",
            "passthrough_R11G11B10.hlsl",
            "passthrough_R11G11B10_FLOAT.json",
        ),
        (
            64,
            64,
            4,
            "u8",
            "DXGI_FORMAT_B8G8R8A8_UNORM",
            "passthrough_BGRA8.hlsl",
            "passthrough_B8G8R8A8_UNORM.json",
        ),
    ],
)
def test_image_passthrough(
    sdk_tools,
    resources_helper,
    width,
    height,
    dsize,
    data_type,
    dxgi_format,
    shader,
    scenario,
):
    if shader.endswith(".hlsl") and sdk_tools.hlsl_compiler.path is None:
        pytest.skip("HLSL compiler not provided; skipping HLSL-dependent tests.")
    dds_file = sdk_tools.generate_dds_file(
        height,
        width,
        data_type,
        dsize,
        dxgi_format,
        "temp.dds",
    )

    sdk_tools.compile_shader(f"test_dds/{shader}", output="outputInput.spv")
    sdk_tools.run_scenario(f"test_dds/{scenario}")

    result_dds_path = resources_helper.get_testenv_path("output.dds")
    assert sdk_tools.compare_dds(dds_file, result_dds_path, data_type)


@pytest.mark.parametrize(
    "shader",
    [
        "test_dds/passthrough_depth.comp",
        "test_dds/passthrough_depth.hlsl",
    ],
)
def test_image_passthrough_d32_type(sdk_tools, resources_helper, numpy_helper, shader):
    if shader.endswith(".hlsl") and sdk_tools.hlsl_compiler.path is None:
        pytest.skip("HLSL compiler not provided; skipping HLSL-dependent tests.")

    def create_input(depth_values, n_pixels):
        depth_data = np.resize(np.array(depth_values, dtype=np.float32), n_pixels)
        stencil_data = np.zeros(n_pixels, dtype=np.uint32)

        # D32_SFLOAT_S8_UINT stores 64 bits per pixel: 32-bit float depth + 32-bit stencil/X24.
        packed = np.empty((n_pixels, 2), dtype=np.uint32)
        packed[:, 0] = depth_data.view(np.uint32)
        packed[:, 1] = stencil_data
        return packed.tobytes(), depth_data

    width, height, dsize = 16, 16, 8
    data, ref_output = create_input([0.25, 0.5, 0.75, 1.0], width * height)

    dds_file = sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        dsize,
        "DXGI_FORMAT_D32_FLOAT_S8X24_UINT",
        "depth.dds",
        data,
    )

    sdk_tools.compile_shader(shader, output="outputInput.spv")
    sdk_tools.run_scenario("test_dds/passthrough_depth.json")

    output_dds = resources_helper.get_testenv_path("output.dds")
    output_dds_npy = sdk_tools.convert_dds_to_npy(output_dds, "output.dds.npy", 4)

    output = numpy_helper.load(output_dds_npy, np.float32)
    assert np.array_equal(output.reshape(-1), ref_output)


def create_repeating_reference_output(size, pixels):
    n_copies = size // len(pixels)
    output = pixels * n_copies
    return np.array(output).astype(np.uint8)


@pytest.mark.parametrize(
    "width, height, dsize, data_type, dxgi_format, shader, scenario, ref_output",
    [
        (
            64,
            4,
            8,
            "fp16",
            "DXGI_FORMAT_R16G16B16A16_FLOAT",
            "access_float_border.comp",
            "color_border_float.json",
            create_repeating_reference_output(64 * 4 * 8, [0, 0, 0, 0, 0, 0, 0, 60]),
        ),
        (
            64,
            4,
            8,
            "fp16",
            "DXGI_FORMAT_R16G16B16A16_FLOAT",
            "access_float_border.comp",
            "custom_color_border_float.json",
            create_repeating_reference_output(64 * 4 * 8, [248, 91, 0, 0, 0, 0, 0, 60]),
        ),
        (
            64,
            4,
            4,
            "fp16",
            "DXGI_FORMAT_R8G8B8A8_SINT",
            "access_int_border.comp",
            "custom_color_border_int.json",
            create_repeating_reference_output(64 * 4 * 4, [20, 13, 110, 4]),
        ),
        (
            64,
            4,
            8,
            "fp16",
            "DXGI_FORMAT_R16G16B16A16_FLOAT",
            "access_float_border.hlsl",
            "color_border_float.json",
            create_repeating_reference_output(64 * 4 * 8, [0, 0, 0, 0, 0, 0, 0, 60]),
        ),
        (
            64,
            4,
            8,
            "fp16",
            "DXGI_FORMAT_R16G16B16A16_FLOAT",
            "access_float_border.hlsl",
            "custom_color_border_float.json",
            create_repeating_reference_output(64 * 4 * 8, [248, 91, 0, 0, 0, 0, 0, 60]),
        ),
    ],
)
@pytest.mark.skipif(
    platform.system() == "Darwin",
    reason="MoltenVK does not support VK_EXT_custom_border_color",
)
def test_border_access(
    sdk_tools,
    numpy_helper,
    resources_helper,
    width,
    height,
    dsize,
    data_type,
    dxgi_format,
    shader,
    scenario,
    ref_output,
):
    if shader.endswith(".hlsl") and sdk_tools.hlsl_compiler.path is None:
        pytest.skip("HLSL compiler not provided; skipping HLSL-dependent tests.")
    dds_file = sdk_tools.generate_dds_file(
        height,
        width,
        data_type,
        dsize,
        dxgi_format,
        "temp.dds",
    )

    sdk_tools.compile_shader(f"test_dds/{shader}", output="outputInput.spv")
    sdk_tools.run_scenario(f"test_dds/{scenario}")

    output_dds_file = resources_helper.get_testenv_path("output.dds")
    output_dds_npy_file = resources_helper.get_testenv_path("output.dds.npy")

    sdk_tools.convert_dds_to_npy(output_dds_file, output_dds_npy_file, 1)
    output_dds_npy = numpy_helper.load(output_dds_npy_file)

    assert output_dds_npy.tobytes() == ref_output.tobytes()


def test_invalid_duplicate_uid(sdk_tools):
    with pytest.raises(subprocess.CalledProcessError):
        sdk_tools.run_scenario(f"test_dds/invalid_duplicate_uid.json")
