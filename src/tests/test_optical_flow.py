#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#
import json
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.optical_flow


def _generate_hint_motion_vectors(numpy_helper, height, width):
    numpy_helper.generate(
        [1, height, width, 2], dtype=np.float16, filename="input_mv.npy"
    )


def _assert_outputs(resources_helper):
    output_flow = resources_helper.get_testenv_path("output_flow.dds")
    output_cost = resources_helper.get_testenv_path("output_cost.dds")
    assert output_flow.is_file()
    assert output_cost.is_file()
    assert output_flow.stat().st_size > 0
    assert output_cost.stat().st_size > 0


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Optical flow is not supported on Darwin"
)
def test_optical_flow_png(sdk_tools, resources_helper, numpy_helper, request):
    width, height = 64, 64
    out_w, out_h = 16, 16

    input_data = np.arange(width * height * 4, dtype=np.uint8).reshape(
        (height, width, 4)
    )
    sdk_tools.generate_png_file(height, width, "input_search.png", input_data.tobytes())
    sdk_tools.generate_png_file(
        height, width, "input_template.png", input_data[::-1].tobytes()
    )

    _generate_hint_motion_vectors(numpy_helper, out_h, out_w)

    profiling_path = resources_helper.get_testenv_path("profiling.json")
    sdk_tools.run_scenario(
        "test_optical_flow/optical_flow_png.json",
        options=["--profiling-dump-path", profiling_path],
    )
    profiling_data = json.loads(profiling_path.read_text(encoding="utf-8"))
    memory_usages = profiling_data["Memory Usage"]
    assert len(memory_usages) == 1
    assert memory_usages[0]["Command name"] == "dispatch_optical_flow"
    if request.config.getoption("--emulation-layer"):
        assert memory_usages[0]["Session memory [bytes]"] > 0
    _assert_outputs(resources_helper)


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Optical flow is not supported on Darwin"
)
def test_optical_flow_template_to_search_vectors(
    sdk_tools, resources_helper, numpy_helper
):
    texture = np.random.default_rng(0).integers(0, 256, (32, 32), dtype=np.uint8)
    template = np.repeat(np.repeat(texture, 4, axis=0), 4, axis=1)
    template = np.repeat(template[..., np.newaxis], 4, axis=2)
    search = np.roll(template, shift=(-4, 8), axis=(0, 1))
    sdk_tools.generate_png_file(128, 128, "input_template.png", template.tobytes())
    sdk_tools.generate_png_file(128, 128, "input_search.png", search.tobytes())

    profiling_path = resources_helper.get_testenv_path("profiling.json")
    sdk_tools.run_scenario(
        "test_optical_flow/optical_flow_direction.json",
        options=["--repeat=2", "--profiling-dump-path", profiling_path],
    )
    timestamps = json.loads(profiling_path.read_text(encoding="utf-8"))["Timestamps"]
    assert [
        (entry["Iteration"], entry["Command type"], entry["Command name"])
        for entry in timestamps
    ] == [
        (1, "DataGraphDispatch", "dispatch_optical_flow"),
        (2, "DataGraphDispatch", "dispatch_optical_flow"),
    ]
    output = resources_helper.get_testenv_path("output_flow.dds")
    converted = sdk_tools.convert_dds_to_npy(output, "output_flow.npy", 2)
    flow = numpy_helper.load(converted, np.float16).reshape(32, 32, 2)

    np.testing.assert_allclose(
        np.median(flow[8:-8, 8:-8], axis=(0, 1)), (8, -4), atol=1, rtol=0
    )


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Optical flow is not supported on Darwin"
)
def test_optical_flow_dds(sdk_tools, resources_helper, numpy_helper):
    width, height = 64, 64
    out_w, out_h = 16, 16

    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_search.DDS",
    )
    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_template.DDS",
    )

    _generate_hint_motion_vectors(numpy_helper, out_h, out_w)

    sdk_tools.run_scenario("test_optical_flow/optical_flow_dds.json")
    _assert_outputs(resources_helper)


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Optical flow is not supported on Darwin"
)
def test_optical_flow_search_image_lod_invalid(sdk_tools, numpy_helper):
    width, height = 64, 64
    out_w, out_h = 16, 16

    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_search.DDS",
    )
    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_template.DDS",
    )

    _generate_hint_motion_vectors(numpy_helper, out_h, out_w)

    with pytest.raises(subprocess.CalledProcessError):
        sdk_tools.run_scenario("test_optical_flow/optical_flow_search_lod_invalid.json")


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Optical flow is not supported on Darwin"
)
@pytest.mark.parametrize(
    ("uid", "change", "problem"),
    [
        pytest.param(
            "input_hint_mv",
            {"format": "VK_FORMAT_R16_UINT"},
            "format",
            id="hint_format",
        ),
        pytest.param(
            "output_flow", {"shader_access": "readonly"}, "usage", id="output_access"
        ),
        pytest.param(
            "input_search",
            {"dims": [1, 64, 64, 2]},
            "no supported tiling",
            id="non_2d_extent",
        ),
    ],
)
def test_optical_flow_rejects_incompatible_image(
    sdk_tools, resources_helper, uid, change, problem
):
    path = resources_helper.prepare_scenario("test_optical_flow/optical_flow_png.json")
    scenario = json.loads(path.read_text(encoding="utf-8"))
    for resource in scenario["resources"]:
        image = resource["image"]
        image.pop("src", None)  # Dry-run setup only needs the image descriptors.
        if image["uid"] == uid:
            image.update(change)
    path.write_text(json.dumps(scenario), encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError) as error:
        sdk_tools.scenario_runner.run("--scenario", path, "--dry-run")
    assert uid in error.value.stderr
    assert (
        problem in error.value.stderr.lower()
        or "No supported tiling" in error.value.stderr
    )


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Optical flow is not supported on Darwin"
)
def test_optical_flow_search_image_lod_valid(sdk_tools, resources_helper, numpy_helper):
    width, height = 128, 128
    out_w, out_h = 16, 16

    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_search.DDS",
    )
    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_template.DDS",
    )

    _generate_hint_motion_vectors(numpy_helper, out_h, out_w)

    sdk_tools.run_scenario("test_optical_flow/optical_flow_search_lod_valid.json")
    _assert_outputs(resources_helper)


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Optical flow is not supported on Darwin"
)
def test_optical_flow_lod_all_bindings(sdk_tools, resources_helper, numpy_helper):
    width, height = 128, 128
    out_w, out_h = 32, 32

    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_search.DDS",
    )
    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_template.DDS",
    )

    _generate_hint_motion_vectors(numpy_helper, out_h, out_w)

    sdk_tools.run_scenario("test_optical_flow/optical_flow_lod_all_bindings.json")
    _assert_outputs(resources_helper)


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Optical flow is not supported on Darwin"
)
def test_optical_flow_lod_mixed_bindings(sdk_tools, resources_helper):
    width, height = 128, 128

    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_search.DDS",
    )
    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_template.DDS",
    )

    sdk_tools.run_scenario("test_optical_flow/optical_flow_lod_mixed_bindings.json")
    _assert_outputs(resources_helper)


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Optical flow is not supported on Darwin"
)
def test_optical_flow_mips_no_lod_control(sdk_tools, resources_helper, numpy_helper):
    width, height = 128, 128
    out_w, out_h = 32, 32

    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_search.DDS",
    )
    sdk_tools.generate_dds_file(
        height,
        width,
        "uint8",
        4,
        "DXGI_FORMAT_R8G8B8A8_UNORM",
        "input_template.DDS",
    )

    _generate_hint_motion_vectors(numpy_helper, out_h, out_w)

    sdk_tools.run_scenario("test_optical_flow/optical_flow_mips_no_lod.json")
    _assert_outputs(resources_helper)
