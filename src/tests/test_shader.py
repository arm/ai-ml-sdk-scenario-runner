#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright 2024,2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#
import json
from pathlib import Path

import numpy as np
import pytest

"""Tests for shaders execution."""

pytestmark = pytest.mark.shaders


@pytest.mark.parametrize(
    "shader, numpy_type, shader_type",
    [
        ("test_shader/add_shader.comp", np.float32, "float"),
        ("test_shader/add_shader.comp", np.int8, "int8_t"),
        ("test_shader/add_shader.comp", np.int32, "uint"),
        ("test_shader/add_shader.hlsl", np.float32, "float"),
        ("test_shader/add_shader.hlsl", np.int16, "int16_t"),
        ("test_shader/add_shader.hlsl", np.int32, "uint"),
    ],
)
def test_single_shader_execution(
    sdk_tools,
    numpy_helper,
    shader,
    numpy_type,
    shader_type,
):
    if shader.endswith(".hlsl") and sdk_tools.hlsl_compiler.path is None:
        pytest.skip("HLSL compiler not provided; skipping HLSL-dependent tests.")
    input1 = numpy_helper.generate([10], dtype=numpy_type, filename="inBufferA.npy")
    input2 = numpy_helper.generate([10], dtype=numpy_type, filename="inBufferB.npy")

    sdk_tools.compile_shader(shader, {"TestType": shader_type})
    sdk_tools.run_scenario(
        "test_shader/add_shader.json", {"{DATA_SIZE}": str(input1.nbytes)}
    )

    result = numpy_helper.load("outBufferAdd.npy", numpy_type)
    assert np.array_equal(result, input1 + input2)


def test_single_shader_execution_with_robustness_features(
    sdk_tools,
    numpy_helper,
):
    input1 = numpy_helper.generate([10], dtype=np.float32, filename="inBufferA.npy")
    input2 = numpy_helper.generate([10], dtype=np.float32, filename="inBufferB.npy")

    sdk_tools.compile_shader("test_shader/add_shader.comp", {"TestType": "float"})
    sdk_tools.run_scenario(
        "test_shader/add_shader.json",
        {"{DATA_SIZE}": str(input1.nbytes)},
        options=["--enable-robustness-features"],
    )

    result = numpy_helper.load("outBufferAdd.npy", np.float32)
    assert np.array_equal(result, input1 + input2)


@pytest.mark.parametrize(
    "numpy_type",
    [
        np.int32,
    ],
)
def test_single_shader_execution_with_given_entry(
    sdk_tools,
    numpy_helper,
    numpy_type,
):
    input1 = numpy_helper.generate([10], dtype=numpy_type, filename="inBufferA.npy")
    input2 = numpy_helper.generate([10], dtype=numpy_type, filename="inBufferB.npy")

    path_to_spvasm = (
        Path(__file__).parent
        / "resources"
        / "spvasm"
        / "test_shader"
        / "add_shader_custom_entry.spvasm"
    )

    path_to_spv = sdk_tools.assemble_spirv(str(path_to_spvasm))

    sdk_tools.run_scenario(
        "test_shader/add_shader_with_custom_entry.json",
        {
            "{DATA_SIZE}": str(input1.nbytes),
            "{SPV}": json.dumps(path_to_spv.as_posix()),
        },
    )

    result = numpy_helper.load("outBufferAdd.npy", numpy_type)
    assert np.array_equal(result, input1 + input2)


@pytest.mark.parametrize(
    "shader",
    [
        "test_shader/add_shader.comp",
        "test_shader/add_shader.hlsl",
    ],
)
def test_chained_shaders_execution(sdk_tools, numpy_helper, shader):
    if shader.endswith(".hlsl") and sdk_tools.hlsl_compiler.path is None:
        pytest.skip("HLSL compiler not provided; skipping HLSL-dependent tests.")
    input1 = numpy_helper.generate([10], dtype=np.float32, filename="inBufferA.npy")
    input2 = numpy_helper.generate([10], dtype=np.float32, filename="inBufferB.npy")

    sdk_tools.compile_shader(shader, {"TestType": "float"})
    sdk_tools.run_scenario("test_shader/chained_shaders.json")

    result = numpy_helper.load("outBufferAdd2.npy", np.float32)
    assert np.array_equal(result, input1 + input2 + input2)


@pytest.mark.parametrize(
    "shader",
    [
        "test_shader/add_shader_with_push_constants.comp",
        "test_shader/add_shader_with_push_constants.hlsl",
    ],
)
def test_shader_push_constants_execution(sdk_tools, numpy_helper, shader):
    if shader.endswith(".hlsl") and sdk_tools.hlsl_compiler.path is None:
        pytest.skip("HLSL compiler not provided; skipping HLSL-dependent tests.")
    input1 = numpy_helper.generate([10], dtype=np.float32, filename="inBufferAA.npy")
    push_constants = numpy_helper.generate(10, dtype=np.float32, filename="data.npy")

    sdk_tools.compile_shader(shader)
    sdk_tools.run_scenario("test_shader/shader_push_constants.json")

    result = numpy_helper.load("outBufferAddPush.npy", np.float32)
    assert np.array_equal(result, input1 + push_constants)


@pytest.mark.parametrize(
    "shader",
    [
        "test_shader/add_shader_unstructured_push_constants.comp",
        "test_shader/add_shader_unstructured_push_constants.hlsl",
    ],
)
def test_shader_unstructured_push_constants_execution(sdk_tools, numpy_helper, shader):
    if shader.endswith(".hlsl") and sdk_tools.hlsl_compiler.path is None:
        pytest.skip("HLSL compiler not provided; skipping HLSL-dependent tests.")
    input1 = numpy_helper.generate([10], dtype=np.float32, filename="inBufferAA.npy")
    data = [1.0, 2.0, 3.0, 4.0, 0.1, 2.0, 4.0]
    push_constants = numpy_helper.generate(
        7, dtype=np.float32, filename="data.npy", data=data
    )

    expected = input1 + sum(push_constants[:4])
    expected *= push_constants[4]
    expected *= push_constants[5]
    expected *= push_constants[6]

    sdk_tools.compile_shader(shader)
    sdk_tools.run_scenario("test_shader/shader_unstructured_push_constants.json")

    result = numpy_helper.load("outBufferUnstructuredPush.npy", np.float32)
    np.testing.assert_array_almost_equal(result, expected, decimal=3)


def test_shader_build_options_execution(sdk_tools, numpy_helper):
    input1 = numpy_helper.generate([10], dtype=np.float32, filename="inBuffer.npy")

    sdk_tools.compile_shader(
        "test_shader/shader_build_opts.comp",
        compile_opts="-DCONSTANT_0=10.0 -DDIVIDE_BY_TWO",
    )

    sdk_tools.run_scenario("test_shader/shader_build_opts.json")
    result = numpy_helper.load("outBuffer.npy", np.float32)

    assert np.array_equal(result, (input1 + 10.0) / 2)


def test_shader_with_tensor_execution(sdk_tools, numpy_helper):
    input1 = numpy_helper.generate(
        [1, 10, 1, 1], dtype=np.int8, filename="inTensor.npy"
    )

    sdk_tools.compile_shader("test_shader/tensor_shader.comp")
    sdk_tools.run_scenario("test_shader/tensor_shader.json")

    result = numpy_helper.load("outTensor.npy")
    assert np.array_equal(result, input1 + 10)


@pytest.mark.parametrize(
    "shader",
    [
        "test_shader/tensor_shader_glsl_options.comp",
        "test_shader/tensor_shader_hlsl_options.hlsl",
    ],
)
def test_glsl_preprocessor_options(sdk_tools, shader):
    if shader.endswith(".hlsl") and sdk_tools.hlsl_compiler.path is None:
        pytest.skip("HLSL compiler not provided; skipping HLSL-dependent tests.")
    with pytest.raises(Exception):
        sdk_tools.compile_shader(shader)

    sdk_tools.compile_shader(shader, compile_opts="-DTEST_OPTION")


def test_hlsl_warnings_allow_compilation_and_loading(sdk_tools, tmp_path):
    if sdk_tools.hlsl_compiler.path is None:
        pytest.skip("HLSL compiler not provided; skipping HLSL-dependent tests.")

    source = tmp_path / "warning.hlsl"
    source.write_text(
        "#warning shader warning\n[numthreads(1,1,1)] void main() {}",
        encoding="utf-8",
    )
    output = tmp_path / "warning.spv"
    sdk_tools.hlsl_compiler.run("--input", source, "--output", output)
    assert output.stat().st_size > 0

    scenario = tmp_path / "warning.json"
    shader = {"uid": "test", "src": source.name, "type": "HLSL"}
    dispatch = {"shader_ref": "test", "rangeND": [1], "bindings": []}
    scenario.write_text(
        json.dumps(
            {
                "resources": [{"shader": shader}],
                "commands": [{"dispatch_compute": dispatch}],
            }
        ),
        encoding="utf-8",
    )
    sdk_tools.scenario_runner.run("--scenario", scenario, "--dry-run")
