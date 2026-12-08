#
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#
import json
import sys

import numpy as np
import pytest


@pytest.fixture
def scaled(sr):
    if not hasattr(sr.TensorInfo, "block_scaling"):
        pytest.skip("Requires VK_ARM_tensors2 headers")
    info = sr.TensorInfo()
    info.debug_name = "scaled"
    info.shape = [64]
    info.format = sr.Format.R8Float8E4M3Arm
    info.tiling = sr.Tiling.Linear
    scaling = sr.BlockScalingInfo()
    scaling.block_shape = [32]
    info.block_scaling = scaling
    return info


def test_scaled_tensor_round_trip(sr, scaled):
    builder = sr.ScenarioBuilder()
    tensor_id = builder.add_tensor(scaled)
    scenario = builder.build()
    data = sr.TensorData()
    data.shape = [64]
    data.format = scaled.format
    data.block_scaling = scaled.block_scaling
    data.data = np.arange(64, dtype=np.uint8)
    data.scales = np.array([126, 129], dtype=np.uint8)
    scenario.upload(tensor_id, data)
    output = scenario.download_tensor_data(tensor_id)
    np.testing.assert_array_equal(output.data, data.data)
    np.testing.assert_array_equal(output.scales, data.scales)
    assert output.shape == [64]
    assert output.format == scaled.format
    assert output.block_scaling.block_shape == [32]
    assert output.block_scaling.format == scaled.block_scaling.format
    with pytest.raises(ValueError, match="download_tensor_data"):
        scenario.download(tensor_id)
    # Darwin cross-module exception translation can discard the C++ diagnostic.
    with pytest.raises(
        RuntimeError,
        match=None if sys.platform == "darwin" else "block scaling metadata",
    ):
        scenario.upload(tensor_id, data.data)


def test_scaled_json_retains_one_uid_and_writes_both_files(sr, scaled, tmp_path):
    values = np.arange(64, dtype=np.uint8)
    scales = np.array([126, 129], dtype=np.uint8)
    np.save(tmp_path / "values.npy", values.view("V1"))
    np.save(tmp_path / "scales.npy", scales.view("V1"))
    path = tmp_path / "scenario.json"
    path.write_text(
        json.dumps(
            {
                "resources": [
                    {
                        "tensor": {
                            "uid": "input",
                            "dims": [64],
                            "shader_access": "readonly",
                            "tiling": "LINEAR",
                            "format": "VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM",
                            "src": str(tmp_path / "values.npy"),
                            "block_scaling": {
                                "block_shape": [32],
                                "format": "E8M0",
                                "src": str(tmp_path / "scales.npy"),
                            },
                        }
                    },
                    {
                        "tensor": {
                            "uid": "scaled",
                            "dims": [64],
                            "shader_access": "writeonly",
                            "tiling": "LINEAR",
                            "format": "VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM",
                            "dst": str(tmp_path / "values_out.npy"),
                            "block_scaling": {
                                "block_shape": [32],
                                "format": "E8M0",
                                "dst": str(tmp_path / "scales_out.npy"),
                            },
                        },
                    },
                ],
                "commands": [],
            }
        )
    )
    scenario = sr.ScenarioJsonFactory.make(path)
    tensor_id = scenario.get_tensor_id("scaled")
    output = scenario.download_tensor_data(scenario.get_tensor_id("input"))
    np.testing.assert_array_equal(output.data, values)
    np.testing.assert_array_equal(output.scales, scales)
    scenario.upload(tensor_id, output)
    scenario.run()
    np.testing.assert_array_equal(
        np.load(tmp_path / "values_out.npy").view(np.uint8), values
    )
    np.testing.assert_array_equal(
        np.load(tmp_path / "scales_out.npy").view(np.uint8), scales
    )


def test_scaled_tensor_requires_device_feature(sr, scaled):
    builder = sr.ScenarioBuilder()
    builder.add_tensor(scaled)
    options = sr.ScenarioOptions()
    options.disabled_extensions = ["VK_ARM_tensors2"]
    with pytest.raises(
        RuntimeError,
        match=None if sys.platform == "darwin" else "capabilities required",
    ):
        builder.build(options=options)
