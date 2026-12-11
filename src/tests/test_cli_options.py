#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#
import subprocess

import pytest


@pytest.mark.parametrize(
    "value",
    [
        "3",
        "0x2",
        "0b10",
        "010",
        "2147483647",
        "0.2s",
        "1m10s",
        "1y13d2h",
        "1y2d3h10m5s",
        "loop",
    ],
)
def test_repeat_accepts_counts_durations_and_loop(scenario_runner, tmp_path, value):
    missing_scenario = tmp_path / "unused.json"
    result = subprocess.run(
        [scenario_runner.path, "--scenario", missing_scenario, "--repeat", value],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "Error while opening scenario file" in result.stderr
    assert missing_scenario.name in result.stderr


@pytest.mark.parametrize(
    "options",
    [
        ["--repeat"],
        ["--repeat="],
        ["--repeat=0"],
        ["--repeat=-1"],
        ["--repeat=2147483648"],
        ["--repeat=0s"],
        ["--repeat=-1s"],
        ["--repeat=1.5"],
        ["--repeat=1m2m"],
        ["--repeat=1s1h"],
        ["--repeat=1w"],
        ["--repeat=1h30"],
        ["--repeat=1e999s"],
        ["--repeat=18446744073709551615d"],
        ["--repeat=213503982334601d25216s"],
        ["--repeat=looop"],
        ["--repeat", "2", "--repeat", "loop"],
        ["--repeat-duration", "1"],
        ["--infinite-repeat"],
    ],
)
def test_repeat_rejects_invalid_arguments(scenario_runner, options):
    result = subprocess.run(
        [scenario_runner.path, "--scenario", "unused.json", *options],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "repeat" in result.stderr.lower()
    assert "Error while opening scenario file" not in result.stderr


def test_missing_scenario_preserves_existing_reports(scenario_runner, tmp_path):
    counters = tmp_path / "counters.json"
    profiling = tmp_path / "profiling.json"
    counters.write_bytes(b'{"previous": "counters"}\n')
    profiling.write_bytes(b'{"previous": "profiling"}\n')

    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        scenario_runner.run(
            "--scenario",
            tmp_path / "missing.json",
            "--perf-counters-dump-path",
            counters,
            "--profiling-dump-path",
            profiling,
        )

    assert "Error while opening scenario file" in exc_info.value.stderr
    assert counters.read_bytes() == b'{"previous": "counters"}\n'
    assert profiling.read_bytes() == b'{"previous": "profiling"}\n'


def test_graph_profiling_dump_dir_requires_existing_directory(
    scenario_runner, resources_helper
):
    scenario = resources_helper.get_scenario_path("test_shader/add_shader.json")
    invalid_dump_dir = resources_helper.get_testenv_path("missing_graph_profiling_dir")

    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        scenario_runner.run(
            "--scenario",
            scenario,
            "--emulation-layer-profiling-dump-dir",
            invalid_dump_dir,
        )

    assert "Invalid graph profiling dump directory:" in (exc_info.value.stderr or "")
