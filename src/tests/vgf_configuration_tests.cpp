/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "vgf_configuration.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace {
using namespace mlsdk::scenariorunner;

TEST(VgfConfiguration, SelectsFirstPushPayloadForTargetOrNoUpdate) {
    const std::vector<ResolvedPushConstantMap> updates{
        {RawDataId{0}, "first"}, {RawDataId{1}, "second"}, {RawDataId{2}, "first"}};
    EXPECT_EQ(getGraphPushData(updates, "first"), RawDataId{0});
    EXPECT_EQ(getGraphPushData(updates, "second"), RawDataId{1});
    EXPECT_FALSE(getGraphPushData(updates, "absent"));
    EXPECT_FALSE(getGraphPushData({}, "first"));
}
} // namespace
