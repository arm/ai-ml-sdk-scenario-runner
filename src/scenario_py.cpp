/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scenario_runner/scenario.hpp"
#include "scenario_runner/scenario_options.hpp"

#include "utils.hpp"

#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace py = pybind11;

namespace mlsdk::scenariorunner {
namespace {

template <typename Id> void bindResourceId(py::module_ &m, const char *name) {
    py::class_<Id>(m, name, "An immutable, hashable typed resource ID scoped to a scenario.")
        .def_property_readonly("value", &Id::value,
                               "Return the numeric identifier, which is meaningful only within its scenario.")
        .def(py::self == py::self) // NOLINT(misc-redundant-expression)
        .def(py::self != py::self) // NOLINT(misc-redundant-expression)
        .def("__hash__", [](Id id) { return std::hash<Id>{}(id); })
        .def("__repr__", [name](Id id) { return std::string{name} + "(" + std::to_string(id.value()) + ")"; });
}

py::buffer_info requireContiguousArray(const py::array &array) {
    if ((array.flags() & py::array::c_style) == 0) {
        throw py::value_error("Resource upload requires a C-contiguous NumPy array");
    }
    return array.request();
}

std::vector<int64_t> arrayShape(const py::buffer_info &buffer) {
    std::vector<int64_t> shape;
    shape.reserve(static_cast<size_t>(buffer.ndim));
    for (const auto dimension : buffer.shape) {
        shape.push_back(static_cast<int64_t>(dimension));
    }
    return shape;
}

size_t arraySizeBytes(const py::buffer_info &buffer) {
    return static_cast<size_t>(buffer.size) * static_cast<size_t>(buffer.itemsize);
}

py::dtype numpyDType(vk::Format format, bool allowPackedFormat) {
    vgfutils::numpy::DType dataType;
    if (allowPackedFormat && numComponentsFromVkFormat(format) != 1) {
        dataType = vgfutils::numpy::DType{'V', elementSizeFromVkFormat(format)};
    } else {
        dataType = getDTypeFromVkFormat(format);
    }

    std::string descriptor;
    if (dataType.byteorder != '\0') {
        descriptor.push_back(dataType.byteorder);
    }
    descriptor.push_back(dataType.kind);
    descriptor += std::to_string(dataType.itemsize);
    return py::dtype(descriptor);
}

std::vector<py::ssize_t> numpyShape(const std::vector<int64_t> &shape) {
    std::vector<py::ssize_t> result;
    result.reserve(shape.size());
    for (const auto dimension : shape) {
        if (dimension < 0) {
            throw std::runtime_error("Resource download returned a negative dimension");
        }
        result.push_back(static_cast<py::ssize_t>(dimension));
    }
    return result;
}

py::array copyToArray(const std::vector<std::byte> &data, const std::vector<int64_t> &shape, const py::dtype &dtype) {
    py::array array(dtype, numpyShape(shape));
    if (static_cast<size_t>(array.nbytes()) != data.size()) {
        throw std::runtime_error("Downloaded resource size does not match its shape and format");
    }
    std::memcpy(array.mutable_data(), data.data(), data.size());
    return array;
}

py::array downloadBuffer(const Scenario &scenario, BufferId id) {
    BufferData result;
    {
        py::gil_scoped_release release;
        result = scenario.download(id);
    }
    py::array_t<uint8_t> array(static_cast<py::ssize_t>(result.data.size()));
    std::memcpy(array.mutable_data(), result.data.data(), result.data.size());
    return array;
}

py::array downloadTensor(const Scenario &scenario, TensorId id) {
    TensorData result;
    {
        py::gil_scoped_release release;
        result = scenario.download(id);
    }
    if (!result.format.has_value()) {
        throw std::runtime_error("Downloaded tensor does not define a format");
    }
#ifdef VK_ARM_tensors2
    if (result.blockScaling) {
        throw py::value_error("Use download_tensor_data() to retrieve both planes of a block-scaled tensor");
    }
#endif
    return copyToArray(result.data, result.shape, numpyDType(result.format.value(), false));
}

py::array downloadImage(Scenario &scenario, ImageId id) {
    ImageData result;
    {
        py::gil_scoped_release release;
        result = scenario.download(id);
    }
    if (!result.format.has_value()) {
        throw std::runtime_error("Downloaded image does not define a format");
    }
    return copyToArray(result.data, result.shape, numpyDType(result.format.value(), true));
}

} // namespace
} // namespace mlsdk::scenariorunner

void pyInitScenario(py::module_ &m) {
    using namespace mlsdk::scenariorunner;

    bindResourceId<BufferId>(m, "BufferId");
    bindResourceId<ImageId>(m, "ImageId");
    bindResourceId<TensorId>(m, "TensorId");
    py::enum_<vk::NeuralAcceleratorStatisticsModeARM>(m, "NeuralAcceleratorStatisticsMode")
        .value("Disabled", vk::NeuralAcceleratorStatisticsModeARM::eDisabled)
        .value("Statistics0", vk::NeuralAcceleratorStatisticsModeARM::eStatistics0)
        .value("Statistics1", vk::NeuralAcceleratorStatisticsModeARM::eStatistics1);

    auto scenarioOptions = py::class_<ScenarioOptions>(m, "ScenarioOptions", "Configure scenario creation and output.");
    scenarioOptions.def(py::init<>())
        .def_readwrite("enable_pipeline_caching", &ScenarioOptions::enablePipelineCaching)
        .def_readwrite("clear_pipeline_cache", &ScenarioOptions::clearPipelineCache)
        .def_readwrite("fail_on_pipeline_cache_miss", &ScenarioOptions::failOnPipelineCacheMiss)
        .def_readwrite("enable_gpu_debug_markers", &ScenarioOptions::enableGPUDebugMarkers)
        .def_readwrite("capture_frame", &ScenarioOptions::captureFrame)
        .def_readwrite("enable_robustness_features", &ScenarioOptions::enableRobustnessFeatures)
        .def_readwrite("pipeline_cache_path", &ScenarioOptions::pipelineCachePath)
        .def_readwrite("neural_debug_database_dump_dir", &ScenarioOptions::neuralDebugDatabaseDumpDir)
        .def_readwrite("neural_statistics_dump_dir", &ScenarioOptions::neuralStatisticsDumpDir)
        .def_readwrite("graph_profiling_dump_dir", &ScenarioOptions::graphProfilingDumpDir)
        .def_readwrite("session_rams_dump_dir", &ScenarioOptions::sessionRAMsDumpDir)
        .def_readwrite("perf_counters_path", &ScenarioOptions::perfCountersPath)
        .def_readwrite("profiling_path", &ScenarioOptions::profilingPath)
        .def_readwrite("neural_statistics_mode", &ScenarioOptions::neuralStatisticsMode)
        .def_readwrite("disabled_extensions", &ScenarioOptions::disabledExtensions);
    py::dict scenarioOptionsAnnotations;
    scenarioOptionsAnnotations["enable_pipeline_caching"] = "bool";
    scenarioOptionsAnnotations["clear_pipeline_cache"] = "bool";
    scenarioOptionsAnnotations["fail_on_pipeline_cache_miss"] = "bool";
    scenarioOptionsAnnotations["enable_gpu_debug_markers"] = "bool";
    scenarioOptionsAnnotations["capture_frame"] = "bool";
    scenarioOptionsAnnotations["enable_robustness_features"] = "bool";
    scenarioOptionsAnnotations["pipeline_cache_path"] = "os.PathLike";
    scenarioOptionsAnnotations["neural_debug_database_dump_dir"] = "os.PathLike";
    scenarioOptionsAnnotations["neural_statistics_dump_dir"] = "os.PathLike";
    scenarioOptionsAnnotations["graph_profiling_dump_dir"] = "os.PathLike";
    scenarioOptionsAnnotations["session_rams_dump_dir"] = "os.PathLike";
    scenarioOptionsAnnotations["perf_counters_path"] = "os.PathLike";
    scenarioOptionsAnnotations["profiling_path"] = "os.PathLike";
    scenarioOptionsAnnotations["neural_statistics_mode"] = "NeuralAcceleratorStatisticsMode";
    scenarioOptionsAnnotations["disabled_extensions"] = "list[str]";
    scenarioOptions.attr("__annotations__") = scenarioOptionsAnnotations;

    py::class_<Scenario, std::unique_ptr<Scenario>>(
        m, "Scenario", "A built scenario that owns runtime resources and commands. It can be run repeatedly.")
        .def("run", py::overload_cast<int, bool>(&Scenario::run), "Execute the command sequence.", py::kw_only(),
             py::arg("repeat_count") = 1, py::arg("dry_run") = false, py::call_guard<py::gil_scoped_release>())
        .def("get_buffer_id", &Scenario::getBufferId, "Return the buffer ID associated with a JSON resource UID.",
             py::arg("uid"))
        .def("get_image_id", &Scenario::getImageId, "Return the image ID associated with a JSON resource UID.",
             py::arg("uid"))
        .def("get_tensor_id", &Scenario::getTensorId, "Return the tensor ID associated with a JSON resource UID.",
             py::arg("uid"))
        .def(
            "upload",
            [](Scenario &scenario, BufferId id, const py::array &array) {
                const auto buffer = requireContiguousArray(array);
                const BufferDataView view{buffer.ptr, arraySizeBytes(buffer)};
                py::gil_scoped_release release;
                scenario.upload(id, view);
            },
            "Copy a C-contiguous NumPy array into the buffer selected by ``id``.", py::arg("id"), py::arg("data"))
        .def(
            "upload",
            [](Scenario &scenario, TensorId id, const py::array &array) {
                const auto buffer = requireContiguousArray(array);
                const TensorDataView view{buffer.ptr, arraySizeBytes(buffer), arrayShape(buffer)};
                py::gil_scoped_release release;
                scenario.upload(id, view);
            },
            "Copy a C-contiguous NumPy array into the tensor selected by ``id``.", py::arg("id"), py::arg("data"))
        .def(
            "upload",
            [](Scenario &scenario, TensorId id, const TensorData &data) {
                const auto view = data.view();
                // Keep the GIL so Python setters cannot replace the borrowed payloads.
                scenario.upload(id, view);
            },
            "Copy tensor values and scales with their logical metadata.", py::arg("id"), py::arg("data"))
        .def(
            "download_tensor_data", [](const Scenario &scenario, TensorId id) { return scenario.download(id); },
            "Return TensorData with values, scales, and logical metadata.", py::arg("id"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "upload",
            [](Scenario &scenario, ImageId id, const py::array &array) {
                const auto buffer = requireContiguousArray(array);
                const ImageDataView view{buffer.ptr, arraySizeBytes(buffer), arrayShape(buffer), std::nullopt,
                                         /*mipLevels=*/1};
                py::gil_scoped_release release;
                scenario.upload(id, view);
            },
            "Copy one mip level from a C-contiguous NumPy array into the image selected by ``id``.", py::arg("id"),
            py::arg("data"))
        .def("download", &downloadBuffer, "Return the buffer contents as a ``uint8`` NumPy array.", py::arg("id"))
        .def("download", &downloadTensor, "Return tensor contents as a NumPy array derived from its format.",
             py::arg("id"))
        .def("download", &downloadImage,
             "Return image contents as a NumPy array derived from its format. Multi-component images use a packed "
             "dtype.",
             py::arg("id"));
}
