Usage
=====

.. include:: ../generated/README.md
    :parser: myst_parser.sphinx_
    :start-after: ## Usage
    :end-before: ## Install from source with pip

.. include:: install_from_source.inc
    :parser: rst

.. include:: ../generated/README.md
    :parser: myst_parser.sphinx_
    :start-after: targets through CMake.
    :end-before: ## Known Limitations

.. literalinclude:: ../generated/scenario_runner_help.txt
    :language: text


.. include:: neural_statistics.inc

Repeating a scenario
--------------------

.. code-block:: sh

    ./scenario-runner --scenario scenario.json --repeat 5
    ./scenario-runner --scenario scenario.json --repeat 1m10s
    ./scenario-runner --scenario scenario.json --repeat loop

Replace ``scenario.json`` with the path to your scenario. Use a positive whole
number for a count, a positive duration such as ``1m10s`` for one minute and
ten seconds, or ``loop`` to repeat until Ctrl+C. The runner defaults to one
iteration. ``--dry-run`` overrides the repeat setting and performs one dry run.

Duration units are years (``y``, 365 days), days (``d``), hours (``h``), minutes
(``m``), and seconds (``s``). Use each unit at most once, from largest to smallest,
with no spaces, as in ``1y13d2h``. Seconds may be fractional, as in ``0.2s``.

With infinite or timed repeats, each iteration overwrites the configured output,
profiling, and performance-counter files. After a completed iteration, those
files contain the latest results. Performance-counter files also retain the
original setup measurements. Iteration numbering restarts each run.
The runner reports no aggregate measurements, averages, or total run count across
iterations.

Timed repeats measure elapsed time starting after setup and any wait for a key
press. The duration includes each iteration's cache, profiling, statistics, and
output writes. The runner checks the time after each iteration finishes writing,
so the final iteration can run past the requested duration.

With RenderDoc active, ``--capture-frame`` captures each iteration.
If you press Ctrl+C during infinite or timed repeats, the runner finishes the
current iteration, including its writes, and exits without pausing.

Profiling workload execution
----------------------------

For workload-lib-backed VGF execution, timestamp pairs and debug labels surround
individual executable dispatches. Reports retain dispatch/segment names and
segment order, including compute and graph segments. Each graph uses the data
graph timestamp stage; each compute segment uses the compute shader stage.

Workload dependency barriers precede the executable hooks. Final image-layout
restoration and Scenario Runner's optional whole-workload barrier follow the
last segment's end timestamp. These commands are outside the segment query
pairs. Segment timings therefore describe stage-based dispatch intervals, not
complete workload latency or the cost of uploads, downloads and synchronization.
Exact values depend on device scheduling and timestamp precision.

Counted repeats reuse query indices and report each iteration separately. Disabling
timestamp profiling records no timestamp queries; graph-session memory reporting
remains available independently.

``--enable-gpu-debug-markers`` enables debug labels independently of timestamp
profiling. VGF executable labels use ``dispatch-name/segment-name`` in execution
order. Each label encloses its executable's timestamp pair when profiling is enabled.

Profiling memory usage
----------------------

With ``--profiling-dump-path``, each graph executable has a ``Memory Usage``
entry. ``Session memory [bytes]`` is the sum of its session allocation sizes
across all bind points and objects, including neural-statistics allocations
when enabled. It excludes bound scenario resources and workload intermediate
resources. Repeating execution does not multiply this value. For VGF executions,
entries use the same dispatch/segment names as runtime profiling and follow
segment order, omitting compute segments.

.. _scenario-usage-memory-aliasing:

Resource memory aliasing
------------------------

It is useful for some resources to share the same underlying memory. Sharing memory allows resources to share inputs or outputs between shaders and VGF workloads.

To enable the resource memory aliasing feature, in the scenario json file, a tensor must have a ``memory_group`` field with the ``id`` contained inside naming the unique memory object that the resources will use. Only one resource in a single ``memory_group`` can have a ``src`` file. There is also an optional ``offset`` field that can be used to specify the byte offset into the memory object used by the resource. If the ``offset`` field is not specified, the offset defaults to 0 bytes.

The following example shows you how to set up a tensor resource that aliases an image resource. This example performs no calculations. The input image data is read and saved to the ``output.npy`` file. If the image has padding added to its data, the image padding is discarded when saving to the NumPy file.

.. code-block:: json

  {
      "commands": [],
      "resources": [
          {
              "image": {
                  "shader_access": "readonly",
                  "dims": [ 1, 64, 10, 1 ],
                  "format": "VK_FORMAT_R32_SFLOAT",
                  "src": "input.dds",
                  "uid": "input_image",
                  "memory_group": {
                      "id": "group0"
                  }
              }
          },
          {
              "tensor": {
                  "shader_access": "writeonly",
                  "dims": [ 1, 10, 64, 1 ],
                  "format": "VK_FORMAT_R32_SFLOAT",
                  "dst": "output.npy",
                  "uid": "output_tensor",
                  "memory_group": {
                      "id": "group0"
                  }
              }
          }
      ]
  }

The following example shows how to have two buffer resources alias the same memory, where one buffer resource contains the first 128 bytes of the memory and the other buffer resource contains the second 128 bytes of the memory.

.. code-block:: json

  {
      "commands": [],
      "resources": [
          {
              "buffer": {
                  "shader_access": "readwrite",
                  "size": 256,
                  "src": "inBuffer.npy",
                  "uid": "inBuffer",
                  "memory_group": {
                      "id": "memoryGroup0"
                  }
              }
          },
          {
              "buffer": {
                  "shader_access": "readwrite",
                  "size": 128,
                  "dst": "outBuffer0.npy",
                  "uid": "outBuffer0",
                  "memory_group": {
                      "id": "memoryGroup0"
                  }
              }
          },
          {
              "buffer": {
                  "shader_access": "readwrite",
                  "size": 128,
                  "dst": "outBuffer1.npy",
                  "uid": "outBuffer1",
                  "memory_group": {
                      "id": "memoryGroup0",
                      "offset": 128
                  }
              }
          }
      ]
  }

The following example is a more realistic usage of the memory aliasing feature. The example has a preprocessing shader which has images as its input and output. The example then uses this image output as the input for a VGF dispatch, which has tensors for its input and output. The image outputs of the preprocessing shader stage are then aliased to tensors which are used as input of the VGF dispatch stage.

.. code-block:: json

  {
    "commands": [
      {
        "dispatch_compute": {
          "bindings": [
            { "set": 0, "id": 0, "resource_ref": "input_image" },
            { "set": 0, "id": 1, "resource_ref": "output_image" }
          ],
          "shader_ref": "image_shader",
          "rangeND": [64, 64, 1]
        }
      },
      {
        "dispatch_vgf": {
          "bindings": [
            { "set": 0, "id": 2, "resource_ref": "input_tensor" },
            { "set": 0, "id": 3, "resource_ref": "output_tensor" }
          ],
          "shader_ref": "tensor_vgf",
          "rangeND": [64, 64, 1]
        }
      }
    ],
    "resources": [
      {
        "shader": {
          "uid": "image_shader",
          "src": "imageShader.spv",
          "type": "SPIR-V"
        }
      },
      {
        "graph": {
          "uid": "tensor_vgf",
          "src": "tensorVgf.vgf"
        }
      },
      {
        "image": {
          "uid": "input_image",
          "dims": [1, 64, 64, 1],
          "shader_access": "image_read",
          "format": "VK_FORMAT_R16G16B16A16_SFLOAT"
        }
      },
      {
        "image": {
          "uid": "output_image",
          "dims": [1, 64, 64, 1],
          "mips": false,
          "format": "VK_FORMAT_R16G16B16A16_SFLOAT",
          "shader_access": "writeonly",
          "memory_group": {
            "id": "group0"
          }
        }
      },
      {
        "tensor": {
          "uid": "input_tensor",
          "dims": [1, 64, 64, 4],
          "format": "VK_FORMAT_R16_UINT",
          "shader_access": "readwrite",
          "memory_group": {
            "id": "group0"
          }
        }
      },
      {
        "tensor": {
          "uid": "output_tensor",
          "dims": [1, 64, 64, 4],
          "format": "VK_FORMAT_R16_UINT",
          "shader_access": "readwrite",
          "dst": "outputTensor.npy"
        }
      }
    ]
  }

For this example, the scenario runner automatically inserts a memory barrier between the shader and graph dispatches. The memory barrier allows the output image data to be correctly shared with the "input_tensor" resource. Only single component data types are allowed in NumPy files, therefore, you can use the VK_FORMAT_R16_UINT type and multiplying the innermost "dims" value by 4 to approximate the VK_FORMAT_R16G16B16A16_SFLOAT type that the images use.

In general, the innermost dimension of the tensor must match the number of components of the image data type. The size of the tensor data type must also match the size of the image data type component.

Using ML Emulation and Validation layers for Vulkan®
----------------------------------------------------

You can use the ML Emulation Layer for Vulkan® to enable the Scenario Runner to run on platforms which do not support the Tensor and Graph Vulkan® extensions. However, you must have already built the ML Emulation Layer for Vulkan®. To enable the ML Emulation Layer for Vulkan® on Linux, set the following environment variables:

.. code-block::

    LD_LIBRARY_PATH=path/to/build/sw/vulkan-ml-emulation-layer/build/graph/:path/to/build/sw/vulkan-ml-emulation-layer/build/tensor/:$LD_LIBRARY_PATH
    VK_LAYER_PATH=path/to/build/sw/vulkan-ml-emulation-layer/build/graph/:path/to/build/sw/vulkan-ml-emulation-layer/build/tensor/
    VK_INSTANCE_LAYERS=VK_LAYER_ML_Graph_Emulation:VK_LAYER_ML_Tensor_Emulation

To check for correct usage of the Scenario Runner's Vulkan® API calls, you can use the Vulkan® Validation Layers. To enable the Vulkan® Validation Layers on Linux, set the following environment variables:

.. code-block::

    LD_LIBRARY_PATH={PATH_TO_VALIDATION_LAYERS}/build:$LD_LIBRARY_PATH
    VK_LAYER_PATH={PATH_TO_VALIDATION_LAYERS}/build/layers
    VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
