JSON Test Description Specification
===================================

Notation
--------

The following section describes the notation in the Scenario Runner.

A class defines a structured type in C terms with typed parameters. The comma separates the typed parameters:

  .. code-block::

      my_class: {
          my_parameter1: its_type,
          my_parameter2: another_type
      }

  The previous example defines a class called my_class with two parameters,
  ``my_parameter1`` of type ``its_type``, and ``my_parameter2`` of type
  ``another_type``.

Parameter types can be regular types, for example, int, float, string, path, enum or boolean. Parameters can also be other user-defined classes. For class types that are defined later in the spec, the class name is prefixed with class. For
example:

  .. code-block::

      some_parameter: class some_new_type,
      some_new_type: {

      }

Arrays of items are wrapped in [] and lists of allowed types are separated with
``|``.

  .. code-block::

    my_array_of_ints: [int],
    my_array_of_things: [int | float]

In the previous example, each element in ``my_array_of_things`` is a union of int and float types but can also be a union of different classes.

Parameters that are optional have (default=value) postfix decoration on the
type. Parameters that are not optional are required to be specified in the JSON
file.

Parameters that have a limited set of allowed values are postfixed with =
followed by a | separated list of the allowed values. default values must match
existing allowed constraints. For example, to define an optional parameter than
can only be a value of red, green or blue, we do:

  .. code-block::

    my_parameter:string(default="red")=("red"|"green"|"blue")

Enumerations are similarly specified but without the "".

  .. code-block::

    my_enum_param:enum = (clockwise | counterclockwise)

Comments in the specification are inlined after //

  .. code-block::

    my_param:int // this param is used by things

Specification
-------------

.. note::
  * You can use absolute paths. If you do not use absolute paths, all paths are relative to the input scenario JSON file parent directory.
  * All parameters defined in the specification are required unless annotated as
    optional with default=

The root of the JSON file has two blocks.

.. code-block::

  root: {
      resources: [ class image | class tensor | class buffer | class raw_data |
                   class graph | class shader | class memory_barrier | class buffer_barrier |
                   class buffer_barrier | class tensor_barrier | class image_barrier
                   | class graph_constant ],
      commands: [ class dispatch_compute | class dispatch_fragment | class dispatch_vgf |
            class dispatch_data_graph | class dispatch_data_graph_binary | class dispatch_optical_flow |
            class pipeline_barrier | class frame_boundary ]
  }

``resources`` lists all the resources in the test case and each item in the
array can be any of the following types:

* :ref:`image`
* :ref:`tensor`
* :ref:`buffer`
* :ref:`raw_data`
* :ref:`graph`
* :ref:`shader`
* :ref:`Barriers`
* :ref:`graph_constant`

``commands`` lists all the commands in order of execution or dispatch:

.. note:: ``dispatch_graph``, ``dispatch_spirv_graph``, ``dispatch_barrier``, and
   ``mark_boundary`` remain accepted for backward compatibility, but are deprecated.
   Use ``dispatch_vgf``, ``dispatch_data_graph``, ``pipeline_barrier``, and
   ``frame_boundary`` instead.

* :ref:`dispatch_compute`
* :ref:`dispatch_fragment`
* :ref:`dispatch_vgf`
* :ref:`dispatch_data_graph`
* :ref:`dispatch_data_graph_binary`
* :ref:`dispatch_optical_flow`
* :ref:`pipeline_barrier`
* :ref:`frame_boundary`


Resources
^^^^^^^^^

image
"""""

The ``image`` resource has the following properties:

.. code-block::

  image: {
      uid:string, // globally unique identifier for the resource
      format:string, // string name of the VkFormat enum.
      dims:[int], // n-length array of sized for an n-dimension image
      shader_access:enum = (readonly|writeonly|readwrite|image_read) // type of access required by the shader/graph
      mips:int(default=1), // Total number of mip levels, including the base level.
      src:path(default=""), // optional path to the image file to initialize the resource from
      dst:path(default=""), // optional path to the image file to write contents to (post execution of commands)
      color_attachment:bool(default=false), // expose the image as a render target that can be bound as a color attachment
      min_filter:enum = (NEAREST|LINEAR) // sampler setting
      mag_filter:enum = (NEAREST|LINEAR) // sampler setting
      mip_filter:enum = (NEAREST|LINEAR) // sampler setting
      border_address_mode:enum = (CLAMP_EDGE|CLAMP_BORDER|REPEAT|MIRRORED_REPEAT) // sampler setting
      border_color:enum = (FLOAT_TRANSPARENT_BLACK|FLOAT_OPAQUE_BLACK|FLOAT_OPAQUE_WHITE|INT_TRANSPARENT_BLACK|INT_OPAQUE_BLACK|INT_OPAQUE_WHITE|INT_CUSTOM_EXT|FLOAT_CUSTOM_EXT) // sampler setting
      custom_border_color:[int|float], // length 4 array of integer or float values representing an RGBA color value for a custom border.
      memory_group, // optional memory group to share memory object between resources
      tiling:enum = (OPTIMAL|LINEAR), // optional "Tiling" arrangement info of the image resource
  }

For a complete list of VkFormat entries, see
https://www.khronos.org/registry/vulkan/specs/1.3-extensions/man/html/VkFormat.html
The ``format`` field is parsed from the scenario JSON and is then validated at
runtime against the requested usage, tiling, and Vulkan® driver capabilities.
For file-backed images, the supported source and destination formats are more
restricted.

The Scenario Runner currently supports the following image file types:

- ``.png`` input and output use ``VK_FORMAT_R8G8B8A8_UNORM`` only.
- ``.npy`` input is supported for images. The NumPy file must contain a
  4-dimensional NHWC array with shape ``[1, height, width, channels]``, and
  ``channels`` must match the component count implied by the image ``format``.
  Image export to ``.npy`` is not supported.
- ``.dds`` input and output require DX10 headers and 2D textures. Cube maps are
  not supported.
  For ``D32_FLOAT_S8X24_UINT`` input, the Scenario Runner preserves all supplied
  depth mip levels and discards stencil data. Set ``mips`` to at least the number
  of supplied levels. Only missing levels are generated, which requires
  support for linear-filtered blits with the selected format and tiling.

The following image formats are supported and have corresponding DDS equivalents:

``VK_FORMAT_R32G32B32A32_SFLOAT``, ``VK_FORMAT_R16G16B16A16_SFLOAT``,
``VK_FORMAT_R16G16B16A16_SINT``, ``VK_FORMAT_R16G16_SFLOAT``,
``VK_FORMAT_B10G11R11_UFLOAT_PACK32``, ``VK_FORMAT_D32_SFLOAT_S8_UINT``,
``VK_FORMAT_R8G8B8A8_UNORM``, ``VK_FORMAT_R8G8B8A8_SNORM``,
``VK_FORMAT_R8G8B8_SNORM``, ``VK_FORMAT_R8G8B8A8_SINT``,
``VK_FORMAT_R8G8B8_SINT``, ``VK_FORMAT_R8G8_UNORM``, ``VK_FORMAT_R8G8_UINT``,
``VK_FORMAT_R8G8_SINT``, ``VK_FORMAT_R8_UNORM``, ``VK_FORMAT_R8_SNORM``,
``VK_FORMAT_R32_UINT``, ``VK_FORMAT_R32_SFLOAT``, ``VK_FORMAT_R16_SFLOAT``,
``VK_FORMAT_R16_UINT``, ``VK_FORMAT_B8G8R8A8_UNORM``.

Additional image formats are available only when the Scenario Runner is built
with ``SCENARIO_RUNNER_EXPERIMENTAL_IMAGE_FORMAT_SUPPORT`` enabled, for example
via ``scripts/build.py --enable-experimental-image-format-support``:

``VK_FORMAT_R32G32_SFLOAT``, ``VK_FORMAT_R32G32_UINT``,
``VK_FORMAT_R32G32_SINT``, ``VK_FORMAT_R32G32B32A32_UINT``,
``VK_FORMAT_R32G32B32A32_SINT``, ``VK_FORMAT_R16G16B16A16_UNORM``,
``VK_FORMAT_R16G16B16A16_UINT``, ``VK_FORMAT_R16G16B16A16_SNORM``,
``VK_FORMAT_R16G16_UNORM``, ``VK_FORMAT_R16G16_UINT``,
``VK_FORMAT_R16G16_SNORM``, ``VK_FORMAT_R16G16_SINT``,
``VK_FORMAT_D32_SFLOAT``, ``VK_FORMAT_R8G8B8A8_SRGB``,
``VK_FORMAT_R8G8B8A8_UINT``, ``VK_FORMAT_R8G8_SNORM``,
``VK_FORMAT_R32_SINT``, ``VK_FORMAT_R16_UNORM``, ``VK_FORMAT_R16_SNORM``,
``VK_FORMAT_R16_SINT``, ``VK_FORMAT_R8_UINT``, ``VK_FORMAT_R8_SINT``,
``VK_FORMAT_D24_UNORM_S8_UINT``, ``VK_FORMAT_B8G8R8A8_SRGB``,
``VK_FORMAT_B8G8R8_UNORM``, ``VK_FORMAT_B8G8R8_SRGB``,
``VK_FORMAT_BC1_RGBA_UNORM_BLOCK``, ``VK_FORMAT_BC1_RGBA_SRGB_BLOCK``,
``VK_FORMAT_BC2_UNORM_BLOCK``, ``VK_FORMAT_BC2_SRGB_BLOCK``,
``VK_FORMAT_BC3_UNORM_BLOCK``, ``VK_FORMAT_BC3_SRGB_BLOCK``,
``VK_FORMAT_BC4_UNORM_BLOCK``, ``VK_FORMAT_BC4_SNORM_BLOCK``,
``VK_FORMAT_BC5_UNORM_BLOCK``, ``VK_FORMAT_BC5_SNORM_BLOCK``,
``VK_FORMAT_BC6H_UFLOAT_BLOCK``, ``VK_FORMAT_BC6H_SFLOAT_BLOCK``,
``VK_FORMAT_BC7_UNORM_BLOCK``, ``VK_FORMAT_BC7_SRGB_BLOCK``.

For the DDS container format itself, see the DX10 DDS description here:
https://docs.microsoft.com/en-us/windows/win32/direct3ddds/dx-graphics-dds-pguide.

tensor
""""""

The ``tensor`` resources have the following properties:

.. code-block::

  tensor: {
      uid:string, // globally unique identifier for the resource
      dims:[int], // n-length array of sizes for an n-dimension tensor
      format:string, // string name of the VkFormat enum.
      shader_access:enum = (readonly|writeonly|readwrite|image_read) // type of access required by the shader/graph
      src:path(default=""), // optional path to the NumPy file to initialize the resource from
      dst:path(default=""), // optional path to the NumPy file to write contents to (post execution of commands)
      memory_group, // optional memory group to share memory object between resources; when used, offset must be aligned to Vulkan® tensor memory alignment
      tiling:enum = (OPTIMAL|LINEAR), // optional "Tiling" arrangement info of the tensor resource
      block_scaling: { // optional block-scaled tensor metadata
          block_shape:[int], // nonempty array of positive block dimensions
          format:"E8M0", // scale format
          src:path, // scale .npy file for an input tensor
          dst:path, // scale .npy file for an output tensor
      },
  }

Numeric tensor dimensions must be positive integers no greater than
``9223372036854775807`` (the signed 64-bit maximum).

Supported formats for tensors are limited to a subset of the single channel
types defined in the VkFormat enum. Currently supported formats are:

``VK_FORMAT_R8_BOOL_ARM``, ``VK_FORMAT_R8_UINT``, ``VK_FORMAT_R8_SINT``,
``VK_FORMAT_R16_UINT``, ``VK_FORMAT_R16_SINT``, ``VK_FORMAT_R32_UINT``,
``VK_FORMAT_R32_SINT``, ``VK_FORMAT_R64_SINT``, ``VK_FORMAT_R16_SFLOAT``,
``VK_FORMAT_R32_SFLOAT``, ``VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM``,
``VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM``,
``VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM``.

.. note::
   For BFloat16 and the Float8 encodings, the Scenario Runner preserves
   the tensor payload bytes when reading and writing NumPy files instead of
   converting them to native NumPy floating-point scalar types.

.. _block-scaled-tensors:

Experimental block-scaled tensor schema
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A block-scaled tensor uses one scenario resource. When files are used, values
and scales have separate ``.npy`` files. Use ``src`` for input values and
``block_scaling.src`` for input scales. Use the matching ``dst`` fields for an
output.
``block_shape`` and the E8M0 scale ``format`` are required even for an
intermediate. Each block dimension must be positive and divide the matching
innermost tensor dimension. For example:

.. code-block:: json

   {
     "tensor": {
       "uid": "input_0_ref",
       "dims": [2, 32],
       "format": "VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM",
       "shader_access": "readonly",
       "src": "input-0.npy",
       "tiling": "LINEAR",
       "block_scaling": {
         "block_shape": [32],
         "format": "E8M0",
         "src": "input-0_scale.npy"
       }
     }
   }

Ordinary tensors accept the FP8 value formats
``VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM`` and
``VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM``.

The parser also recognizes the following value-format names:
``VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM``,
``VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM``,
``VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM``, and
``VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM``.

Host file I/O preserves encoded MXFP values and E8M0 scales in separate files.
The files use ``<V1`` for E4M3FN values and E8M0 scales, and ``|u1`` for
E5M2, MXINT8, FP4, and FP6 values. FP4 and FP6 values stay packed: two FP4
values occupy one byte, and four FP6 values occupy three bytes. The value file's
last dimension counts bytes; ``block_shape`` determines the scale file's shape.
The logical tensor shape and value format stay in the resource metadata.

Runtime support requires ``VK_ARM_tensors2`` with ``tensorBlockScaled``,
FP8, FP6, FP4, or MXINT8 values with E8M0 scales, concrete positive shapes,
and ``[32]`` blocks.
Scaled tensors default to ``"tiling": "LINEAR"``. Explicit optimal tiling,
scaled alias groups and standalone Workload Library graph dispatch are unsupported.
C++ and Python transfers and paired JSON input/output are supported.

To allow for memory aliasing, the following object is needed in each resource:
.. code-block::

  struct MemoryGroup {
      id:string, // unique string defining the shared memory object
      offset:int(default=0), // byte offset within the shared memory group. Must be aligned to the buffer's VkMemoryRequirements::alignment
  }

.. note::
   When using ``memory_group`` with a non-zero ``offset``, the offset must satisfy Vulkan® memory alignment requirements. The offset must be a multiple of the ``VkMemoryRequirements::alignment`` returned by the Vulkan® driver for each resource bound at that offset. Failure to meet this requirement will result in a runtime error during resource setup.

buffer
""""""

The ``buffer`` resources map to Storage Buffers in Vulkan®:

.. code-block::

  buffer: {
      uid:string, // globally unique identifier for the resource
      size:int, // total size of buffer in bytes
      shader_access:enum = (readonly|writeonly|readwrite) // type of access required by the shader/graph
      src:path(default=""), // optional path to the NumPy file to initialize the resource from
      dst:path(default=""), // optional path to the NumPy file to write contents to (post execution of commands)
      memory_group, // optional memory group to share memory object between resources; when used, offset must be aligned to Vulkan® buffer memory alignment
  }

Buffers do not have a format and it is up to the shader to interpret the data
in the correct manner.

.. important::
   When aliasing multiple buffers within a ``memory_group``, each buffer's ``offset`` must be aligned to the maximum ``VkMemoryRequirements::alignment`` across all resources in that group. Unaligned buffer memory bindings at non-zero offsets will cause device memory binding failures and runtime errors.

raw_data
""""""""

The ``raw_data`` represents some data in host memory that is fed to the
dispatches via means other than standard resource binding mechanisms for
example, push constants, specialization constants, or a data-graph pipeline
binary.

.. code-block::

  raw_data: {
      uid:string, // globally unique identifier for the resource
      src:path, // path to the data file
  }

shader
""""""

The ``shader`` resource references a SPIR-V™, GLSL, or HLSL shader file. The runner
loads the GLSL or HLSL and compiles it to SPIR-V™ before handing it to the Vulkan®
Runtime.

.. code-block::

  shader: {
      uid:string, // globally unique identifier for the resource
      src:path, // path to a shader source file
      entry:string(default="main"), // entry point into the shader
      type: enum = (GLSL | SPIR-V | HLSL), // Type of shader source to expect
      stage: enum(default=compute) = (compute | vertex | fragment), // shader stage
      build_options:string(default=""), // Preprocessor definitions for GLSL or HLSL
      include_dirs:[string](default=[]), // shader include directories
      push_constants_size:int(default=0), // Size in bytes of the push constants used by the shader. Must be a multiple of 4
      specialization_constants: [class specialization_constant](default=), // n-dimension array
  }

If ``stage`` is omitted, the shader is treated as a compute shader. Use
``vertex`` and ``fragment`` for shader resources referenced by
``dispatch_fragment``.

For GLSL and HLSL, ``build_options`` accepts whitespace-separated preprocessor
definitions of the form ``-DNAME`` or ``-DNAME=value``. For example, use
``"-DTILE_SIZE=16 -DUSE_BIAS"``. The ``+D`` prefix is also accepted.
Other compiler flags are rejected.

Relative paths in ``src`` and ``include_dirs`` are resolved against the parent
directory of the input scenario JSON file. Absolute paths are used without
modification.

.. code-block::

  specialization_constant: {
      id: int,    // id of the specialization constant in the shader
      value: int|float // float or integer value to set the constant to
  }

graph
"""""

The ``graph`` resource is loaded from a VGF file via the
SDK parser API.

.. code-block::

  graph: {
      uid:string, // globally unique identifier for the resource
      src:path, // path to the VGF file to initialize the resource from
      specialization_constants_map: [class specialization_constant_map](default=), // array containing all the specialization constants referenced within a graph.
      shader_substitutions:[class shader_substitutions](default=) // array containing all the shaders to substitute within the graph.
      push_constants_size:int(default=0), // Size in bytes of the push constants used in the graph. Must be a multiple of 4
  }

The specialization constant map allows to map specialization constants to
multiple shaders within a graph.

.. code-block::

  specialization_constant_map: {
      specialization_constants:[specialization_constant], // array of specialization constants id-value pair
      shader_target:string // name of the shader node in the graph on which to apply the constants
  }

.. _shader_substitutions:

The ``shader_substitutions`` parameter is an array of shader_substitution objects. Each shader_substitution describes a placeholder shader node in the
graph that will be substituted with an actual shader implementation. The shader
substitution occurs during graph parsing and before graph compilation.

.. code-block::

  shader_substitutions: {
      {
          shader_ref: string, // reference to the shader resource (by UID) to use for the substitution
          target: string, // name of the placeholder shader node in the graph to replace
      }
  }

Barriers
""""""""

The barrier type resources represents memory, image, tensor and buffer barriers in Vulkan® which are inserted
by the pipeline_barrier command. You must ensure that implicit barriers are disabled for the target pipeline in
the corresponding dispatch command.

.. code-block::

  memory_barrier: {
      uid:string, // globally unique identifier for the resource
      src_access:enum(compute_shader_write|compute_shader_read|graph_write|graph_read|memory_write|memory_read), // memory access type from the source
      dst_access:enum(compute_shader_write|compute_shader_read|graph_write|graph_read|memory_write|memory_read), // memory access type from the destination
      src_stage:[enum(graph|compute|graphics|all)], // source pipeline stages
      dst_stage:[enum(graph|compute|graphics|all)], // destination pipeline stages
  }

.. code-block::

  buffer_barrier: {
      uid:string, // globally unique identifier for the resource
      buffer_resource:string, // reference to the buffer resource
      size:int // total size of the buffer affected by this barrier in bytes
      src_access:enum(compute_shader_write|compute_shader_read|graph_write|graph_read|memory_write|memory_read), // memory access type from the source
      dst_access:enum(compute_shader_write|compute_shader_read|graph_write|graph_read|memory_write|memory_read), // memory access type from the destination
      src_stage:[enum(graph|compute|graphics|all)], // source pipeline stages
      dst_stage:[enum(graph|compute|graphics|all)], // destination pipeline stages
      offset:int(default=0), // the offset in bytes into the backing memory for the buffer affected by this barrier
  }

.. code-block::

  image_barrier: {
      uid:string, // globally unique identifier for the resource
      src_access:enum(compute_shader_write|compute_shader_read|graph_write|graph_read|memory_write|memory_read), // memory access type from the source
      dst_access:enum(compute_shader_write|compute_shader_read|graph_write|graph_read|memory_write|memory_read), // memory access type from the destination
      old_layout:enum = (general|tensor_aliasing|undefined), // the old image layout in an image layout transition
      new_layout:enum = (general|tensor_aliasing|undefined), // the new image layout in an image layout transition
      image_resource:string, // reference to the image resource
      subresource_range: class subresource_range // the subresource range within the image affected by this barrier
      src_stage:[enum(graph|compute|graphics|all)], // source pipeline stages
      dst_stage:[enum(graph|compute|graphics|all)], // destination pipeline stages
  }

The subresource_range resource maps the image subresources of an image affected by an image barrier:

.. code-block::

  subresource_range: {
      base_mip_level:int (default=0), // the first mipmap level accessible to view
      level_count:int (default=1), // number of mipmap levels accessible
      base_array_layer:int (default=0), // the first array layer accessible to view
      layer_count:int (default=1) // the number of array layers accessible
  }

.. code-block::

  tensor_barrier: {
      uid:string, // globally unique identifier for the resource
      tensor_resource:string, // reference to the tensor resource
      src_access:enum(compute_shader_write|compute_shader_read|graph_write|graph_read|memory_write|memory_read), // memory access type from the source
      dst_access:enum(compute_shader_write|compute_shader_read|graph_write|graph_read|memory_write|memory_read), // memory access type from the destination
      src_stage:[enum(graph|compute|graphics|all)], // source pipeline stages
      dst_stage:[enum(graph|compute|graphics|all)], // destination pipeline stages
  }

graph_constant
""""""""""""""""

The ``graph_constant`` resources have the following properties:

.. code-block::

  graph_constant: {
      uid:string, // globally unique identifier for the resource
      dims:[int], // n-length array of sizes for an n-dimension constant tensor
      format:string, // string name of the VkFormat enum
      src:path, // path to the NumPy file with constant data
  }

- ``dims`` must contain positive integers; up to 6 dimensions are supported.
- ``format`` should follow the same single-channel constraints described for
  tensors (for example, VK_FORMAT_R8_SINT, VK_FORMAT_R16_SFLOAT, and similar).

Commands
^^^^^^^^

``Commands`` are executed in order of appearance in the JSON file. Initial
implementation will execute in-order with no overlap.

dispatch_compute
""""""""""""""""

The ``dispatch_compute`` command dispatches a compute shader to execute.

.. code-block::

  dispatch_compute: {
      shader_ref: string, // reference to the shader resource
      push_data_ref: string(default=""), // reference to raw_data resource containing the push_constants data
      rangeND: [int], // 3-dimension dispatch range expressed as number of local workgroups per dimension
      bindings: [class binding] // array of bindings mapping a resource reference to a descriptor set and id
      implicit_barrier:boolean(default=true) // inclusion of implicit memory barrier
  }

While ``push_constants`` can technically support other stages, we focus on
a single ``push_constant`` buffer for the compute stage only.

.. code-block::

  binding: {
      set: int, // descriptor set id
      id: int, // descriptor id in the set
      resource_ref: string // nonempty named reference to the resource to bind
      lod: int // Optional. Bind only this image mip level; when omitted, bind the full mip chain.
      descriptor_type:enum(default=VK_DESCRIPTOR_TYPE_AUTO) = (VK_DESCRIPTOR_TYPE_AUTO|VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), // descriptor type for the resource in current dispatch. Needed only when descriptor type cannot be correctly inferred
  }

Binding ``set``, ``id`` and optional ``lod`` must be integers from 0 to ``4294967295``
(the unsigned 32-bit maximum).

dispatch_fragment
"""""""""""""""""

The ``dispatch_fragment`` command dispatches a fullscreen fragment pipeline. This command is typically used for blit-like passes that need fragment output compression, or for fragment workloads that read/write storage buffers, storage images, or tensors.

.. code-block::

  dispatch_fragment: {
      debug_name: string(default=fragment_shader_ref), // optional command debug name
      vertex_shader_ref: string, // reference to the vertex shader resource
      fragment_shader_ref: string, // reference to the fragment shader resource
      bindings: [class binding], // bindings accessible to the fragment pipeline
      color_attachment_refs: [string | class fragment_attachment_ref], // optional images bound as color attachments
      render_extent: [int, int], // optional explicit extent (required when no color attachments are provided)
      push_data_ref: string(default=""), // reference to raw_data resource containing push constant data
      implicit_barrier:boolean(default=true) // inclusion of implicit memory barrier
  }

  fragment_attachment_ref: {
      resource_ref: string, // reference to the image resource
      lod: int(default=0) // optional mip level to render to
  }

At least one of ``color_attachment_refs`` or ``render_extent`` must be present. When ``color_attachment_refs`` is provided, each entry must reference an image resource configured for color-attachment usage; the dimensions of the first attachment determine the render extent. Attachment entries may either be a plain resource reference string or a ``fragment_attachment_ref`` object when a specific mip level must be targeted. If no color attachments are required—for example, when only storage buffers, storage images, or tensors are touched by the fragment shader—you must supply ``render_extent`` to describe the output dimensions of the fullscreen draw.

Bindings use the same structure as compute commands, meaning fragment shaders can consume buffers, tensors, storage images, and sampled images declared elsewhere in the scenario.

dispatch_vgf
""""""""""""

The ``dispatch_vgf`` command dispatches a compiled graph using the proposed
ML extensions for Vulkan®.

VGF dispatches without shape inference or deferred alias layouts record through
workload-lib. Dispatches with inferred shapes or tensor/image alias groups retain
the existing direct execution path during the migration. This also applies when
their bound resources share such an alias group with another dispatch. Executor
selection happens before resource setup; workload-lib errors do not switch paths.

With workload-lib execution, ``implicit_barrier`` controls the memory barrier
after the whole VGF dispatch. Disabling it leaves synchronization with subsequent
commands to the scenario. Workload-lib still records dependencies between VGF
segments according to their executable settings.

.. code-block::

  dispatch_vgf: {
      graph_ref: string, // reference to the graph resource
      data_graph_binaries: [class data_graph_binary](default=), // optional external binary selection by VGF segment
      push_constants: [class push_constant_map](default=), // mappings between push constants data and the target shader node.
      bindings: [class binding] // array of bindings mapping a resource reference to a descriptor set and id. These bindings describe the inputs and outputs to the graph.
      implicit_barrier:boolean(default=true) // inclusion of implicit memory barrier
      shader_substitutions: [class shader_substitutions](default=) // array containing all the shaders to substitute within the graph
  }

  push_constant_map: {
      push_data_ref: string, // reference to raw_data resource containing the push_constants data
      shader_target: string, // name of the shader node in the graph to apply the push constants to
  }

  data_graph_binary: {
      segment_id: integer, // unique zero-based graph-segment index in the VGF model sequence
      binary_ref: string, // raw_data resource containing the binary
      pipeline_identifier: [integer](default=), // optional producer-supplied byte selector
      use_application_storage: boolean(default=false) // keep mapped bytes until pipeline destruction
  }

A VGF graph module marked for an external data-graph binary requires a matching
``data_graph_binaries`` entry. Other graph modules may also use an external binary.

The ``shader_substitutions`` field uses the same :ref:`shader_substitutions structure <shader_substitutions>` as graph resources.

Substitutions are matched to individual shader modules by name. A matching substitution
replaces that module, even if it has embedded code. Modules without a matching
substitution use their embedded code.

dispatch_data_graph
"""""""""""""""""""

The ``dispatch_data_graph`` command dispatches a SPIR-V™-only graph using a
SPIR-V™ shader module referenced via ``graph_ref``. It supports standard
descriptor ``bindings`` and optional ``graph_constants`` that provide constant
tensor data to the SPIR-V™ pipeline.

.. code-block::

  dispatch_data_graph: {
      graph_ref: string, // reference to the SPIR-V™ shader resource
      bindings: [class binding], // resource-to-descriptor set/id mappings
      graph_constants: [string](default=[]), // list of graph_constant resource UIDs
      implicit_barrier:boolean(default=true) // inclusion of implicit memory barrier
  }

.. note:: ``graph_ref`` must reference a ``shader`` resource with ``type`` set to ``SPIR-V``. GLSL is not supported for this command.

dispatch_data_graph_binary
""""""""""""""""""""""""""

The ``dispatch_data_graph_binary`` command dispatches a standalone graph from
a precompiled :ref:`raw_data` resource.

.. code-block::

  dispatch_data_graph_binary: {
      binary_ref: string, // raw_data resource containing the binary
      bindings: [class binding], // resource-to-descriptor set/id mappings
      pipeline_identifier: [integer](default=), // optional producer-supplied byte selector
      use_application_storage: boolean(default=false), // keep mapped bytes until pipeline destruction
      implicit_barrier:boolean(default=true) // inclusion of implicit memory barrier
  }

For a multi-pipeline binary, supply the producer's ``pipeline_identifier`` as
byte values (0-255). It may be omitted for a single-pipeline binary.

For both binary-backed dispatch forms, ``VK_ARM_data_graph_binaries`` is
required. Scenario Runner treats binary payloads as opaque and passes no
separate graph or specialization constants. Binary-backed pipelines do not use
Vulkan® pipeline caches, so ``--fail-on-pipeline-cache-miss`` is unsupported;
``--pipeline-caching`` still applies to other pipelines. With
``use_application_storage: true``, the mapped binary must remain unchanged
until its pipeline is destroyed.

dispatch_optical_flow
"""""""""""""""""""""

The ``dispatch_optical_flow`` command dispatches the optical-flow pipeline.
It consumes a search image and a template image, and writes motion vectors to
an output image. Optional bindings can supply input hints and receive matching
cost output.

``template_image`` is connected to Vulkan® ``OPTICAL_FLOW_INPUT_ARM`` and
``search_image`` to ``OPTICAL_FLOW_REFERENCE_ARM``. A flow vector ``(u, v)`` at
template pixel ``(x, y)`` points to search pixel ``(x + u, y + v)``. Components
are horizontal and vertical displacement in input-image pixels, independent of
``grid_size``. For forward flow from frame ``tm1`` to frame ``t``, bind ``tm1``
as the template and ``t`` as the search image. Hints use the same convention.
See the `Vulkan® optical-flow specification
<https://docs.vulkan.org/spec/latest/chapters/VK_ARM_data_graph/graphs.html#graphs-opticalflow>`_.

.. code-block::

  dispatch_optical_flow: {
      width: int, // dispatch width in pixels (must be >= 1)
      height: int, // dispatch height in pixels (must be >= 1)
      grid_size: enum = (1x1|2x2|4x4|8x8), // corresponds to VkDataGraphOpticalFlowGridSizeFlagBitsARM
      performance_level: enum(default=medium) = (unknown|slow|medium|fast), // corresponds to VkDataGraphOpticalFlowPerformanceLevelARM
      execution_flags: [enum(disable_temporal_hints|input_unchanged|reference_unchanged|input_is_previous_reference|reference_is_previous_input)](default=[]), // optional execution flags
      mean_flow_l1_norm_hint: int(default=0), // 0 (no hint) through max(width, height), inclusive
      implicit_barrier:boolean(default=true), // inclusion of implicit memory barrier
      bindings: class optical_flow_bindings // image bindings for optical-flow inputs and outputs
  }

  optical_flow_bindings: {
      search_image: class image_binding, // required search image (Vulkan REFERENCE)
      template_image: class image_binding, // required template image (Vulkan INPUT)
      output_image: class image_binding, // required binding for motion-vector output
      hint_motion_vectors: class image_binding(default=), // optional binding for hint motion vectors
      output_cost: class image_binding(default=) // optional binding for cost output
  }

  image_binding: {
      id: int, // scenario binding index
      set: int, // scenario set index
      resource_ref: string, // named reference to the image resource to bind
      lod: int(default=0) // mip level for this optical-flow image
  }

``width``, ``height``, ``grid_size``, and ``bindings`` are required.
Within ``bindings``, ``search_image``, ``template_image``, and ``output_image``
are required. Optional ``execution_flags`` values must be unique.

The key under ``bindings`` determines the image's optical-flow role.
``set`` and ``id`` are required by the shared binding schema and do not select
Vulkan® descriptor locations for this command. ``resource_ref`` identifies the
image and ``lod`` selects its mip level (default 0). Other fields, including
``descriptor_type``, are not allowed.

pipeline_barrier
""""""""""""""""

The ``pipeline_barrier`` command dispatches memory, image and buffer barriers.

.. code-block::

  pipeline_barrier: {
      image_barrier_refs:[string] (default=[]), // array of image barrier uids
      tensor_barrier_refs:[string] (default=[]), // array of tensor barrier uids
      memory_barrier_refs:[string] (default=[]), // array of memory barrier uids
      buffer_barrier_refs:[string] (default=[]) // array of buffer barrier uids
  }

frame_boundary
""""""""""""""

The ``frame_boundary`` command defines the end of a 'frame' and explicitly submits
JSON commands in the frame. Tools can use this information to identify frames and
capture targeted resources specified in the command options. The end of a 'frame'
implicitly marks the start of the next frame.

.. code-block::

  frame_boundary: {
      resources:[string] // array of named references to the resources to capture
  }


Examples
--------

Example resource descriptors:

.. code-block::

  "resources": [
      "image": {
          "uid": "InputColorBuffer0",
          "dims": [256, 256],
          "mips": "false",
          "format": "VK_FORMAT_R8G8B8A8_SRGB",
          "src": "./color.dds",
          "dst": "",
          "shader_access": "readonly",
          "border_color": "INT_TRANSPARENT_BLACK"
       },
      "tensor": {
          "uid": "intermediate0",
          "dims" : [256,256],
          "data_type": "VK_FORMAT_R32_SFLOAT",
          "shader_access": "readwrite",
      },
      "tensor": {
          "uid": "weights0",
          "dims" : [10,10],
          "data_type": "VK_FORMAT_R32_SFLOAT",
          "src": "./weights.npy",
          "shader_access": "readonly",
      }
  ]

Shader modules that are used in dispatch commands can be defined as resources.
They can have associated ``push_constants`` which are also provided via
``raw_data`` resource definitions.

Shader resource example:

.. code-block::

  "raw_data": {
      "uid": "prep_push_constants",
      "src": "./prep_pc.npy"
  },
  "shader": {
      "uid": "prep_shader_8x8",
      "src": "preprocess.glsl",
      "type": "GLSL",
      "push_constants_size": 16,
      "specialization_constants": [
          {
              id: 0,
              value: 8
          },
          {
              id: 1,
              value: 8
          }
      ]
      //...
  }

You can load complete graphs via the VGF Library Decoder. The complete graphs are specified as
VGF files. For some use cases, you should substitute placeholder shader
nodes in the graph for specific shaders.

.. code-block::

  "graph": {
      "uid": "graph_file"
      "src": "./graph_file.vgf",
      "shader_substitutions" : [
          {"shader_ref":"prep_shader", "target": "tfl_custom_pre_node"}
          {"shader_ref":"post_shader", "target": "tfl_custom_post_node"}
      ],
      //...
  }

The behavior of the scenario is defined with the ``Commands`` section. These
commands are processed in order of appearance in the file.

.. code-block::

  "commands" : [
      "dispatch_compute": {
          "shader_ref": "degamma_shader",
          "push_data_ref": "gamma_consts",
          "bindings": [
              {"set": 0, "id": 0, "resource_ref":"InputColorBuffer0"},
              {"set": 0, "id": 1, "resource_ref":"intermediate0"}
          ],
          "rangeND": [32, 32]
      },
      "dispatch_vgf": {
          "graph_ref": "NN_graph",
          "bindings": [
              {"set": 0, "id": 0, "resource_ref":"intermediate0"},
              {"set": 0, "id": 1, "resource_ref":"vectors"},
              {"set": 0, "id": 2, "resource_ref":"depth"},
              {"set": 0, "id": 3, "resource_ref":"upscaled0"}
          ]
      },
      "dispatch_compute": {
          "shader_ref": "post_shader",
          "push_data_ref: "inv_projection",
          "bindings": [
              {"set": 0, "id": 0, "resource_ref":"upscaled0"},
              {"set": 0, "id": 1, "resource_ref":"result0"},
          ],
          "rangeND": [64, 64]
      }
  ]

You can use the ``frame_boundary`` command to signal the completion of a frame and explicitly
submit all commands in this frame.

.. code-block::

        "commands": [
            {
                "dispatch_compute": {
                    "bindings": [
                        {
                            "id": 0,
                            "set": 0,
                            "resource_ref": "inBufferA"
                        },
                        {
                            "id": 1,
                            "set": 0,
                            "resource_ref": "inBufferB"
                        },
                        {
                            "id": 2,
                            "set": 1,
                            "resource_ref": "outBufferAdd"
                        }
                    ],
                    "rangeND": [10],
                    "shader_ref": "add_shader"
                }
            },
            {
                "frame_boundary":{
                    "resources": [
                      "inBufferA",
                      "inBufferB"
                    ]
                }
            }
        ],
        "resources": [
            {
                "shader": {
                    "src": "path/to/add_shader.spv",
                    "type": "SPIR-V",
                    "uid": "add_shader"
                }
            },
            {
                "buffer": {
                    "shader_access": "readonly",
                    "size": 40,
                    "src": "path/to/inBufferA.npy",
                    "uid": "inBufferA"
                }
            },
            {
                "buffer": {
                    "shader_access": "readonly",
                    "size": 40,
                    "src": "path/to/inBufferB.npy",
                    "uid": "inBufferB"
                }
            },
            {
                "buffer": {
                    "dst": "path/to/outBufferAdd.npy",
                    "shader_access": "readwrite",
                    "size": 40,
                    "uid": "outBufferAdd"
                }
            }
        ]
