.. Keep this subsection in sync with README.md; its source-build target is a separate documentation page.

Install from source with pip
----------------------------

From the repository root, install the package with:

.. code-block:: bash

    pip install .

This command builds the host executable and Python bindings, then installs the
resulting Python package. Ensure the prerequisites listed in
:ref:`Building Scenario Runner from source <Building the ML SDK Scenario Runner>`
are installed and the repository dependencies have been initialized.

Sequential wheel builds reuse native libraries and tools in a shared CMake
tree under ``build/pip/<platform>/<build-type>``. Python binding objects are kept
in separate ABI directories, and Python discovery is refreshed for each build.
Linux manylinux builds use their own platform directory instead of reusing
host-built artifacts. Changing native build options still rebuilds affected
targets through CMake.
