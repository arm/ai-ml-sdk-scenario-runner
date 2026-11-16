#
# SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#
# Scenario Runner project config
SR_project = "Scenario Runner"
copyright = "2022-2026, Arm Limited and/or its affiliates <open-source-office@arm.com>"
author = "Arm Limited"
git_repo_tool_url = "https://gerrit.googlesource.com/git-repo"

# Set home project name
project = SR_project

rst_epilog = """
.. |SR_project| replace:: %s
.. |git_repo_tool_url| replace:: %s
""" % (
    SR_project,
    git_repo_tool_url,
)

# Enabled extensions
extensions = [
    "breathe",
    "sphinx_rtd_theme",
    "sphinx.ext.autosectionlabel",
    "myst_parser",
    "sphinxcontrib.plantuml",
]

# Disable superfluous warnings
suppress_warnings = [
    "sphinx.ext.autosectionlabel.*",
    "myst.xref_missing",
    "myst.header",
]

# Breathe Configuration
breathe_projects = {"ScenarioRunner": "../generated/xml"}
breathe_default_project = "ScenarioRunner"
breathe_domain_by_extension = {"h": "c"}

# Enable RTD theme
html_theme = "sphinx_rtd_theme"

tags.add("WITH_BASE_MD")

plantuml_output_format = "svg_img"

# Contain long API declarations and wrap inline identifiers.
html_static_path = ["_static"]
html_css_files = ["css/api-reference.css"]
