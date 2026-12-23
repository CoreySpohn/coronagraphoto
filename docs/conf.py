"""Sphinx configuration file."""

import os
from importlib.metadata import version as get_version

_docs = os.path.dirname(os.path.abspath(__file__))
# Executed pages import example_system from the docs folder.
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [_docs, os.environ.get("PYTHONPATH")])
)

project = "coronagraphoto"
copyright = "2026, Corey Spohn"
author = "Corey Spohn"
release = get_version("coronagraphoto")
version = ".".join(release.split(".")[:2])  # e.g. "1.0" from "1.0.1"

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_nb",
    "autoapi.extension",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinxcontrib.mermaid",
    "IPython.sphinxext.ipython_console_highlighting",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "skyscapes": ("https://skyscapes.readthedocs.io/en/latest/", None),
    "optixstuff": ("https://optixstuff.readthedocs.io/en/latest/", None),
    "yippy": ("https://yippy.readthedocs.io/en/latest/", None),
}

templates_path = ["_templates"]
exclude_patterns = ["_build", ".build", "Thumbs.db", ".DS_Store", "jupyter_execute"]

language = "en"

autoapi_dirs = ["../src"]
autoapi_ignore = ["**/*version.py"]
# hatch-vcs generates _version.py, which is excluded from the API docs above.
# AutoAPI still tries to resolve the producer-version imports of its modules.
suppress_warnings = ["autoapi.python_import_resolution"]
autodoc_typehints = "description"
# AutoAPI already indexes fields; Napoleon should render their descriptions only.
napoleon_use_ivar = True

myst_enable_extensions = ["amsmath", "dollarmath"]
myst_heading_anchors = 3
myst_fence_as_directive = ["mermaid"]

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
master_doc = "index"
html_title = "coronagraphoto - Coronagraphic Observation Simulator"
html_sidebars = {"posts/*": ["sbt-sidebar-nav.html"]}

html_theme_options = {
    "repository_url": "https://www.github.com/CoreySpohn/coronagraphoto",
    "repository_branch": "main",
    "use_repository_button": True,
    "show_toc_level": 2,
}
html_context = {
    "default_mode": "dark",
}
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
}
nb_execution_mode = "auto"  # Execute notebooks without stored outputs
nb_execution_timeout = 120  # Timeout per cell in seconds
nb_execution_raise_on_error = True  # Fail build on notebook errors
