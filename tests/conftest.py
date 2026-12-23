"""Plugins and settings that every test of coronagraphoto runs under."""

import importlib.util
import os

from hypothesis import settings

# Released hwoutils versions may not include every plugin yet.
pytest_plugins = [
    name
    for name in (
        "hwoutils.testbudget.plugin",
        "hwoutils.internal_refs",
        "hwoutils.precision_guard",
        "hwoutils.leaves_contract",
    )
    if importlib.util.find_spec(name.removesuffix(".plugin")) is not None
]

# Drawn shapes are programs, so the quick tier draws the same examples every run: the
# unique-program count the CI gate compares must not move with the hypothesis seed.
settings.register_profile("quick", max_examples=25, deadline=None, derandomize=True)
settings.register_profile("nightly", max_examples=200, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))
