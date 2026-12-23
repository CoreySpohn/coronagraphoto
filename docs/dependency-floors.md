# Dependency floors

The lower bounds in `pyproject.toml` are checked with Python 3.12 and
`uv pip install --resolution lowest-direct -e ".[test,docs,dev]"`, applying
`.github/sibling-pins.txt` as `--override`. Build dependencies are also checked
at their exact lower bounds using `--build-constraint`.

`.github/sibling-pins.txt` lists sibling libraries that are installed from a pinned source
commit while their release is pending; it is empty when PyPI covers every declared floor, and
the canary uses the same overrides as CI. The hwoutils 4.0.0, optixstuff 8.0.0, orbix 7.0.0,
skyscapes 7.0.0, jaxedith 5.0.0, physicaloptix 5.0.0 and yippy 5.0.0 floors name the next
releases of those libraries; they are pinned to their branches until PyPI carries them, and
each pin is deleted once its release is published.

| Group | Dependency | Lower bound |
| --- | --- | --- |
| Build | hatchling | 1.26.3 |
| Build | hatch-fancy-pypi-readme | 24.1.0 |
| Build | hatch-vcs | 0.4.0 |
| Runtime | astropy | 6.1 |
| Runtime | chargedup | 0.1.0 |
| Runtime | equinox | 0.13.2 |
| Runtime | jax | 0.8.1 |
| Runtime | jaxtyping | 0.3.3 |
| Runtime | numpy | 2.1.2 |
| Runtime | hwoutils | 4.0.0 |
| Runtime | optixstuff | 8.0.0 |
| Runtime | orbix | 7.0.0 |
| Runtime | priorities | 0.3.0 |
| Runtime | skyscapes | 7.0.0 |
| Dev | pre-commit | 3.5.0 |
| Docs | sphinx | 7.2.6 |
| Docs | myst-nb | 1.0.0 |
| Docs | sphinx-book-theme | 1.1.0 |
| Docs | sphinx-autoapi | 3.0.0 |
| Docs | sphinxcontrib-mermaid | 0.9.2 |
| Docs | ipython | 8.18.1 |
| Docs | matplotlib | 3.11 |
| Docs | eyepiece | 0.16.0 |
| Docs | hwostyle | 1.4.0 |
| Docs | jaxedith | 5.0.0 |
| Docs | yippy | 5.0.0 |
| Test | pytest | 7.3.2 |
| Test | hypothesis | 6.79.1 |
| Test | pytest-xdist | 2.5 |
| Test | pytest-testmon | 2.0.7 |
| Test | pytest-markdown-docs | 0.5.0 |
| Test | pytest-timeout | 1.3.1 |
| Test | pytest-fail-slow | 0.1.0 |
| Test | lod_unit | 1.8.0 |
| Test | packaging | 23.1 |
| Test | jaxedith | 5.0.0 |
| Test | physicaloptix | 5.0.0 |
| Test | yippy | 5.0.0 |

The NumPy and pytest-markdown-docs bounds match the lowest versions selected
by the all-extras resolution (2.1.2 and 0.5.0). The other non-sibling direct
dependencies resolve exactly to the bounds above. Tests run one file per
pytest process with warnings treated as errors; the scheduled canary selects
the `not slow` tier.
