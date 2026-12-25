# Dependency floors

The lower bounds in `pyproject.toml` are the oldest versions that the tests are run with. A
scheduled job installs them on Python 3.12 and runs the `not slow` tests, one file for each
pytest process, with warnings treated as errors:

```bash
uv pip install --resolution lowest-direct -e ".[test]" --override .github/sibling-pins.txt
```

`.github/sibling-pins.txt` names a commit for each sibling library whose release is pending, and
is empty when PyPI has them all. A second job runs the same tests with the newest pre-releases.
