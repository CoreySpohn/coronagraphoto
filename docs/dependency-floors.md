# Dependency floors

The lower bounds in `pyproject.toml` are the oldest versions that the tests are run with. They
are tested on Python 3.12, the oldest Python that coronagraphoto accepts. The same tests also run
with the newest pre-releases. To install the oldest versions in a checkout of the repository:

```bash
uv pip install --resolution lowest-direct -e ".[test]" --override .github/sibling-pins.txt
```

`.github/sibling-pins.txt` names a commit of each sibling library whose lower bound is not on
PyPI. It is empty when PyPI has them all.
