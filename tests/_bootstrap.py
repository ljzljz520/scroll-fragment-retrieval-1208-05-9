"""Test bootstrap: make the workspace and bundled libs importable.

The environment runs CPython with ``-I`` (isolated mode), which ignores
PYTHONPATH, so every test entry point inserts the workspace root and the
vendored dependency directory explicitly before importing scroll_search.
"""

import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
PYLIBS = WORKSPACE / ".pylibs"

for path in (str(WORKSPACE), str(PYLIBS)):
    if path not in sys.path:
        sys.path.insert(0, path)
