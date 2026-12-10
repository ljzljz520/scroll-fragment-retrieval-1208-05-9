"""Bootstrap for restoration tests: workspace root + vendored deps."""

import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent.parent
PYLIBS = WORKSPACE / ".pylibs"

for path in (str(WORKSPACE), str(PYLIBS)):
    if path not in sys.path:
        sys.path.insert(0, path)
