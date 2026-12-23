#!/usr/bin/env python3
"""Launch the local source tree, preferring its project virtual environment."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    local = Path(__file__).resolve().parent / ".venv"
    python = local / "bin" / "python"
    if python.is_file() and Path(sys.prefix).resolve() != local.resolve():
        os.execv(str(python), [str(python), *sys.argv])

    from disolig.cli import main

    sys.exit(main())
