#!/usr/bin/env python
"""Legacy entrypoint: forwards to `train.py` in the repository root."""
from __future__ import print_function

import os
import subprocess
import sys


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_py = os.path.join(root, "train.py")
    raise SystemExit(subprocess.call([sys.executable, train_py] + sys.argv[1:]))


if __name__ == "__main__":
    main()
