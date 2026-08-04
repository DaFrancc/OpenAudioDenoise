#!/usr/bin/env python3
"""Entry point: denoise the live mic into a virtual audio cable.

    python denoise_mic.py --list-devices
    python denoise_mic.py
"""

import sys

from micdenoise.cli import main

if __name__ == "__main__":
    sys.exit(main())
