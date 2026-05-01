#!/usr/bin/env python3
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

print("NOTE: scripts/eval_and_plot_passk_countdown.py is deprecated. Redirecting to scripts/eval_and_plot_passk.py.")
from eval_and_plot_passk import main


if __name__ == "__main__":
    main()
