"""
main.py
=======
Traffic Light & Red Light Violation Detection System Entry Point.
"""

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent / "Code"
sys.path.append(str(CODE_DIR))

import Code.06_run_detection as run_detection

if __name__ == "__main__":
    run_detection.main()
