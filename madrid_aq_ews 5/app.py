"""
Launcher inside madrid_aq_ews 5/ directory.
Delegates directly to dashboard/app.py.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DASHBOARD_DIR = HERE / "dashboard"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from dashboard.app import main

if __name__ == "__main__":
    main()

