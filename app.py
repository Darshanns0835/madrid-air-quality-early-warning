"""
Root workspace launcher for the Madrid Air Quality Early Warning System Dashboard.
Delegates directly to madrid_aq_ews 5/dashboard/app.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_DIR = ROOT / "madrid_aq_ews 5"
DASHBOARD_DIR = PROJECT_DIR / "dashboard"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from dashboard.app import main

if __name__ == "__main__":
    main()

