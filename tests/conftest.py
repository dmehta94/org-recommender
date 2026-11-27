import os
import sys
from pathlib import Path

os.environ.setdefault("JOBS_FEED", str(Path(__file__).resolve().parent.parent / "jobs-feed"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
