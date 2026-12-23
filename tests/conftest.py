import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg", force=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def pytest_configure(config):
    # Keep sandbox-owned test folders out of the user's project directory.
    if config.option.basetemp is None:
        run_directory = Path(tempfile.gettempdir()) / f"web_stats_pytest_{uuid4().hex}"
        config.option.basetemp = str(run_directory)
