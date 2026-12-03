"""Every path and limit of the web app in one place. Environment variables override the defaults."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def path_setting(name, default):
    return Path(os.getenv(name) or default).resolve()


CHECKPOINT = path_setting("LESION_MODEL_PATH", ROOT / "results" / "radimagenet_lesion" / "best.pt")
DATABASE = path_setting("LESION_HISTORY_DB", ROOT / "results" / "neurovision.db")
SAMPLE_ROOT = path_setting("LESION_SAMPLE_ROOT", ROOT / "data" / "raw" / "brats2021")
MANIFEST = ROOT / "artifacts" / "dataset_split" / "patients.csv"
FRONTEND_DIST = ROOT / "frontend" / "dist"

MAX_UPLOAD_BYTES = 40 * 1024 * 1024
SAMPLE_LIMIT = 4
# Only these host names are answered, so another website cannot reach the server through a rebound domain.
ALLOWED_HOSTS = os.getenv("ALLOWED_HOSTS", "127.0.0.1,localhost,testserver").split(",")
