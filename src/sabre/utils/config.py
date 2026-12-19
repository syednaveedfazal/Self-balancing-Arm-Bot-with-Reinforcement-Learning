"""Load YAML configs and locate files in the repo."""

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).parents[3]


def load_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load((REPO_ROOT / path).read_text())
    return config
