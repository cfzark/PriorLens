"""Observed fixtures come from the tutorials, never from package runtime code."""
import json
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
schools = json.loads((EXAMPLES / "eight_schools/data.json").read_text())
SCHOOLS_Y, SCHOOLS_S = schools["y"], schools["s"]


def lupus_data():
    return json.loads((EXAMPLES / "lupus/data.json").read_text())
