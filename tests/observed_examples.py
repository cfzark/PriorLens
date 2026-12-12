"""Observed fixtures come from the tutorials, never from package runtime code."""
import json
from pathlib import Path

PRESETS = Path(__file__).resolve().parents[1] / "examples/preset"
schools = json.loads((PRESETS / "eight_schools.json").read_text())
SCHOOLS_Y, SCHOOLS_S = schools["y"], schools["s"]


def lupus_data():
    return json.loads((PRESETS / "lupus.json").read_text())
