"""Jenkins check: make sure no API key is typed inside the code (it must come from the sidebar / secrets)."""
import pathlib
import re

APP = pathlib.Path(__file__).resolve().parents[1] / "app.py"


def test_no_hardcoded_api_key():
    assert not re.search(r"AIza[0-9A-Za-z_\-]{20,}", APP.read_text(encoding="utf-8")), "API key found in code!"