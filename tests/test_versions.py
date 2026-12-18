"""fusion-runtime and fusion-runtime-core are released together, at one version.

fusion-runtime pins the core exactly (`fusion-runtime-core[speech]==X`), so the two pyproject.toml files
and that pin must say the same number, or the release installs the wrong core or none at all.
"""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _project(path: Path) -> dict:
    return tomllib.loads(path.read_text())["project"]


def test_both_packages_and_the_pin_share_one_version():
    full = _project(ROOT / "pyproject.toml")
    core = _project(ROOT / "core" / "pyproject.toml")
    pins = [d for d in full["dependencies"] if re.match(r"fusion-runtime-core\b", d)]
    expected = f"fusion-runtime-core[speech]=={full['version']}"
    assert pins == [expected], f"fusion-runtime {full['version']} must pin {expected} exactly, got {pins}"
    assert core["version"] == full["version"], (
        f"core/pyproject.toml says {core['version']}, pyproject.toml says {full['version']}: bump both")
