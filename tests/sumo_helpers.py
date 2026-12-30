"""SUMO availability and version for the SUMO-dependent tests.

The simulator tests compare exact TTS values, which change between SUMO versions, so each test
runs only with the SUMO version its values were recorded with.
"""
import os
import re
import subprocess

import pytest

from simex.config.settings import SumoVsl


def installed_sumo_version():
    """Version of the SUMO binary in SumoVsl.sumo_path, e.g. '1.20.0', or None without SUMO."""
    if not SumoVsl.sumo_path or not os.path.isfile(SumoVsl.sumo_path):
        return None
    try:
        out = subprocess.run([SumoVsl.sumo_path, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"Version v?(\d+)[._](\d+)[._](\d+)", out)
    return ".".join(match.groups()) if match else None


SUMO_VERSION = installed_sumo_version()


def requires_sumo(version):
    """Skip marker for tests whose expected values were recorded with SUMO `version`."""
    if SUMO_VERSION is None:
        reason = f"requires SUMO {version}; no SUMO binary in sumo_config.ini"
    else:
        reason = f"values recorded with SUMO {version}; installed SUMO is {SUMO_VERSION}"
    return pytest.mark.skipif(SUMO_VERSION != version, reason=reason)
