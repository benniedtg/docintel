"""Settings come from LEXER_STUDIO_* variables; one under its earlier name stops the process instead of being ignored."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("both", [False, True])
def test_a_setting_under_its_earlier_name_alone_is_refused(both):
    env = {**os.environ, "DOCINTEL_" "PUBLIC_API_URL": "http://old"}
    env.pop("LEXER_STUDIO_PUBLIC_API_URL", None)
    if both:
        env["LEXER_STUDIO_PUBLIC_API_URL"] = "http://new"
    out = subprocess.run([sys.executable, "-c", "from lexer_studio.config import settings; print(settings.public_api_url)"],
                         env=env, capture_output=True, text=True)
    assert (out.returncode == 0) is both
    assert ("http://new" in out.stdout) if both else ("DOCINTEL_" "PUBLIC_API_URL" in out.stderr)
