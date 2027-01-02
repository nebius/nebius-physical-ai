"""Exercise Pillow's native ImageMath overflow handling in a child process."""

import subprocess
import sys


def test_tiff_int32_min_modulo_negative_one_does_not_crash(tmp_path):
    """Untrusted mode-I pixels must not trigger CVE-2026-137940's SIGFPE."""
    program = """
from io import BytesIO
from PIL import Image, ImageMath

image = Image.new("I", (1, 1))
image.putpixel((0, 0), -(2**31))
payload = BytesIO()
image.save(payload, format="TIFF")
payload.seek(0)
with Image.open(payload) as decoded:
    decoded.load()
    divisor = Image.new("I", decoded.size, -1)
    result = ImageMath.lambda_eval(lambda args: args["a"] % args["b"], a=decoded, b=divisor)
    assert result.getpixel((0, 0)) == 0
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
