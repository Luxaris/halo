"""wallfacer/launch/modal_eval.py --hint-ab refuses anything but the base model on dev; never touches Modal.

Runs the launcher with the Modal client's own interpreter (uv tool install modal); skips where it is absent.
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MODAL_PYTHON = Path.home() / ".local/share/uv/tools/modal/bin/python"

pytestmark = pytest.mark.skipif(not MODAL_PYTHON.exists(), reason="modal client not installed")


def launch(*args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "MODAL_IMAGE_BUILDER_VERSION": "2025.06"}
    cmd = [str(MODAL_PYTHON), "wallfacer/launch/modal_eval.py", "--hint-ab", *args]
    return subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--split", "test"), "dev split only"),
        (("--model", "lora", "--adapter-dir", "/nonexistent"), "base model only"),
        (("--seeds", "3"), "one sample per row"),
        (("--smoke",), "its own mode"),
    ],
)
def test_refusals(args: tuple[str, ...], message: str) -> None:
    out = launch(*args)
    assert out.returncode == 2 and message in out.stderr
