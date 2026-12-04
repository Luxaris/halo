"""The python tool's sandbox: a Modal backend gets numpy and scipy at the Halo image's pins, every other backend is
built as Halo builds it. Modal is replaced by a stub that records the image it is asked for, so nothing reaches Modal.
"""

import re
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("halo")

from halo.environments.sandbox.local import LocalSubprocessSandbox  # noqa: E402
from halo.environments.sandbox.modal_sandbox import ModalSandbox  # noqa: E402
from wallfacer import env as wf_env  # noqa: E402

UV_LOCK = Path(__file__).resolve().parents[2] / "uv.lock"


class FakeImage:
    """modal.Image stand-in: each builder call returns a new image with the call appended to `steps`."""

    def __init__(self, steps: list[tuple]) -> None:
        self.steps = steps

    @classmethod
    def debian_slim(cls, python_version: str) -> "FakeImage":
        return cls([("debian_slim", python_version)])

    def apt_install(self, *packages: str) -> "FakeImage":
        return FakeImage([*self.steps, ("apt_install", packages)])

    def pip_install(self, *packages: str) -> "FakeImage":
        return FakeImage([*self.steps, ("pip_install", packages)])


@pytest.fixture
def fake_modal(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    modal = types.ModuleType("modal")
    modal.Image = FakeImage
    modal.App = types.SimpleNamespace(lookup=lambda name, create_if_missing: types.SimpleNamespace(name=name))
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.delenv("HALO_SANDBOX_BACKEND", raising=False)
    monkeypatch.delenv("HALO_SANDBOX_URL", raising=False)
    return modal


def _modal_sandbox(**kwargs) -> ModalSandbox:  # noqa: ANN003
    env = wf_env.WallfacerEnv(**kwargs)
    assert isinstance(env.sandbox, ModalSandbox)
    env.close()  # no Modal sandbox was started, so closing makes no call
    return env.sandbox


@pytest.mark.parametrize("how", ["env", "arg"])
def test_modal_sandbox_has_pinned_numpy_and_scipy(fake_modal, monkeypatch: pytest.MonkeyPatch, how: str) -> None:  # noqa: ANN001
    if how == "env":
        monkeypatch.setenv("HALO_SANDBOX_BACKEND", "modal")
        sandbox = _modal_sandbox()
    else:
        sandbox = _modal_sandbox(sandbox_backend="Modal")
    assert sandbox.image.steps == [
        ("debian_slim", "3.12"),
        ("apt_install", ("gcc", "g++")),  # Halo's default image, kept
        ("pip_install", ("numpy==2.4.6", "scipy==1.17.1")),
    ]
    assert sandbox.cpu == wf_env.MODAL_SANDBOX_CPU and sandbox.max_concurrency == wf_env.MODAL_SANDBOX_CPU


def test_modal_pins_are_the_halo_images() -> None:
    """The pins and the Python are uv.lock's, which the Halo image (the local and bubblewrap sandboxes) installs."""
    lock = UV_LOCK.read_text()
    for pin in wf_env.MODAL_SANDBOX_PACKAGES:
        name, version = pin.split("==")
        assert re.search(rf'\[\[package\]\]\nname = "{name}"\nversion = "{re.escape(version)}"\n', lock), pin
    assert f'requires-python = "=={wf_env.MODAL_SANDBOX_PYTHON}.*"' in lock


def test_other_backends_are_built_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_modal() -> None:
        raise AssertionError("only the modal backend may import modal")

    monkeypatch.setattr(wf_env, "require_modal", no_modal)
    monkeypatch.delenv("HALO_SANDBOX_BACKEND", raising=False)
    monkeypatch.delenv("HALO_SANDBOX_URL", raising=False)
    for backend in (None, "local", "bubblewrap", "remote"):
        assert wf_env.sandbox_kwargs(backend) == {}
    env = wf_env.WallfacerEnv()
    assert isinstance(env.sandbox, LocalSubprocessSandbox)
    env.close()
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "bubblewrap")
    assert wf_env.sandbox_kwargs(None) == {}
    assert wf_env.WallfacerEnv(sandbox=False).sandbox is None
