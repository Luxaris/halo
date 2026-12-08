"""eval.py on an endpoint someone else serves: $VLLM_SERVER_URL (the judges' rerun), with no network.

The helpers live in wallfacer/serve_flags.py, which imports nothing heavy. The main() tests import wallfacer/eval.py
with Halo's eval CLI and wallfacer.env replaced by stubs, so they run without Halo, torch or a server.
"""

import importlib
import io
import json
import sys
import types
import urllib.error

import pytest

from wallfacer import serve_flags
from wallfacer.serve_flags import endpoint_key, env_base_url, wait_served


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("VLLM_SERVER_URL", "VLLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://vllm:8000", "http://vllm:8000/v1"),
        ("http://vllm:8000/", "http://vllm:8000/v1"),
        (" http://10.0.0.5:8000 ", "http://10.0.0.5:8000/v1"),
        ("http://vllm:8000/v1", "http://vllm:8000/v1"),
        ("http://vllm:8000/v1/", "http://vllm:8000/v1"),
        ("", None),
        ("  ", None),
    ],
)
def test_env_base_url(monkeypatch: pytest.MonkeyPatch, value: str, expected: str | None) -> None:
    monkeypatch.setenv("VLLM_SERVER_URL", value)
    assert env_base_url() == expected


def test_env_base_url_unset() -> None:
    assert env_base_url() is None


def test_endpoint_key_order(monkeypatch: pytest.MonkeyPatch) -> None:
    assert endpoint_key([]) is None
    monkeypatch.setenv("OPENAI_API_KEY", "openai")
    assert endpoint_key([]) == "openai"
    monkeypatch.setenv("VLLM_API_KEY", "vllm")
    assert endpoint_key(["--max_workers", "96"]) == "vllm"
    assert endpoint_key(["--api_key", "flag"]) == "flag"
    assert endpoint_key(["--api_key=flag2"]) == "flag2"


class FakeServer:
    """urlopen stand-in: each call pops the next outcome (an exception to raise or a list of served ids)."""

    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.requests: list = []

    def __call__(self, request, timeout: float):  # noqa: ANN001, ANN204
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return io.BytesIO(json.dumps({"object": "list", "data": [{"id": i} for i in outcome]}).encode())


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://vllm:8000/v1/models", code, "x", {}, None)  # type: ignore[arg-type]


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """A fake monotonic clock that each sleep advances."""
    now = [0.0]
    monkeypatch.setattr(serve_flags.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(serve_flags.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    return now


def test_wait_served_waits_for_a_loading_server(monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    lora = "Von-Neumann/wallfacer-qwen3.6-35b-a3b-rft-floor-lora"
    server = FakeServer(
        urllib.error.URLError(ConnectionRefusedError(111, "refused")),
        _http_error(503),
        ["Qwen/Qwen3.6-35B-A3B", lora],
    )
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", server)
    wait_served("http://vllm:8000/v1", lora, "k", timeout_s=60)
    assert len(server.requests) == 3 and clock[0] == 2 * serve_flags.SERVED_POLL_S
    assert server.requests[0].full_url == "http://vllm:8000/v1/models"
    assert server.requests[0].get_header("Authorization") == "Bearer k"


def test_wait_served_sends_no_header_without_a_key(monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    server = FakeServer(["Qwen/Qwen3.6-35B-A3B"])
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", server)
    wait_served("http://vllm:8000/v1", "Qwen/Qwen3.6-35B-A3B", None, timeout_s=60)
    assert server.requests[0].get_header("Authorization") is None


def test_wait_served_refuses_an_unserved_model(monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", FakeServer(["Qwen/Qwen3.6-35B-A3B"]))
    with pytest.raises(SystemExit, match=r"serves \['Qwen/Qwen3.6-35B-A3B'\], not 'wallfacer'.*--lora-modules"):
        wait_served("http://vllm:8000/v1", "wallfacer", None, timeout_s=60)


def test_wait_served_stops_on_a_refused_key(monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    server = FakeServer(_http_error(401), ["m"])
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", server)
    with pytest.raises(SystemExit, match="refused the API key .*VLLM_API_KEY"):
        wait_served("http://vllm:8000/v1", "m", "wrong", timeout_s=60)
    assert len(server.requests) == 1


def test_wait_served_gives_up_at_the_deadline(monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    refused = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    server = FakeServer(*[refused] * 10)
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", server)
    with pytest.raises(SystemExit, match="no server answered http://vllm:8000/v1/models within 12 s"):
        wait_served("http://vllm:8000/v1", "m", None, timeout_s=12)
    assert len(server.requests) == 4  # t = 0, 5, 10, 15


# --- probe_local: the judges' server on localhost:8000 without $VLLM_SERVER_URL ------------------------------------

REFUSED = urllib.error.URLError(ConnectionRefusedError(111, "refused"))


def test_probe_local_finds_the_v1_server_with_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeServer(["wallfacer", "Qwen/Qwen3.6-35B-A3B"])
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", server)
    monkeypatch.setenv("VLLM_API_KEY", "k")
    assert serve_flags.probe_local("wallfacer") == "http://localhost:8000/v1"
    assert server.requests[0].full_url == "http://localhost:8000/v1/models"
    assert server.requests[0].get_header("Authorization") == "Bearer k"


def test_probe_local_falls_back_to_the_root_form(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeServer(_http_error(404), ["m"])
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", server)
    assert serve_flags.probe_local("m") == "http://localhost:8000"
    assert [r.full_url for r in server.requests] == ["http://localhost:8000/v1/models", "http://localhost:8000/models"]
    assert server.requests[1].get_header("Authorization") is None


def test_probe_local_none_when_nothing_listens(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeServer(REFUSED, REFUSED)
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", server)
    assert serve_flags.probe_local("m") is None
    assert len(server.requests) == 2


@pytest.mark.parametrize(
    ("outcome", "message"),
    [(_http_error(401), "refused the API key .*VLLM_API_KEY"), (["other"], r"serves \['other'\], not 'm'")],
)
def test_probe_local_stops_at_a_server_it_cannot_use(
    monkeypatch: pytest.MonkeyPatch, outcome: object, message: str
) -> None:
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", FakeServer(outcome))
    with pytest.raises(SystemExit, match=message):
        serve_flags.probe_local("m")


def test_wait_served_hint_ends_the_timeout_message(monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    monkeypatch.setattr(serve_flags.urllib.request, "urlopen", FakeServer(REFUSED, REFUSED))
    with pytest.raises(SystemExit, match=r"within 5 s \(last error: .*\); set \$VLLM_SERVER_URL"):
        wait_served("http://localhost:8000/v1", "m", None, timeout_s=5, hint="; set $VLLM_SERVER_URL")


def _proc(tmp_path, *cmdlines: bytes):  # noqa: ANN001, ANN202
    for pid, cmdline in enumerate(cmdlines, start=100):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes(cmdline)
    (tmp_path / "self").mkdir()  # not a pid directory: never read
    return tmp_path


@pytest.mark.parametrize(
    "cmdline",
    [
        b"/usr/bin/python3\0/usr/local/bin/vllm\0serve\0Qwen/Qwen3.6-35B-A3B\0--port\x008000\0",
        b"python\0-m\0vllm.entrypoints.openai.api_server\0--model\0m\0",
        b"VLLM::EngineCore\0\0\0\0",
    ],
)
def test_vllm_server_running_finds_a_server(tmp_path, cmdline: bytes) -> None:  # noqa: ANN001
    assert serve_flags.vllm_server_running(_proc(tmp_path, b"bash\0", cmdline))


def test_vllm_server_running_ignores_other_processes(tmp_path) -> None:  # noqa: ANN001
    proc = _proc(tmp_path, b"bash\0-c\0echo vllm serve\0", b"python\0-m\0wallfacer.eval\0", b"vllm\0--version\0", b"")
    assert not serve_flags.vllm_server_running(proc)


# --- eval.py main() ------------------------------------------------------------------------------------------------


@pytest.fixture
def eval_mod(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """wallfacer.eval imported against stubs of Halo's eval CLI and wallfacer.env; `calls` records what main() did."""
    calls: dict = {"argv": None, "served": [], "waited": [], "probed": []}
    stubs = {name: types.ModuleType(name) for name in ("wallfacer.env", "scripts", "scripts.environments")}
    stubs["scripts.environments.inference"] = types.ModuleType("scripts.environments.inference")
    cli = types.ModuleType("scripts.environments.inference.eval_env")
    cli.main = lambda: calls.__setitem__("argv", list(sys.argv))
    stubs[cli.__name__] = cli
    try:
        import huggingface_hub  # noqa: F401, PLC0415
    except ImportError:
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = None
        stubs["huggingface_hub"] = hub
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "wallfacer.eval", raising=False)
    module = importlib.import_module("wallfacer.eval")
    monkeypatch.setattr(module, "_frozen_file", lambda split, dataset, allow: f"/data/{split}.jsonl")
    monkeypatch.setattr(module, "wait_served", lambda *a: calls["waited"].append(a))
    monkeypatch.setattr(module, "probe_local", lambda model: calls["probed"].append(model) or calls.get("local"))
    # The host: `vllm` on PATH (calls["vllm"], None for an image without it) and no vLLM server process unless
    # calls["running"] says so.
    calls.update(vllm="/usr/bin/vllm", running=False)
    monkeypatch.setattr(module.shutil, "which", lambda name: calls["vllm"] if name == "vllm" else None)
    monkeypatch.setattr(module, "vllm_server_running", lambda: calls["running"])

    def serve(model: str, name: str, seed: int, extra: str, log_path) -> types.SimpleNamespace:  # noqa: ANN001
        calls["served"].append((model, name, seed))
        return types.SimpleNamespace(terminate=lambda: None, wait=lambda timeout: 0)

    monkeypatch.setattr(module, "_serve", serve)
    monkeypatch.setenv("HALO_EVAL_EXTRA_BODY", "")
    yield module, calls
    sys.modules.pop("wallfacer.eval", None)


def _run(module, monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:  # noqa: ANN001
    monkeypatch.setattr(sys, "argv", ["eval.py", *argv])
    module.main()


def _flag(argv: list[str], name: str) -> str:
    return argv[len(argv) - 1 - argv[::-1].index(name) + 1]  # the last occurrence wins, as argparse reads it


def test_main_uses_vllm_server_url(eval_mod, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    module, calls = eval_mod
    lora = "Von-Neumann/wallfacer-qwen3.6-35b-a3b-rft-floor-lora"
    monkeypatch.setenv("VLLM_SERVER_URL", "http://vllm:8000")
    monkeypatch.setenv("VLLM_API_KEY", "k")
    _run(module, monkeypatch, "--model", lora, "--seed", "2", "--max_workers", "96")
    argv = calls["argv"]
    assert _flag(argv, "--base_url") == "http://vllm:8000/v1" and _flag(argv, "--model") == lora
    assert _flag(argv, "--max_workers") == "96" and _flag(argv, "--dataset") == "/data/test.jsonl"
    assert calls["waited"] == [("http://vllm:8000/v1", lora, "k", module.SERVE_READY_TIMEOUT_S)]
    assert calls["served"] == [] and calls["probed"] == []
    assert json.loads(module.os.environ["HALO_EVAL_EXTRA_BODY"]) == {"seed": 2}


def test_main_base_url_beats_vllm_server_url(eval_mod, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    module, calls = eval_mod
    monkeypatch.setenv("VLLM_SERVER_URL", "http://vllm:8000")
    _run(module, monkeypatch, "--model", "m", "--base_url", "http://other:9000/v1")
    assert _flag(calls["argv"], "--base_url") == "http://other:9000/v1"
    assert calls["waited"] == [] and calls["served"] == [] and calls["probed"] == []


def test_main_serves_locally_without_an_endpoint(eval_mod, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    module, calls = eval_mod
    _run(module, monkeypatch, "--model", "Qwen/Qwen3.6-35B-A3B", "--seed", "1")
    assert calls["served"] == [("Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.6-35B-A3B", 1)]
    assert _flag(calls["argv"], "--base_url") == f"http://127.0.0.1:{module.SERVE_PORT}/v1"
    assert calls["waited"] == [] and calls["probed"] == ["Qwen/Qwen3.6-35B-A3B"]


def test_main_uses_a_server_on_localhost_8000(eval_mod, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    module, calls = eval_mod
    lora = "Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi"
    calls["local"] = "http://localhost:8000/v1"
    _run(module, monkeypatch, "--model", lora, "--seed", "0", "--max_workers", "96")
    assert _flag(calls["argv"], "--base_url") == "http://localhost:8000/v1" and _flag(calls["argv"], "--model") == lora
    assert calls["probed"] == [lora] and calls["served"] == [] and calls["waited"] == []


@pytest.mark.parametrize(("vllm", "running"), [(None, False), (None, True), ("/usr/bin/vllm", True)])
def test_main_waits_for_localhost_instead_of_a_second_server(
    eval_mod, monkeypatch: pytest.MonkeyPatch, vllm: str | None, running: bool
) -> None:  # noqa: ANN001
    module, calls = eval_mod
    calls.update(vllm=vllm, running=running)
    _run(module, monkeypatch, "--model", "m", "--seed", "0")
    assert calls["served"] == [] and _flag(calls["argv"], "--base_url") == "http://localhost:8000/v1"
    hint = "; set $VLLM_SERVER_URL to the server serving 'm'"
    assert calls["waited"] == [("http://localhost:8000/v1", "m", None, module.SERVE_READY_TIMEOUT_S, hint)]
