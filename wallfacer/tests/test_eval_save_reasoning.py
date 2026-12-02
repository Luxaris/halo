"""eval.py --save_reasoning: the trajectory record of an assistant turn carries its reasoning only with the flag on.

Needs Halo's eval stack (torch, fla), so it is skipped where that does not import, e.g. the plain test env. Run it
in an environment that has it (the Halo image, or a CPU venv with torch and flash-linear-attention).
"""

import pytest

pytest.importorskip("scripts.environments.inference.eval_env")

from halo.environments.episodes.messages import Message, Trajectory  # noqa: E402
from halo.environments.rollouts import eval_runner  # noqa: E402
from wallfacer import eval as wallfacer_eval  # noqa: E402

CALL = {"id": "c1", "type": "function", "function": {"name": "compute", "arguments": '{"code": "1+1"}'}}


def _turn() -> Message:
    return Message.assistant("", tool_calls=[CALL], thinking="fit the decay first", thinking_cap=512)


def test_off_keeps_halo_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_runner, "_serialized_message", eval_runner._serialized_message)
    record = eval_runner._serialized_message(_turn())
    assert "reasoning_content" not in record and "thinking" not in record
    assert record["tool_calls"] == [CALL] and record["thinking_cap"] == 512


def test_on_adds_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_runner, "_serialized_message", eval_runner._serialized_message)
    plain = eval_runner._serialized_message(_turn())
    wallfacer_eval._save_reasoning()
    record = eval_runner._serialized_message(_turn())
    assert record == {**plain, "reasoning_content": "fit the decay first"}
    # serialize_trajectory looks the serializer up at call time, so the trajectory file carries it too.
    traj = Trajectory(messages=[Message.system("s"), Message.user("u"), _turn()])
    messages = eval_runner.serialize_trajectory(traj)["messages"]
    assert messages[2]["reasoning_content"] == "fit the decay first"
    assert all("reasoning_content" not in m for m in messages[:2])
    # A turn with no reasoning gets no key, as Message.to_dict(include_thinking=True) leaves it out.
    assert "reasoning_content" not in eval_runner._serialized_message(Message.assistant("done"))


def test_flag_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["eval.py", "--model", "m"])
    args, _ = wallfacer_eval._parse()
    assert args.save_reasoning is False


def test_missing_symbol_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(eval_runner, "_serialized_message")
    with pytest.raises(SystemExit, match="_serialized_message"):
        wallfacer_eval._save_reasoning()
