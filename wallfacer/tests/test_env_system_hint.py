"""WallfacerEnv(system_hint=...): off by default (the system prompt is agent_io's), and when set it is appended to the
system prompt every episode starts from (modal_eval.py --hint-ab passes it through eval_env --env_kwargs)."""

import json

import pytest

pytest.importorskip("halo")

from halo.environments.episodes.episode_keys import ANSWER_KEY  # noqa: E402
from wallfacer import agent_io  # noqa: E402
from wallfacer import env as wf_env  # noqa: E402
from wallfacer.rft import to_sft  # noqa: E402

HINT = "Cross-check each instrument against the others."


def _system_message(env: wf_env.WallfacerEnv) -> str:
    row = json.loads(to_sft.STAGE_A_ROWS[0].read_text().splitlines()[0])
    trajectory = env._reset_single(row["prompt"], {ANSWER_KEY: row["answer"]})
    first = trajectory.messages[0]
    assert first.role == "system"
    return first.content


def test_off_by_default() -> None:
    env = wf_env.WallfacerEnv(sandbox=False)
    assert env.system_prompt == agent_io.system_prompt(env.max_turns)
    assert _system_message(env) == agent_io.system_prompt(env.max_turns)


def test_hint_is_appended() -> None:
    env = wf_env.WallfacerEnv(sandbox=False, system_hint=f"  {HINT}\n")
    assert env.system_prompt == f"{agent_io.system_prompt(env.max_turns)}\n\n{HINT}"
    assert _system_message(env).endswith(f"\n\n{HINT}")


def test_empty_hint_is_off() -> None:
    assert wf_env.WallfacerEnv(sandbox=False, system_hint="").system_prompt == agent_io.system_prompt(12)
