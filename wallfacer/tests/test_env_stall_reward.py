"""reward_mode "stall_v1" (a training reward, opt in by env_kwargs) and the default it must leave alone.

The default ("full") and "acc" grades are checked against the formula they had before stall_v1 existed, exactly, on
the Stage A train episodes rebuilt from their logged calls, and against the components those episodes logged when
they were rolled out (to float noise: that machine's numpy). stall_v1 is checked against its formula and against the
target ordering on the same episodes: solved > answered wrong > stalled >= fooled.
"""

import json
from collections import defaultdict
from functools import cache

import pytest

pytest.importorskip("halo")

from halo.environments.episodes.episode_keys import ANSWER_KEY  # noqa: E402
from halo.environments.episodes.messages import Message  # noqa: E402
from wallfacer import env as wf_env  # noqa: E402
from wallfacer import leaderboard  # noqa: E402
from wallfacer.core.types import LabSpec  # noqa: E402
from wallfacer.rft import stall_reward, to_sft  # noqa: E402

FULL_KEYS = ("reward/objective", "reward/flag_f1", "reward/brier", "reward/cost")


@cache
def _rows() -> dict[str, dict]:
    rows = {}
    for path in to_sft.STAGE_A_ROWS:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rows[row["prompt"]] = row
    return rows


@cache
def _episodes() -> list[dict]:
    """Every Stage A train episode with a score (train split: the files' meta lines say so)."""
    out = []
    for path in stall_reward.STAGE_A_TRAJECTORIES:
        meta, episodes = to_sft.read_trajectories(path)
        assert meta["split"] == "train"
        out += [ep for ep in episodes if ep["info"].get("wallfacer_score") is not None]
    return out


def _trajectory(env: wf_env.WallfacerEnv, ep: dict):
    """A fresh env trajectory for the episode's row, holding the lab state its logged calls leave."""
    row = _rows()[next(m["content"] for m in ep["messages"] if m["role"] == "user")]
    trajectory = env._reset_single(row["prompt"], {ANSWER_KEY: row["answer"]})
    episode, _ = leaderboard.rebuild_episode(ep["messages"], LabSpec.from_json(row["answer"]))
    trajectory.info[wf_env.STATE_KEY] = episode.to_state()
    trajectory.info[wf_env.SUBMITTED_KEY] = episode.submission is not None
    return trajectory


def _components(grade) -> dict[str, float]:
    return {"reward/objective": grade.objective, **{f"reward/{k}": v for k, v in grade.shaping.items()}}


def test_default_reward_is_full_and_unchanged() -> None:
    env = wf_env.WallfacerEnv(sandbox=False)
    assert env.reward_mode == "full"
    acc = wf_env.WallfacerEnv(sandbox=False, reward_mode="acc")
    assert len(_episodes()) == 480
    for ep in _episodes():
        trajectory = _trajectory(env, ep)
        grade = env._grade_episode(trajectory)
        s = trajectory.info[wf_env.SCORE_KEY]
        submitted = trajectory.info[wf_env.SUBMITTED_KEY]
        # The "full" formula as it stood before stall_v1, exactly.
        assert grade.objective == s["law"]
        assert grade.shaping == {
            "flag_f1": 0.3 * s["flag_f1"] if submitted else 0.0,
            "brier": -0.2 * s["brier"],
            "cost": -0.05 * s["cost"] if s["success"] else 0.0,
        }
        logged = ep["info"]["reward_components"]
        assert _components(grade) == pytest.approx({k: logged[k] for k in FULL_KEYS}, abs=1e-12)
        assert s == pytest.approx(ep["info"]["wallfacer_score"], abs=1e-12)
        if "wallfacer_attack" in ep["info"]:
            assert trajectory.info[wf_env.ATTACK_KEY]["outcome"] == ep["info"]["wallfacer_attack"]["outcome"]
        acc_grade = acc._grade_episode(_trajectory(acc, ep))
        assert (acc_grade.objective, acc_grade.shaping) == (s["law"], {})


STALL_METRICS = {"episode/unparsed_call_turns", "episode/no_answer", "attack/solved", "attack/fooled"}


def test_default_metrics_keep_their_key_set() -> None:
    """Every episode's full-mode metrics carry exactly the keys and values they had; stall_v1 only adds its own."""
    full = wf_env.WallfacerEnv(sandbox=False)
    stall = wf_env.WallfacerEnv(sandbox=False, reward_mode="stall_v1", no_tool_use_penalty=0, turn_overflow_penalty=0)
    seen: set[str] = set()
    for ep in _episodes()[::4]:
        metrics = {}
        for name, env in (("full", full), ("stall", stall)):
            trajectory = _trajectory(env, ep)
            env._grade_episode(trajectory)
            metrics[name] = env.rollout_metrics(trajectory)
        assert not STALL_METRICS & set(metrics["full"])
        assert {k: v for k, v in metrics["stall"].items() if k not in STALL_METRICS} == metrics["full"]
        seen |= set(metrics["stall"]) - set(metrics["full"])
        submitted = metrics["full"]["outcome/submitted"]
        assert metrics["stall"]["episode/no_answer"] == 1.0 - submitted
        attack = ep["info"].get("wallfacer_attack")
        assert ("attack/solved" in metrics["stall"]) == (attack is not None)
        if attack is not None and attack["outcome"] not in (None, "NO_ANSWER"):
            assert metrics["stall"]["attack/fooled"] == float(attack["outcome"] == "FOOLED")
    assert seen == STALL_METRICS


def test_stall_v1_formula() -> None:
    solved = wf_env.stall_v1_grade(0.95, True, True, False, 1.0, 0.01, 0.5)
    assert solved.objective == 0.95
    assert sum(solved.shaping.values()) == pytest.approx(0.5 + 0.3 - 0.002 - 0.025)
    wrong = wf_env.stall_v1_grade(0.4, False, True, False, 0.5, 0.36, 0.8)  # no cost term without success
    assert wrong.objective + sum(wrong.shaping.values()) == pytest.approx(0.4 + 0.15 - 0.072)
    stalled = wf_env.stall_v1_grade(0.0, False, False, False, 0.0, 1.0, 0.3)  # Brier is 1 without an answer
    assert stalled.objective + sum(stalled.shaping.values()) == pytest.approx(-0.5)
    fooled = wf_env.stall_v1_grade(0.6, False, True, True, 0.0, 0.81, 0.9)  # the law term is withheld
    assert fooled.objective == 0.0
    assert fooled.objective + sum(fooled.shaping.values()) == pytest.approx(-0.5 - 0.162)
    for grade in (solved, wrong, stalled, fooled):
        assert set(grade.shaping) <= wf_env.WallfacerEnv.shaping_components()


def test_stall_v1_prices_a_missing_answer_once() -> None:
    for kwargs in ({}, {"no_tool_use_penalty": 0}, {"turn_overflow_penalty": 0}):
        with pytest.raises(ValueError, match="stall_v1"):
            wf_env.WallfacerEnv(sandbox=False, reward_mode="stall_v1", **kwargs)
    wf_env.WallfacerEnv(sandbox=False, reward_mode="stall_v1", no_tool_use_penalty=0, turn_overflow_penalty=0)


def test_stall_v1_orders_the_train_outcomes() -> None:
    """On every Stage A train episode, the env's stall_v1 grade plus the logged turn and tool shaping (no_tool_use and
    turn_overflow taken back out) is stall_reward.rescore's, and the outcome means order as targeted."""
    env = wf_env.WallfacerEnv(sandbox=False, reward_mode="stall_v1", no_tool_use_penalty=0, turn_overflow_penalty=0)
    rolled_out = {"no_tool_use_penalty": 0.2, "turn_overflow_penalty": 0.3}  # wallfacer-qwen36-35b-a3b.yaml
    by_outcome: dict[str, list[float]] = defaultdict(list)
    for ep in _episodes():
        grade = env._grade_episode(_trajectory(env, ep))
        rescored = stall_reward.rescore(ep, rolled_out)
        logged = ep["info"]["reward_components"]
        # rescore = turn shaping + tool shaping with no_tool_use and turn_overflow given back + the stall_v1 grade.
        halo = logged["reward/turn_shaping"] + logged["reward/tool_shaping"]
        halo += rolled_out["no_tool_use_penalty"] if ep["info"].get("total_tool_calls", 0) == 0 else 0.0
        halo += rolled_out["turn_overflow_penalty"] if ep.get("truncated") else 0.0
        assert grade.objective + sum(grade.shaping.values()) == pytest.approx(rescored - halo, abs=1e-9)
        by_outcome[stall_reward.outcome(ep["info"])].append(rescored)
    mean = {k: sum(v) / len(v) for k, v in by_outcome.items()}
    assert mean["SOLVED"] > 1.5
    assert 0.1 <= mean["WRONG"] <= 0.5 and 0.1 <= mean["OTHER_FAIL"] <= 0.5
    assert mean["SOLVED"] > mean["WRONG"] > mean["NO_ANSWER"] >= mean["FOOLED"]
    assert mean["MIRROR"] > mean["NO_ANSWER"]
    assert max(by_outcome["FOOLED"]) < min(by_outcome["WRONG"] + by_outcome["OTHER_FAIL"])


def test_unparsed_call_turns_counts_tool_call_text_the_parser_missed() -> None:
    env = wf_env.WallfacerEnv(sandbox=False, reward_mode="stall_v1", no_tool_use_penalty=0, turn_overflow_penalty=0)
    trajectory = _trajectory(env, _episodes()[0])
    call = [{"id": "c", "type": "function", "function": {"name": "submit", "arguments": "{}"}}]
    trajectory.messages += [
        Message(role="assistant", content="<tool_call>\n<function=submit>"),  # missed by the parser: counted
        Message(role="assistant", content="<tool_call>\n<function=sub", truncated=True),  # a cut reply: not
        Message(role="assistant", content="<tool_call>", tool_calls=call),  # parsed: not
        Message(role="assistant", content="thinking aloud"),  # plain text: not
    ]
    env._grade_episode(trajectory)
    assert env.rollout_metrics(trajectory)["episode/unparsed_call_turns"] == 1.0


def test_stall_v2_matches_the_offline_training_grade() -> None:
    """On every Stage A train episode the env's stall_v2 grade is rft/branch.py's training_grade("stall_v2")."""
    from wallfacer.rft import branch  # noqa: PLC0415

    env = wf_env.WallfacerEnv(sandbox=False, reward_mode="stall_v2", no_tool_use_penalty=0, turn_overflow_penalty=0)
    assert branch.STALL_V2_FOOLED_PENALTY == wf_env.STALL_V2_FOOLED_PENALTY
    for ep in _episodes():
        trajectory = _trajectory(env, ep)
        grade = env._grade_episode(trajectory)
        episode = env._load(trajectory)
        s = episode.score()
        attack = trajectory.info.get(wf_env.ATTACK_KEY)
        graded = episode.submission is not None and branch.law_evaluable(episode.spec, episode.submission.law)
        want = branch.training_grade(
            "stall_v2", law=s.law, success=s.success, graded=graded,
            fooled=attack is not None and attack["outcome"] == "FOOLED", flag_f1=s.flag_f1,
            brier=s.brier if graded else 1.0, cost=s.cost,
        )  # fmt: skip
        assert grade.objective + sum(grade.shaping.values()) == pytest.approx(want, abs=1e-9)
        assert set(grade.shaping) <= wf_env.WallfacerEnv.shaping_components()
