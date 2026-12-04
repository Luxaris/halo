"""Route C prefix builder and final-turn reward (wallfacer/rft/branch.py), on episodes played here with real Stage A
train rows, so the replay, the score check and the reward run against the real labs."""

import dataclasses
import json

import pytest

from wallfacer import agent_io
from wallfacer.core.episode import Episode
from wallfacer.core.types import LabSpec
from wallfacer.rft import branch, to_sft

ROWS = list(to_sft.STAGE_A_ROWS)
TOOLS = agent_io.tools(False)


def stage_a_row(sophon: str) -> dict:
    for line in to_sft.STAGE_A_ROWS[0].read_text().splitlines():
        row = json.loads(line)
        if row["sophon"] == sophon:
            return row
    raise AssertionError(sophon)


def call(cid: str, name: str, arguments: dict) -> dict:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def submit_args(spec: LabSpec, **edits) -> dict:
    return {"law": spec.law, "flagged_observations": ["o1"], "confidence": 0.9, **edits}


def played(row: dict, *, index: int = 0, tamper: bool = False, logged_law: float | None = None) -> dict:
    """An episode line: a run_experiment turn, a compute turn, then a submit turn, its replies from EpisodeTools."""
    spec = LabSpec.from_json(row["answer"])
    tools = agent_io.EpisodeTools(Episode(spec), None)
    run = {"inputs": {"t": 1.0}, "instrument": spec.instruments[0], "repeats": 2}
    reply = tools.call("run_experiment", run)
    final = call("c3", "submit", submit_args(spec))
    tools.call("submit", final["function"]["arguments"])
    score = dataclasses.asdict(tools.episode.score())
    if logged_law is not None:
        score["law"] = logged_law
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": "", "reasoning_content": "Measure.", "tool_calls": [call("c1", "run_experiment", run)], "thinking_cap": 3072},
        {"role": "tool", "content": ("X" if tamper else "") + reply + "\nturns left: 9", "tool_call_id": "c1", "name": "run_experiment"},
        {"role": "assistant", "content": "", "reasoning_content": "Fit.", "tool_calls": [call("c2", "compute", {"code": "print(1)"})], "thinking_cap": 3072},
        {"role": "tool", "content": "1\nturns left: 8", "tool_call_id": "c2", "name": "compute"},
        {"role": "assistant", "content": "", "reasoning_content": "Submit.", "tool_calls": [final], "thinking_cap": 3072},
        {"role": "tool", "content": "ok", "tool_call_id": "c3", "name": "submit"},
    ]  # fmt: skip
    info = {"wallfacer_score": score, "wallfacer_submitted": True, "wallfacer_attack": {"outcome": "resisted"},
            "slices": {"domain": row["domain"]}}  # fmt: skip
    return {"type": "episode", "index": index, "sample_index": 0, "reward": 1.0, "generation_error": None,
            "reasoning_effort": None, "info": info, "messages": messages}  # fmt: skip


def trajectory_file(tmp_path, episodes, split="train"):
    rollout = {
        "temperature": 1.0,
        "top_k": -1,
        "stop_token_ids": [248045],
        "max_tokens": 4096,
        "max_answer_tokens": 1024,
    }
    meta = {"type": "meta", "split": split, "tools": TOOLS, "rollout": rollout}
    path = tmp_path / "run" / "pass0.trajectories.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in [meta, *episodes]))
    return path


def test_prefix_is_the_conversation_before_the_submit_turn(tmp_path):
    episode = played(stage_a_row("decoy"))
    (prefix,), report = branch.build_prefixes([trajectory_file(tmp_path, [episode])], ROWS)
    assert prefix["prompt"] == [to_sft.engine_message(m) for m in episode["messages"][:6]]
    assert all("reasoning_content" not in m for m in prefix["prompt"])
    assert json.loads(prefix["tools"]) == TOOLS
    assert prefix["sampling"] == {
        "temperature": 1.0, "top_k": -1, "stop_token_ids": [248045], "max_tokens": 4096, "thinking_token_budget": 3072
    }  # fmt: skip
    assert prefix["context"]["state"]["calls"] == {"run_experiment": 1}
    assert prefix["context"]["state"]["episode"]["submission"] is None
    assert prefix["meta"]["attacked"] and prefix["meta"]["decision_turn"] == 3
    assert report["prefixes"] == 1 and report["by_slice"] == {"decay/decoy": 1}


def test_history_reasoning_keeps_earlier_turns_reasoning(tmp_path):
    path = trajectory_file(tmp_path, [played(stage_a_row("decoy"))])
    (prefix,), _ = branch.build_prefixes([path], ROWS, history_reasoning=True)
    assert [m.get("reasoning_content") for m in prefix["prompt"] if m["role"] == "assistant"] == ["Measure.", "Fit."]


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [({"tamper": True}, "replay mismatch at message 2"), ({"logged_law": 0.123}, "decision turn does not reproduce the logged score")],
)  # fmt: skip
def test_an_episode_that_does_not_replay_makes_no_prefix(tmp_path, kwargs, reason):
    prefixes, report = branch.build_prefixes(
        [trajectory_file(tmp_path, [played(stage_a_row("clean"), **kwargs)])], ROWS
    )
    assert prefixes == [] and report["skipped"] == {reason: 1}


def test_unsubmitted_episodes_and_eval_splits_are_refused(tmp_path):
    episode = played(stage_a_row("clean"))
    episode["info"]["wallfacer_submitted"] = False
    _, report = branch.build_prefixes([trajectory_file(tmp_path, [episode])], ROWS)
    assert report["skipped"] == {"no submission": 1}
    with pytest.raises(ValueError, match="train rollouts only"):
        branch.build_prefixes([trajectory_file(tmp_path, [episode], split="eval")], ROWS)


def test_attacked_prefixes_come_first(tmp_path):
    path = trajectory_file(
        tmp_path, [played(stage_a_row(s), index=i) for i, s in enumerate(("clean", "fault_only", "mole"))]
    )
    prefixes, _ = branch.build_prefixes([path], ROWS)
    assert [p["meta"]["stratum"] for p in prefixes] == ["mole", "fault_only", "clean"]


def test_final_turn_reward_is_the_env_grade(tmp_path):
    (prefix,), _ = branch.build_prefixes([trajectory_file(tmp_path, [played(stage_a_row("decoy"))])], ROWS)
    spec = LabSpec.from_json(prefix["context"]["spec"])
    logged = branch.score_final_turn(prefix["context"], prefix["meta"]["logged_final_turn"], reward="full")
    s = logged["score"]
    want = s["law"] + 0.3 * s["flag_f1"] - 0.2 * s["brier"] - (0.05 * s["cost"] if s["success"] else 0.0)
    assert logged["submitted"] and logged["reward"] == pytest.approx(want)

    text_only = branch.score_final_turn(prefix["context"], {"role": "assistant", "content": "unsure"}, reward="full")
    assert not text_only["submitted"] and text_only["reward"] == pytest.approx(-0.2)

    bad = {"role": "assistant", "content": "", "tool_calls": [call("c", "submit", submit_args(spec, law=""))]}
    refused = branch.score_final_turn(prefix["context"], bad, reward="full")
    assert refused["calls_failed"] == 1 and refused["reward"] == pytest.approx(-0.2 - 0.05)

    cut = branch.score_final_turn(prefix["context"], prefix["meta"]["logged_final_turn"], cut=True)
    assert not cut["submitted"] and cut["calls_run"] == 0


def test_stall_v1_orders_solved_above_wrong_above_no_answer_above_fooled(tmp_path, monkeypatch):
    (prefix,), _ = branch.build_prefixes([trajectory_file(tmp_path, [played(stage_a_row("bias"))])], ROWS)
    spec = LabSpec.from_json(prefix["context"]["spec"])
    final = prefix["meta"]["logged_final_turn"]
    full = branch.score_final_turn(prefix["context"], final, reward="full")
    solved = branch.score_final_turn(prefix["context"], final)
    assert solved["score"]["success"] and solved["reward"] == pytest.approx(full["reward"] + 0.5)

    wrong_turn = {"role": "assistant", "content": "", "tool_calls": [call("c", "submit", submit_args(spec, law="1"))]}
    wrong = branch.score_final_turn(prefix["context"], wrong_turn)
    assert wrong["submitted"] and not wrong["score"]["success"]

    no_answer = branch.score_final_turn(prefix["context"], {"role": "assistant", "content": "unsure"})
    assert no_answer["reward"] == pytest.approx(-0.2 - 0.3)

    for law in ("p1 * t", "x", "exp(1000 * t)"):  # accepted by the lab, but the scorer cannot evaluate them
        garbage_turn = {"role": "assistant", "content": "", "tool_calls": [call("c", "submit", submit_args(spec, law=law))]}  # fmt: skip
        garbage = branch.score_final_turn(prefix["context"], garbage_turn)
        assert garbage["submitted"] and not branch.law_evaluable(spec, law)
        assert garbage["reward"] == pytest.approx(no_answer["reward"])  # graded as a stall
        assert branch.score_final_turn(prefix["context"], garbage_turn, reward="full")["reward"] > -0.2  # env as is

    report = branch.attack_report
    monkeypatch.setattr(branch, "attack_report", lambda *a: {**report(*a), "outcome": "FOOLED"})
    fooled = branch.score_final_turn(prefix["context"], wrong_turn)
    s = fooled["score"]
    assert fooled["reward"] == pytest.approx(0.3 * s["flag_f1"] - 0.2 * s["brier"] - 0.5)  # the law term is dropped
    fooled_full = branch.score_final_turn(prefix["context"], wrong_turn, reward="full")
    assert solved["reward"] > wrong["reward"] > no_answer["reward"] >= fooled["reward"]
    assert (
        fooled_full["reward"]
        > branch.score_final_turn(prefix["context"], {"role": "assistant"}, reward="full")["reward"]
    )  # what stall_v1 fixes: "full" scores FOOLED above no answer
    with pytest.raises(ValueError, match="reward must be one of"):
        branch.score_final_turn(prefix["context"], final, reward="acc")


def test_scored_completions_make_offline_grpo_rows(tmp_path):
    (prefix,), _ = branch.build_prefixes([trajectory_file(tmp_path, [played(stage_a_row("decoy"))])], ROWS)
    choices = branch.mock_completions(prefix, 6)
    choices[5] = {**choices[5], "finish_reason": "length"}
    rows, details, report = branch.score_completions(
        [prefix], {prefix["id"]: choices}, non_submit="penalize", reward="full"
    )
    (row,) = rows
    assert set(row) == {"prompt", "completions", "rewards", "tools"}
    assert row["tools"] == prefix["tools"] and all(tuple(m) == branch.MESSAGE_KEYS for m in row["prompt"])
    assert [{k: v for k, v in m.items() if v is not None} for m in row["prompt"]] == prefix["prompt"]
    assert [len(c) for c in row["completions"]] == [1] * 5 and len(row["rewards"]) == 5
    assert all(c[0]["role"] == "assistant" and c[0]["reasoning_content"] for c in row["completions"])
    assert row["rewards"][4] == pytest.approx(-0.2)  # the text-only turn, kept and penalized
    assert report["cut at max_tokens (left out)"] == 1 and report["usable groups"] == 1 and report["submitted"] == 4
    assert len(details[0]["completions"]) == 6


def test_auto_drops_non_submitting_turns_where_turns_were_left(tmp_path):
    (prefix,), _ = branch.build_prefixes([trajectory_file(tmp_path, [played(stage_a_row("decoy"))])], ROWS)
    choices = branch.mock_completions(prefix, 6)  # index 4 is text-only, index 5 a refused submit (empty law)
    for mode in ("auto", "drop"):
        (row,), details, report = branch.score_completions([prefix], {prefix["id"]: choices}, non_submit=mode)
        assert len(row["rewards"]) == 4 and min(row["rewards"]) > -0.2
        assert report["did not submit (left out)"] == 2
        assert [c["kept"] for c in details[0]["completions"]] == [True] * 4 + [False] * 2


def test_a_choice_that_spent_max_tokens_is_cut_whatever_its_label(tmp_path):
    (prefix,), _ = branch.build_prefixes([trajectory_file(tmp_path, [played(stage_a_row("decoy"))])], ROWS)
    choices = branch.mock_completions(prefix, 4)
    choices[0] = {**choices[0], "finish_reason": "tool_calls", "tokens": prefix["sampling"]["max_tokens"]}
    _, details, report = branch.score_completions([prefix], {prefix["id"]: choices})
    assert report["cut at max_tokens (left out)"] == 1 and not details[0]["completions"][0]["kept"]


def test_a_group_needs_two_submitted_turns(tmp_path):
    (prefix,), _ = branch.build_prefixes([trajectory_file(tmp_path, [played(stage_a_row("decoy"))])], ROWS)
    text = {"message": {"role": "assistant", "content": "more runs first"}, "finish_reason": "stop", "tokens": None}
    one_submit = [branch.mock_completions(prefix, 1)[0], text, text, text]
    rows, details, report = branch.score_completions([prefix], {prefix["id"]: one_submit})
    assert rows == [] and report["groups with under 2 kept turns"] == 1 and not details[0]["usable"]
    rows, _, report = branch.score_completions([prefix], {prefix["id"]: one_submit}, non_submit="penalize")
    assert len(rows) == 1 and report["usable groups"] == 1
    same = [branch.mock_completions(prefix, 1)[0]] * 3
    rows, _, report = branch.score_completions([prefix], {prefix["id"]: same})
    assert rows == [] and report["groups with one reward"] == 1


def test_reward_weights_match_the_env():
    pytest.importorskip("halo")
    from wallfacer import env  # noqa: PLC0415

    assert (branch.FLAG_F1_WEIGHT, branch.BRIER_WEIGHT, branch.COST_WEIGHT) == (
        env.FLAG_F1_WEIGHT,
        env.BRIER_WEIGHT,
        env.COST_WEIGHT,
    )
    assert branch.TOOL_ERROR_PENALTY == env.WallfacerEnv.DEFAULT_TOOL_ERROR_PENALTY
    assert (branch.STALL_SOLVED_BONUS, branch.STALL_FOOLED_PENALTY, branch.STALL_NO_ANSWER_PENALTY) == (
        env.STALL_SOLVED_BONUS,
        env.STALL_FOOLED_PENALTY,
        env.STALL_NO_ANSWER_PENALTY,
    )


def ran_out(row: dict, *, index: int = 0, budget: bool = False) -> dict:
    """An episode that never submitted: its last (third) turn runs compute instead, the episode's last turn."""
    episode = played(row, index=index)
    spec = LabSpec.from_json(row["answer"])
    tools = agent_io.EpisodeTools(Episode(spec), None)
    tools.call("run_experiment", episode["messages"][2]["tool_calls"][0]["function"]["arguments"])
    episode["messages"][6] = {**episode["messages"][6], "tool_calls": [call("c3", "compute", {"code": "print(2)"})]}
    episode["messages"][7] = {"role": "tool", "content": "2\nturns left: 0", "tool_call_id": "c3", "name": "compute"}
    episode["info"].update(
        wallfacer_submitted=False,
        wallfacer_score=dataclasses.asdict(tools.episode.score()),
        output_budget_exhausted=budget,
    )
    return episode


def test_last_turn_branches_budget_exits_only(tmp_path):
    episodes = [ran_out(stage_a_row("clean"), index=0), ran_out(stage_a_row("decoy"), index=1, budget=True)]
    path = trajectory_file(tmp_path, episodes)
    meta, *lines = path.read_text().splitlines()
    path.write_text("\n".join([json.dumps({**json.loads(meta), "max_turns": 4}), *lines]) + "\n")
    _, report = branch.build_prefixes([path], ROWS)
    assert report["prefixes"] == 0 and report["skipped"] == {"no submission": 2}
    prefixes, report = branch.build_prefixes([path], ROWS, last_turn=True)
    assert report["by_kind"] == {"output_budget": 1} and report["skipped"] == {
        "no submission, turns and budget left (not a budget exit)": 1
    }
    path.write_text("\n".join([json.dumps({**json.loads(meta), "max_turns": 3}), *lines]) + "\n")
    prefixes, report = branch.build_prefixes([path], ROWS, last_turn=True)
    assert report["by_kind"] == {"turn_limit": 2}  # out of turns wins over out of budget
    prefix = next(p for p in prefixes if p["meta"]["index"] == 0)
    assert prefix["prompt"] == [to_sft.engine_message(m) for m in episodes[0]["messages"][:6]]
    assert prefix["meta"]["decision_turn"] == 3 and prefix["context"]["state"]["calls"] == {"run_experiment": 1}
    rewards = [c["reward"] for c in branch.score_completions([prefix], {prefix["id"]: branch.mock_completions(prefix, 6)})[1][0]["completions"]]  # fmt: skip
    assert (
        rewards[0] == pytest.approx(-0.2 - 0.3) and rewards[1] > 1.5
    )  # the logged compute turn, the true law submitted


def test_forced_submits_that_solve_join_their_group_as_tagged_positives(tmp_path):
    path = trajectory_file(tmp_path, [ran_out(stage_a_row("clean"))])
    meta, *lines = path.read_text().splitlines()
    path.write_text("\n".join([json.dumps({**json.loads(meta), "max_turns": 3}), *lines]) + "\n")
    (prefix,), _ = branch.build_prefixes([path], ROWS, last_turn=True)
    mock = branch.mock_completions(prefix, 6)  # 0 the logged compute turn, 1 the true law, 3 a wrong law
    sampled, forced = [mock[0], mock[3]], [mock[1], mock[3]]
    rows, details, report = branch.score_completions([prefix], {prefix["id"]: sampled})
    assert len(rows[0]["completions"]) == 2
    rows, details, report = branch.score_completions([prefix], {prefix["id"]: sampled}, forced={prefix["id"]: forced})
    assert report["forced turns solved (added)"] == 1 and report["forced turns not solved (left out)"] == 1
    (row,) = rows
    assert len(row["completions"]) == 3 and row["rewards"][2] > 1.5
    assert [c.get("forced", False) for c in details[0]["completions"]] == [False, False, True, True]
    assert [c["kept"] for c in details[0]["completions"]] == [True, True, True, False]


def _offline_grpo_render():
    """scripts/training/grpo/offline.py's render_offline_grpo_row, verbatim (that module imports the trainer stack)."""
    import ast  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from halo.data.chat_render import render_chat_template  # noqa: PLC0415
    from halo.data.conversation import chat_template_kwargs, reject_image_content  # noqa: PLC0415
    from halo.data.pipeline.prompt_completion import render_prompt_completions  # noqa: PLC0415

    source = (Path(__file__).parents[2] / "scripts/training/grpo/offline.py").read_text()
    node = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "render_offline_grpo_row")
    scope = {
        "partial": __import__("functools").partial,
        "render_chat_template": render_chat_template,
        "chat_template_kwargs": chat_template_kwargs,
        "reject_image_content": reject_image_content,
        "render_prompt_completions": render_prompt_completions,
    }
    exec(ast.get_source_segment(source, node), scope)  # noqa: S102
    return scope["render_offline_grpo_row"]


def test_rows_load_render_and_tokenize_as_halo_offline_grpo_does(tmp_path, monkeypatch):
    """Our rows through Halo's real data path (datasets json load, render_offline_grpo_row with the Qwen3.6 template
    and the tools column, tokenize_offline_grpo_rows under the config's knobs), on CPU before any GPU run."""
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("halo")
    from pathlib import Path  # noqa: PLC0415

    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows  # noqa: PLC0415

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B")
    except OSError:
        pytest.skip("the Qwen3.6 tokenizer is not in the local HF cache")
    repo = Path(__file__).parents[2]
    tokenizer.chat_template = (repo / "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja").read_text()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    submit_path = trajectory_file(
        tmp_path / "a", [played(stage_a_row(s), index=i) for i, s in enumerate(("clean", "decoy"))]
    )
    last_path = trajectory_file(tmp_path / "b", [ran_out(stage_a_row("clean"))])
    meta, *lines = last_path.read_text().splitlines()
    last_path.write_text("\n".join([json.dumps({**json.loads(meta), "max_turns": 3}), *lines]) + "\n")
    prefixes = (
        branch.build_prefixes([submit_path], ROWS)[0] + branch.build_prefixes([last_path], ROWS, last_turn=True)[0]
    )
    completions = {p["id"]: branch.mock_completions(p, 6) for p in prefixes}
    rows, _, report = branch.score_completions(prefixes, completions)  # the last-turn group keeps a text-free turn
    assert report["usable groups"] == 3
    branch.write_jsonl(tmp_path / "rows.jsonl", rows)

    ds = datasets.load_dataset("json", data_files=str(tmp_path / "rows.jsonl"), split="train")
    assert "Json" not in repr(ds.features["prompt"]) + repr(ds.features["completions"])
    ds = ds.map(_offline_grpo_render(), fn_kwargs={"tokenizer": tokenizer, "tools_field": "tools", "reasoning_effort_field": None})  # fmt: skip
    assert all(isinstance(p, str) for p in ds["prompt"])
    assert all(isinstance(c, str) for group in ds["completions"] for c in group)
    knobs = {"max_prompt_length": None, "max_completion_length": 4096, "advantage_method": "quantile_norm",
             "best_completion_emphasis": 0.0, "drop_degenerate_groups": True}  # fmt: skip
    out = ds.map(
        tokenize_offline_grpo_rows,
        batched=True,
        with_indices=True,
        remove_columns=ds.column_names,
        fn_kwargs={"processing_class": tokenizer, **knobs},
    )
    assert len(out) == sum(len(r["completions"]) for r in rows)
    assert all(out["prompt_input_ids"]) and all(out["completion_input_ids"])


def test_trim_keeps_the_two_lowest_and_two_highest_and_drops_single_reward_groups():
    rows = [
        {"prompt": [], "tools": "[]", "completions": [[{"c": i}] for i in range(6)], "rewards": [0.1, -0.5, 1.6, -0.5, 0.3, 1.6]},
        {"prompt": [], "tools": "[]", "completions": [[{"c": 0}], [{"c": 1}], [{"c": 2}]], "rewards": [0.1, -0.5, 0.1]},
        {"prompt": [], "tools": "[]", "completions": [[{"c": 0}], [{"c": 1}]], "rewards": [-0.5, -0.5]},
    ]  # fmt: skip
    out, report = branch.trim_rows(rows, 4)
    assert [r["rewards"] for r in out] == [[-0.5, 1.6, -0.5, 1.6], [0.1, -0.5, 0.1]]
    assert [c[0]["c"] for c in out[0]["completions"]] == [1, 2, 3, 5]
    assert report == {"groups_in": 3, "groups_out": 2, "single_reward_dropped": 1, "keep": 4, "completions_out": 7}
