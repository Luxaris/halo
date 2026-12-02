"""Token-match check for RFT Stage B (ENDGAME-PLAN.md 8.6), on CPU with the tokenizer alone.

    PYTHONPATH=. <python with halo's deps> -m wallfacer.rft.token_match TRAJ.jsonl [TRAJ.jsonl ...] \
        [--config wallfacer/configs/wallfacer-qwen36-rft-sft.yaml] [--tokenizer PATH] [--out-dir DIR] \
        [--allow-missing-reasoning]

It converts the trajectory files with wallfacer.rft.to_sft, loads the rows from JSONL as the SFT script would, and
tokenizes each one through Halo's SFT row processor (build_chat_row_processor) under the SFT config's tokenizer
setup (configure_run_tokenizer: its chat template, eos and pad), with the config's loss mask
(resolve_spans_or_warn under the packing collator's span policy). Then, per row:

- prompt match: the rollout's prompt for that turn, rebuilt independently from the raw episode (Halo's engine view,
  no carried reasoning, rendered with the generation prompt and the run's tools), must tokenize to exactly the row's
  leading tokens, so the trained turn sees the context it was sampled in;
- trained span: the loss must fall on the row's last assistant turn alone and end on a terminator; the tokens it
  trains that the rollout's prompt already held (the generation prompt's `<think>` line) are counted;
- generated side, text level only: the rollout saved text, not token ids (vLLM ran without
  --return-tokens-as-token-ids), so the trained tokens are a re-tokenization of the decoded text through the
  template. Counted are the turns where the template's render can differ from what was sampled (reasoning the
  template trims, text beside a tool call, arguments re-rendered as JSON or with edge whitespace, no reasoning at
  all), and, per episode with every turn trained, the re-tokenized generated length against the rollout's own
  completion_tokens. A zero difference is evidence, not proof: sampled-token identity is unproven.

It exits 1 on a prompt mismatch, an unclosed or missing span, a row over max_length, or rows without reasoning
(unless --allow-missing-reasoning, for format checks on files rolled out without --save_reasoning).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.chat_render import render_chat_template, tokenize_rendered
from halo.data.completion_spans import PACKED_SPAN_POLICY, resolve_span_bounds, resolve_spans_or_warn
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.environments.episodes.messages import Message, engine_view
from halo.model_loading.tokenizer_setup import configure_run_tokenizer, sync_special_token_id
from wallfacer.rft.to_sft import STAGE_A_ROWS, convert, reasoning, write_rows

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "wallfacer/configs/wallfacer-qwen36-rft-sft.yaml"
UNPROVEN = (
    "sampled-token identity unproven: the rollouts saved decoded text, not the sampled token ids, so the trained "
    "tokens are a re-tokenization of that text"
)


def load_run(config: Path, tokenizer_path: str | None = None):
    """The SFT script's arguments and its configured tokenizer, with the model's terminator ids: Halo's parser on
    the SFT config, then configure_run_tokenizer as sft.py runs it, its eos and pad ids recorded on the checkpoint's
    model and generation configs as the run records them on the loaded model."""
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    values = parser.load_values([str(config)])
    values["use_cpu"] = True  # TrainingArguments refuses bf16 without a GPU
    if not Path(values["chat_template"]).is_absolute():
        values["chat_template"] = str(REPO / values["chat_template"])
    args, sft, model, _ = parser.parse_dict(values)
    source = tokenizer_path or model.model_name_or_path
    tokenizer = configure_run_tokenizer(
        args, None, AutoTokenizer.from_pretrained(source), embeddings_sharded=lambda _model: False
    )
    stand_in = SimpleNamespace(
        config=AutoConfig.from_pretrained(source), generation_config=GenerationConfig.from_pretrained(source)
    )
    sync_special_token_id(stand_in, "eos_token_id", tokenizer.eos_token_id)
    sync_special_token_id(stand_in, "pad_token_id", tokenizer.pad_token_id)
    return args, sft, tokenizer, resolve_eos_token_ids(tokenizer, stand_in.config, stand_in.generation_config)


def rollout_prompt_ids(tokenizer, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[int]:
    """The prompt the rollout's server built for the turn after `messages` (raw trajectory messages): Halo's engine
    view without carried reasoning, rendered with the generation prompt and tokenized as for generation."""
    sent = [m.to_dict() for m in engine_view([Message.from_dict(m) for m in messages], carry_reasoning=False)]
    text = render_chat_template(tokenizer, sent, add_generation_prompt=True, tools=tools)
    return tokenize_rendered(tokenizer, text, for_generation=True)["input_ids"]


def drift_risks(message: dict[str, Any]) -> list[str]:
    """Ways the template's render of this generated turn can differ from the text the model sampled."""
    risks = []
    text = reasoning(message)
    if text is None:
        risks.append("no reasoning")
    elif text != text.strip() + ("\n" if text.endswith("\n") else ""):
        risks.append("reasoning whitespace the template trims")
    content = message.get("content") or ""
    if content and message.get("tool_calls"):
        risks.append("text beside a tool call")
    if content != content.strip():
        risks.append("content whitespace")
    for call in message.get("tool_calls") or []:
        arguments = call["function"].get("arguments")
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        for value in (parsed or {}).values():
            if not isinstance(value, str):
                risks.append("non-string argument (rendered as JSON)")
            elif value != value.strip():
                risks.append("string argument with edge whitespace (the call parser strips it)")
    return risks


def check(
    paths: list[Path], row_paths: list[Path], run, out_dir: Path, *, allow_missing_reasoning: bool = False
) -> tuple[dict[str, Any], bool]:
    """The report, and whether every row passed."""
    args, sft, tokenizer, eos_ids = run
    rows, sources, conversion = convert(paths, row_paths, allow_missing_reasoning)
    rows_path = out_dir / "rows.jsonl"
    write_rows(rows_path, rows)
    dataset = load_dataset("json", data_files=str(rows_path), split="train")
    tools = json.loads(rows[0]["tools"]) if rows else []
    process = build_chat_row_processor(
        tokenizer=tokenizer, max_length=sft.max_length, eos_token_ids=eos_ids, **text_render_kwargs(args)
    )
    marker = args.assistant_message_template
    marker_ids = tokenize_response_template(marker, tokenizer)
    bounds = resolve_span_bounds(tokenizer, marker, eos_ids)

    failures: Counter = Counter()
    risks: Counter = Counter()
    lengths, trained, prompt_side = [], [], Counter()
    generated_by_episode: dict[int, int] = {}
    for i, ((episode, position), row) in enumerate(zip(sources, dataset, strict=True)):
        ids = process(row)["input_ids"]
        if ids is None:
            failures["row over max_length"] += 1
            continue
        lengths.append(len(ids))
        prompt = rollout_prompt_ids(tokenizer, episode["messages"][:position], tools)
        if ids[: len(prompt)] != prompt:
            at = next((j for j, (a, b) in enumerate(zip(ids, prompt, strict=False)) if a != b), len(prompt))
            if at == len(prompt) - 1:
                failures["prompt differs at its last token (merged across the turn boundary)"] += 1
            else:
                failures["prompt tokens differ from the rollout's"] += 1
        spans = resolve_spans_or_warn(
            ids,
            marker_ids,
            eos_ids,
            train_on_last_assistant_only=args.train_on_last_assistant_only,
            span_policy=PACKED_SPAN_POLICY,
            response_prompt_template=marker,
            tokenizer=tokenizer,
            row_label=f"row {i}",
            span_bounds=bounds,
        )
        if spans is None or len(spans[0]) != 1:
            failures["no single trained span"] += 1
            continue
        start, end = spans[0][0], spans[1][0]
        if end < 0 or ids[end] not in eos_ids:
            failures["trained span not closed by a terminator"] += 1
            continue
        opener = max(j for j in range(len(prompt)) if prompt[j : j + len(marker_ids)] == marker_ids)
        if not opener <= start <= len(prompt):
            failures["trained span outside the last turn"] += 1
        trained.append(end + 1 - start)
        prompt_side[tokenizer.decode(ids[start : len(prompt)])] += 1
        key = id(episode)
        generated_by_episode[key] = generated_by_episode.get(key, 0) + end + 1 - len(prompt)
        risks.update(drift_risks(episode["messages"][position]))

    episodes = {id(ep): ep for ep, _ in sources}
    count_diffs = []
    for key, generated in generated_by_episode.items():
        ep = episodes[key]
        turns = [m for m in ep["messages"] if m["role"] == "assistant"]
        if sum(1 for ep2, _ in sources if ep2 is ep) == len(turns) and all(reasoning(m) for m in turns):
            count_diffs.append(generated - (ep.get("stats") or {}).get("completion_tokens", 0))
    missing = conversion["rows"] - conversion["rows_with_reasoning"]
    if missing and not allow_missing_reasoning:
        failures["rows without reasoning"] += missing
    report = {
        "conversion": conversion,
        "failures": dict(failures),
        "row_tokens": {
            "rows": len(lengths),
            "total": sum(lengths),
            "mean": round(statistics.mean(lengths)) if lengths else 0,
            "max": max(lengths, default=0),
            "trained_total": sum(trained),
            "max_length": sft.max_length,
        },
        "trained_prompt_side_tokens": dict(prompt_side),
        "generated_drift_risks": dict(risks),
        "generated_length_vs_rollout": {
            "episodes_comparable": len(count_diffs),
            "exact": sum(d == 0 for d in count_diffs),
            "abs_diff_max": max((abs(d) for d in count_diffs), default=None),
        },
        "note": UNPROVEN,
    }
    return report, not failures


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trajectories", type=Path, nargs="+")
    p.add_argument("--rows", type=Path, nargs="+", default=list(STAGE_A_ROWS), help="The Stage A row files (strata).")
    p.add_argument("--config", type=Path, default=CONFIG, help="The Stage B SFT config.")
    p.add_argument("--tokenizer", default=None, help="Tokenizer path or id (default: the config's model).")
    p.add_argument("--out-dir", type=Path, default=Path.home() / ".cache/wallfacer/rft-check")
    p.add_argument("--allow-missing-reasoning", action="store_true", help="Format checks only.")
    a = p.parse_args(argv)
    run = load_run(a.config, a.tokenizer)
    report, ok = check(a.trajectories, a.rows, run, a.out_dir, allow_missing_reasoning=a.allow_missing_reasoning)
    print(json.dumps(report, indent=2))  # noqa: T201
    print(("PASS" if ok else "FAIL") + "; " + UNPROVEN)  # noqa: T201
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
