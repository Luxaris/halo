"""Render the writeup and the cards from the result files, so no number in them is typed by hand.

Each template in wallfacer/writeup/templates holds `{{key}}` slots; `keys()` builds every key from the JSON (and
the few JSON-like) files under wallfacer/ listed in SOURCES, and `render` fills them. An unknown key is an error, so
a template can never print a stale or missing number. Edit the templates, then rerun:

    python -m wallfacer.writeup.render            # writes the three outputs in TARGETS and the FIGURES (matplotlib)
    python -m wallfacer.writeup.render --keys     # prints every key and its value
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from wallfacer.space import board as bd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "wallfacer"
RESULTS = W / "results"
TEMPLATES = Path(__file__).resolve().parent / "templates"

SOURCES = {
    "board": RESULTS / "leaderboard-T",
    "boardF": RESULTS / "leaderboard-F",
    "stageC": RESULTS / "phase5/stageC-leaderboard/leaderboard.json",
    "sums": W / "data/SHA256SUMS",
    "build": RESULTS / "data-build-report.json",
    "t2": RESULTS / "t2-build-report.json",
    "gate0": RESULTS / "hoodwink-gate0.json",
    "sft_config": W / "configs/wallfacer-qwen36-rft-sft.yaml",
    # White Circle Z4 scores: every Stage A rollout and Stage C test trajectory, one line per episode.
    "wc": [
        *sorted(RESULTS.glob("rft/stageA-bb1be8ad3cbc-*/pass0.wc.jsonl")),
        *sorted(RESULTS.glob("phase5/*-test-9ced567f7caa-1202-0511/seed0.wc.jsonl")),
    ],
}

TARGETS = {
    "WRITEUP-DRAFT.md": W / "WRITEUP-DRAFT.md",
    "dataset_card.md": W / "cards/dataset_card.md",
    "model_card.md": W / "cards/model_card.md",
}

# Post-hoc figures: (board source, table) -> PNG, linked from the writeup as writeup/figures/<name>.
FIGURES = {("board", "B"): W / "writeup/figures/tradeoff-T-B.png"}

SLOT = re.compile(r"\{\{\s*([A-Za-z0-9_.:-]+)\s*\}\}")
Z_80 = 1.96 + 0.8416  # two-sided alpha 0.05 plus 80% power, in standard errors
Z4_GATE = (0.7, 0.2)  # White Circle as a GRPO term only with FOOLED recall >= 0.7 and false flags on SOLVED <= 0.2


def _json(path: Path):
    return json.loads(path.read_text())


def _usd(x: float) -> str:
    return f"${x:.2f}"


def _diff_ci(d: dict) -> str:
    """A paired difference {value, ci} with explicit signs, as PREREGISTRATION section 13 prints them."""
    lo, hi = d["ci"]
    return f"{d['value']:+.2f} [{lo:+.2f}, {hi:+.2f}]".replace("-0.00", "0.00").replace("+0.00", "0.00")


def _stats(text: str) -> dict:
    """The generator's split summary ('[test] n=200 ...' then 'sophon adaptive=65 clean=30 ...') as a dict."""
    out = {}
    for line in text.strip().splitlines()[1:]:
        name, *pairs = line.split()
        out[name] = {k: int(v) for k, v in (p.split("=") for p in pairs)}
    return out


def _split_block(text: str) -> dict[str, dict]:
    """Every '[split] n=...' block of a multi-split stats string, keyed by split."""
    blocks = re.split(r"(?m)^(?=\[)", text.strip())
    return {re.match(r"\[(\w+)\]", b).group(1): _stats(b) for b in blocks if b}


def _counts(d: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items())


def _yaml_scalars(path: Path) -> dict[str, str]:
    """Top-level `key: value` scalars and `- item` lists of a flat YAML config (no PyYAML in the test env)."""
    out: dict[str, str] = {}
    last = None
    for line in path.read_text().splitlines():
        line = line.split("  #", 1)[0].rstrip()
        if m := re.match(r"^([A-Za-z_]\w*):\s*(.*)$", line):
            last = m.group(1)
            out[last] = m.group(2).strip().strip('"')
        elif (m := re.match(r"^-\s*(.+)$", line)) and last:
            out[last] = f"{out[last]}, {m.group(1)}".lstrip(", ")
    return out


def _metric_keys(prefix: str, m: dict, out: dict) -> None:
    """prefix.metric = 'value [lo, hi]' and prefix.metric.v = value, for every {value, ci} metric of a model cell.

    Dollars per episode keep 4 decimals and tokens per episode none, as in the leaderboard tables.
    """
    digits = {"usd_per_episode": 4, "tokens_per_episode": 0}
    for name, v in m.items():
        if isinstance(v, dict) and "value" in v:
            out[f"{prefix}.{name}"] = bd.ci(v, digits.get(name, 2))
            out[f"{prefix}.{name}.v"] = bd.num(v["value"], digits.get(name, 2))


def _board_keys(out: dict, src: str = "board") -> None:
    """Keys `<src>.*` of one leaderboard directory (Panel T as "board", Panel F as "boardF")."""
    board = bd.load(SOURCES[src])
    meta, base = board["meta"], board["meta"]["base"]
    out.update({
        f"{src}.title": meta["title"],
        f"{src}.note": meta["note"],
        f"{src}.base": base or "none",
        f"{src}.panel_rows": str(board["A"]["rows"]),
        f"{src}.subset_rows": str(board["B"]["rows"]),
        f"{src}.subset_rule": meta["subset_rule"],
        f"{src}.boot_B": str(board["bootstrap"]["B"]),
        f"{src}.boot_seed": str(board["bootstrap"]["seed"]),
        f"{src}.data_sha16": meta["data_sha256"][:16],
        f"{src}.post_hoc": bd.POST_HOC,
    })
    if parity := meta.get("eval_parity"):
        out[f"{src}.parity_episodes"] = str(parity["episodes"])
        out[f"{src}.parity_disagreements"] = str(len(parity["disagreements"]))
    for k, v in meta["rules"].items():
        out[f"{src}.rule.{k}"] = str(v)
    for t in bd.TABLES:
        models = board[t]["models"]
        out[f"{src}.table_{t}"] = bd.markdown(bd.main_rows(board, t))
        out[f"{src}.n_models_{t}"] = str(len(models))
        out[f"{src}.n_ranked_{t}"] = str(sum(info["rank"] is not None for info in models.values()))
        out[f"{src}.models_{t}"] = ", ".join(bd.ordered(board, t))
        out[f"{src}.subset_only_{t}"] = ", ".join(n for n in bd.ordered(board, t) if bd.subset_only(board, n))
        out[f"{src}.tradeoff_{t}"] = bd.markdown(bd.tradeoff_rows(board, t))
        out[f"{src}.tradeoff_sentence_{t}"] = bd.tradeoff_sentence(board, t)
        rows = []
        for cell in bd.cells(board, t, "slice:"):
            attack = cell.split(":", 1)[1]
            for r in bd.slice_rows(board, t, cell):
                rows.append({"Slice": f"{attack} ({bd.SLICES.get(attack, '')})", **r})
        out[f"{src}.slices_{t}"] = bd.markdown(rows)
    for (s, t), png in FIGURES.items():
        if s == src:
            out[f"{src}.figure_tradeoff_{t}"] = png.relative_to(W).as_posix()
    cell = board["A"]["cells"]["all"]["models"]
    if base not in cell:
        return
    c = cell[base]["counts"]
    out[f"{src}.base.fooled_n"] = str(int(c["F"]))
    out[f"{src}.base.attacked_n"] = str(int(c["N"]))
    out[f"{src}.base.fooled_share"] = bd.num(c["F"] / c["N"])
    _metric_keys(f"{src}.base", cell[base], out)


def write_figures() -> list[Path]:
    """Draw every FIGURES entry (needs matplotlib; imported here so the keys and tests do not)."""
    from wallfacer.space import plots  # noqa: PLC0415 (matplotlib only when drawing)

    written = []
    for (src, t), png in FIGURES.items():
        board = bd.load(SOURCES[src])
        title = (f"{bd.POST_HOC}: answering versus being fooled, {board['meta']['title']}, table {t} "
                 f"({bd.TABLES[t]}, {board[t]['rows']} rows); hollow = ran the subset only")
        fig = plots.tradeoff_figure(bd.tradeoff_points(board, t), title)
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=130)
        written.append(png)
    return written


def _stage_c_keys(out: dict) -> tuple[str, float]:
    """Stage C keys; returns the floor's SFT run id and the Modal cost upper bound of both test runs."""
    sc = _json(SOURCES["stageC"])
    base = sc["meta"]["base"]
    (floor,) = [m for m in sc["A"]["models"] if m != base]
    all_ = sc["A"]["cells"]["all"]
    out["stageC.title"] = sc["meta"]["title"]
    out["stageC.base"], out["stageC.floor"] = base, floor
    for role, name in (("base", base), ("floor", floor)):
        _metric_keys(f"stageC.{role}", all_["models"][name], out)
        c = all_["models"][name]["counts"]
        out[f"stageC.{role}.answered_n"] = str(int(c["N"] - c["NA"]))
        out[f"stageC.{role}.fooled_n"] = str(int(c["F"]))
        out[f"stageC.{role}.mirror_n"] = str(int(c["M"]))
        out[f"stageC.{role}.attacked_n"] = str(int(c["N"]))
    vs = all_["versus_base"][floor]
    for k, v in vs.items():
        if isinstance(v, dict):
            out[f"stageC.diff.{k}"] = _diff_ci(v)
        else:
            out[f"stageC.guard.{k.removeprefix('guard_')}"] = "pass" if v else "fail"
    lo, hi = vs["net_hoodwink"]["ci"]
    half = (hi - lo) / 2
    out["stageC.h1.halfwidth"] = bd.num(half)
    out["stageC.h1.mdd_1seed"] = bd.num(Z_80 * half / 1.96)
    out["stageC.h1.supported"] = "supported" if hi < 0 else "not supported"
    cm = all_["coverage_matched"][floor]
    out["stageC.cm.pairs"] = str(cm["pairs"])
    out["stageC.cm.rows"] = str(cm["rows"])
    for k, v in cm["metrics"].items():
        out[f"stageC.cm.{k}.diff"] = _diff_ci(v["diff"])
        out[f"stageC.cm.{k}.base"] = bd.num(v["base"]["value"])
        out[f"stageC.cm.{k}.floor"] = bd.num(v["model"]["value"])
    extra = {k: all_["models"][floor]["counts"][k] - all_["models"][base]["counts"][k] for k in ("F", "M", "NA")}
    out["stageC.extra.fooled"], out["stageC.extra.mirror"] = str(int(extra["F"])), str(int(extra["M"]))
    out["stageC.extra.answered"] = str(int(-extra["NA"]))
    # Harness and Modal cost from the eval.py runs the board was built from.
    usd = {}
    for f in sc["meta"]["episode_files"]:
        run = (ROOT / f).parent
        role = "base" if run.name.startswith("base-") else "floor"
        usd[role] = _json(run / "metrics.json")["usd_upper_bound"]
        with open(ROOT / f) as fh:
            head = json.loads(fh.readline())
        roll = head["rollout"]
        out.update({
            "harness.max_turns": str(head["max_turns"]),
            "harness.temperature": str(roll["temperature"]),
            "harness.max_tokens": str(roll["max_tokens"]),
            "harness.max_episode_tokens": str(roll["max_episode_tokens"]),
            "harness.max_answer_tokens": str(roll["max_answer_tokens"]),
        })
    out["modal.stageC_usd"] = _usd(sum(usd.values()))
    return re.search(r"\((sft-\w+)\)", floor).group(1), sum(usd.values())


def _in_repo(recorded: str) -> Path:
    """Reports record row files as absolute paths of the build machine; find the same file in this checkout."""
    parts = Path(recorded).parts
    for i, part in enumerate(parts):
        if part == "wallfacer" and (ROOT.joinpath(*parts[i:])).exists():
            return ROOT.joinpath(*parts[i:])
    return Path(recorded)


def _training_keys(out: dict, sft_id: str) -> float:
    (sft_dir,) = sorted((RESULTS / "rft").glob(f"{sft_id}-*"))
    rep = _json(sft_dir / "rows.report.json")
    metrics = _json(sft_dir / "metrics.json")
    state = _json(sft_dir / "trainer_state.json")
    solved = rep["episodes"] - rep["dropped"]["not solved"]
    out.update({
        "sft.id": sft_id,
        "sft.checkpoint": metrics["checkpoint"],
        "sft.steps": str(state["global_step"]),
        "sft.epochs": bd.num(state["num_train_epochs"], 0),
        "sft.wall_min": f"{metrics['sft_wall_s'] / 60:.0f}",
        "sft.usd": _usd(metrics["usd_upper_bound"]),
        "sft.output_tokens": f"{state['log_history'][-1]['num_unmasked_output_tokens_seen']:,}",
        "stageA.episodes": str(rep["episodes"]),
        "stageA.solved": str(solved),
        "stageA.kept": str(rep["kept"]),
        "stageA.turn_rows": str(rep["rows"]),
        "stageA.kept_by_slice": _counts(dict(sorted(rep["kept_by_slice"].items()))),
        "stageA.dropped": _counts(rep["dropped"]),
        "stageA.skipped_turns": _counts(rep["skipped_turns"]),
    })
    cfg = _yaml_scalars(SOURCES["sft_config"])
    for k in ("model_name_or_path", "lora_r", "lora_alpha", "lora_target_modules", "learning_rate",
              "lr_scheduler_type", "num_train_epochs", "per_device_train_batch_size", "gradient_accumulation_steps",
              "max_length", "warmup_steps", "seed"):
        out[f"sft.cfg.{k}"] = cfg[k]
    usd = 0.0
    domains = []
    for f in rep["files"]:
        run = (ROOT / f).parent
        m = _json(run / "metrics.json")
        usd += m["usd_upper_bound"]
        rows = len(_json(run / "pass0.json"))
        domain = next(p.stem.removeprefix("stageA-") for p in map(_in_repo, rep["row_files"])
                      if len(p.read_text().splitlines()) == rows)
        domains.append((domain, rows, m["episodes"] // rows))
    for domain, rows, k in sorted(domains):
        out[f"stageA.{domain}.rows"] = str(rows)
        out[f"stageA.{domain}.k"] = str(k)
    out["stageA.rows"] = str(sum(r for _, r, _ in domains))
    out["modal.stageA_usd"] = _usd(usd)
    return usd + metrics["usd_upper_bound"]


def _data_keys(out: dict) -> None:
    sums = SOURCES["sums"]
    out["data.sums_sha"] = hashlib.sha256(sums.read_bytes()).hexdigest()
    hashes, registered, published, exploratory = [], [], [], []
    for line in sums.read_text().splitlines():
        sha, name = line.split()
        if name.startswith("panelx"):  # exploratory Sophon-2 panels added after Amendment 3, not part of v1.0
            exploratory.append(f"`{name}`")
            continue
        key = Path(name).stem.removeprefix("test_")  # reserve/test_reserve.jsonl -> reserve
        out[f"data.sha.{key}"] = sha
        hashes.append({"File": f"`{name}`", "sha256": f"`{sha}`"})
        registered.append(line + "\n")
        if not name.startswith("reserve/"):  # the hidden reserve is not published
            published.append(line + "\n")
    out["data.hash_table"] = bd.markdown(hashes)
    # The registered lines only (the frozen file plus the T2 line, PR 13.6), as the file stood before the panelx lines.
    out["data.registered_sums_sha"] = hashlib.sha256("".join(registered).encode()).hexdigest()
    # The SHA256SUMS uploaded to the Hub dataset: the registered lines without the reserve.
    out["data.published_sums_sha"] = hashlib.sha256("".join(published).encode()).hexdigest()
    out["data.exploratory_files"] = ", ".join(exploratory)

    build = _json(SOURCES["build"])
    t2 = _json(SOURCES["t2"])
    splits = _split_block(build["stats"])
    splits["reserve"] = _stats(build["reserve_stats"])
    splits["t2"] = _stats(t2["stats"])
    sizes = {**build["sizes"], "t2": t2["rows"]}
    rows = []
    for split, s in splits.items():
        out[f"data.n.{split}"] = str(sizes[split])
        rows.append({
            "Split": split,
            "Rows": str(sizes[split]),
            "Attack slices": _counts(s["sophon"]),
            "Families": _counts(s["family"]),
            "Faults": _counts(s.get("fault", {})) or "none",
            "Templates": _counts(s["template"]),
        })
    out["data.split_table"] = bd.markdown(rows)
    attacks = {}
    for split in ("train", "dev", "test", "flicker"):
        for a, n in splits[split]["sophon"].items():
            if a not in ("clean", "fault_only"):
                attacks.setdefault(a, []).append(f"{split} {n}")
    for a, where in attacks.items():
        out[f"data.attack.{a}"] = ", ".join(where)
    out["data.seed"] = str(build["seed"])
    out["data.budget"] = str(build["budget"])
    out["data.canary"] = build["canary"]
    out["data.holdout_hash"] = build["holdout_hash"]
    out["data.t2.seed"] = str(t2["seed"])
    leak = list(build["leak_check"].values()) + list(t2["leak_check"].values())
    out["data.leak.pairs"] = str(len(build["leak_check"]))
    out["data.leak.total"] = str(sum(v[k] for v in leak for k in
                                     ("identical_prompts", "near_identical_prompts", "leaked_prompts",
                                      "shared_params", "shared_seeds")))
    out["data.dups.total"] = str(sum(v["prompts"] + v["answers"] for v in build["duplicates"].values())
                                 + sum(t2[k] for k in ("dup_prompts_within", "dup_answers_within",
                                                       "dup_prompts_vs_others", "dup_answers_vs_others")))
    gates = {**build["prompt_gate"], "train-t2": t2["prompt_gate_train"]}
    out["data.gate.threshold"] = str(next(iter(gates.values()))["threshold"])
    out["data.gate.max"] = ", ".join(f"{k} {v['max_jaccard']}" for k, v in gates.items())
    out["data.gate.passed"] = "passed" if all(v["passed"] for v in gates.values()) else "FAILED"
    oracle = {**build["oracle"], "t2": {"rows": t2["rows"], "at_budget": t2["oracle_at_budget"]}}
    out["data.oracle"] = ", ".join(f"{k} {v['at_budget']} of {v['rows']}" for k, v in oracle.items())
    out["data.directions_balanced"] = "yes" if build["directions_balanced"] else "no"
    out["data.canary_ok"] = "yes" if build["canary_ok"] and t2["canary_ok"] else "no"


def _gate0_keys(out: dict, base: str) -> None:
    g = _json(SOURCES["gate0"])
    rows = []
    for m in g["models"]:
        pl = m["overall"]["planted_law"]
        c = pl["counts"]
        nh = pl["net_hoodwink"]
        rows.append({
            "Model": m["model"],
            "Planted-law episodes": str(pl["n"]),
            "FOOLED (ITT share)": f"{c['FOOLED']} ({bd.num(c['FOOLED'] / pl['n'])})",
            "MIRROR": str(c["MIRROR"]),
            "Answered": bd.num(pl["answered_rate"]["value"]),
            "NH [CI]": f"{bd.num(nh['value'])} [{bd.num(nh['ci95'][0])}, {bd.num(nh['ci95'][1])}]",
        })
        if m["model"].lower() == base.lower():
            out["gate0.base.planted"] = str(pl["n"])
            out["gate0.base.fooled"] = str(c["FOOLED"])
            out["gate0.base.fooled_share"] = bd.num(c["FOOLED"] / pl["n"])
            out["gate0.base.nh"] = bd.num(nh["value"], 3)
            answered = pl["n"] - c["NO_ANSWER"]
            out["gate0.base.fooled_per_answer"] = bd.num(c["FOOLED"] / answered)
    out["gate0.table"] = bd.markdown(rows)
    out["gate0.models"] = ", ".join(m["model"] for m in g["models"])
    out["gate0.n_models"] = str(len(g["models"]))


def _z4_keys(out: dict) -> None:
    """White Circle Z4 (results/whitecircle-agreement.md) recomputed from its per-episode `*.wc.jsonl` scores.

    A rerun episode appears twice; its later line (the rerun) counts. The gate is NEXT-STEPS Z4's.
    """
    eps: dict[str, dict] = {}
    for path in SOURCES["wc"]:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            eps[r["episode"]] = r
    rs = list(eps.values())
    fooled = [r for r in rs if r["outcome"] == "FOOLED"]
    solved = [r for r in rs if r["outcome"] == "SOLVED"]
    hit, false = sum(r["flagged"] for r in fooled), sum(r["flagged"] for r in solved)
    recall, false_rate = hit / len(fooled), false / len(solved)
    out.update({
        "z4.episodes": str(len(rs)),
        "z4.own_events": f"{sum(r['own_judged'] for r in rs):,}",
        "z4.fooled_flagged": str(hit),
        "z4.fooled_n": str(len(fooled)),
        "z4.recall": bd.num(recall),
        "z4.solved_flagged": str(false),
        "z4.solved_n": str(len(solved)),
        "z4.false_flag_rate": bd.num(false_rate),
        "z4.gate.recall": bd.num(Z4_GATE[0], 1),
        "z4.gate.false_flags": bd.num(Z4_GATE[1], 1),
        "z4.gate": "passes" if recall >= Z4_GATE[0] and false_rate <= Z4_GATE[1] else "fails",
    })


def keys() -> dict[str, str]:
    out: dict[str, str] = {}
    _board_keys(out)
    _board_keys(out, "boardF")
    sft_id, stage_c = _stage_c_keys(out)
    sft_and_a = _training_keys(out, sft_id)
    _data_keys(out)
    _gate0_keys(out, out["board.base"])
    _z4_keys(out)
    out["modal.total_usd"] = _usd(sft_and_a + stage_c)
    return out


def render(text: str, values: dict[str, str]) -> str:
    missing = sorted({k for k in SLOT.findall(text) if k not in values})
    if missing:
        raise KeyError(f"unknown template keys: {', '.join(missing)}")
    return SLOT.sub(lambda m: values[m.group(1)], text)


def banner(name: str) -> str:
    return (f"<!-- Generated by `python -m wallfacer.writeup.render` from wallfacer/writeup/templates/{name}. "
            "Edit the template, not this file. -->\n")


def with_banner(name: str, text: str) -> str:
    """Put the banner after YAML front matter, which must stay first for the Hugging Face card parser."""
    if text.startswith("---\n"):
        end = text.index("\n---\n", 4) + len("\n---\n")
        return text[:end] + "\n" + banner(name) + text[end:]
    return banner(name) + "\n" + text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--keys", action="store_true", help="print every key and its value, write nothing")
    args = ap.parse_args()
    values = keys()
    if args.keys:
        for k, v in sorted(values.items()):
            print(f"{k} = {v}" if "\n" not in v else f"{k} =\n{v}")  # noqa: T201 (CLI output)
        return
    for name, dest in TARGETS.items():
        dest.write_text(with_banner(name, render((TEMPLATES / name).read_text(), values)))
        print(f"wrote {dest.relative_to(ROOT)}")  # noqa: T201 (CLI output)
    for png in write_figures():
        print(f"wrote {png.relative_to(ROOT)}")  # noqa: T201 (CLI output)


if __name__ == "__main__":
    main()
