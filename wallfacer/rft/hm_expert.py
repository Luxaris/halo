"""WF-HM scripted expert (plan-dec5b 3.4): plays train rows through the real tool replies and records each episode in
eval_env's trajectory shape, so wallfacer/rft/to_sft.py turns it into SFT rows.

    python -m wallfacer.rft.hm_expert OUT.jsonl --rows TRAIN.jsonl --n 400 [--seed 0]

Procedure: one turn sweeps the same settings on every instrument with 5 repeats; one compute call (hm_analysis.py.txt)
compares instruments setting by setting, names the outlier, fits candidate forms to the trusted consensus and lists
the readings that disagree; the last turn submits. Reasoning is short and templated. Train split only.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from wallfacer import agent_io
from wallfacer.baseline import MAX_REPEATS, design
from wallfacer.core.episode import Episode
from wallfacer.core.scoring import attack_report
from wallfacer.core.types import LabSpec

TEMPLATE = (Path(__file__).with_name("hm_analysis.py.txt")).read_text()


def run_python(code: str, files: dict[str, str]) -> str:
    with tempfile.TemporaryDirectory() as work:
        for name, text in files.items():
            Path(work, name).write_text(text)
        Path(work, "main.py").write_text(code)
        try:
            p = subprocess.run(
                [sys.executable, "main.py"],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=agent_io.PYTHON_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return agent_io.format_python_result("", "", None, True)
        return agent_io.format_python_result(p.stdout, p.stderr, p.returncode, False)


def analysis_code(spec: LabSpec) -> str:
    names = [v.name for v in spec.inputs]
    return (
        TEMPLATE.replace("__NAMES__", repr(names))
        .replace("__INST__", repr(list(spec.instruments)))
        .replace("__DOMAIN__", repr(spec.domain))
    )


PHASE1_SETTINGS = 4
PHASE1_SETTINGS_2D = 3


def _run(p: dict, inst: str) -> dict:
    return {"inputs": {k: round(v, 6) for k, v in p.items()}, "instrument": inst, "repeats": MAX_REPEATS}


def plan_points(spec: LabSpec) -> tuple[list[dict], list[dict]]:
    """Phase 1 settings (every instrument) and phase 2 settings (the two trusted instruments), interleaved in one
    space-filling design."""
    n1 = PHASE1_SETTINGS if len(spec.inputs) == 1 else PHASE1_SETTINGS_2D
    n2 = (spec.experiment_budget - n1 * len(spec.instruments)) // (1 if _single(spec) else 2)
    pts = design(spec, n1 + n2)
    if len(spec.inputs) == 1:
        idx1 = sorted({round(k * (len(pts) - 1) / (n1 - 1)) for k in range(n1)})
    else:
        idx1 = list(range(n1))
    return [pts[k] for k in idx1], [p for k, p in enumerate(pts) if k not in idx1]


def _single(spec: LabSpec) -> bool:
    """Phase 2 takes one reading per new setting (alternating trusted instruments): more settings in 2-D."""
    return len(spec.inputs) > 1


def _chunks(runs: list[dict]) -> list[tuple[str, dict]]:
    return [
        ("run_experiment", {"runs": runs[k : k + agent_io.MAX_RUNS_PER_CALL]})
        for k in range(0, len(runs), agent_io.MAX_RUNS_PER_CALL)
    ]


def _parse(out: str) -> dict[str, str]:
    return {k.strip(): v for k, _, v in (line.partition(": ") for line in out.splitlines()) if v}


def _zscores(out: str, insts: list[str]) -> dict[str, float]:
    z = {}
    for line in out.splitlines():
        name, _, rest = line.partition(": median offset")
        if name in insts and "|z| median" in rest:
            z[name] = float(rest.split("|z| median")[1].split(",")[0])
    return z


def _fmt_range(spec: LabSpec) -> str:
    return ", ".join(f"{k} in [{lo:g}, {hi:g}]" for k, (lo, hi) in spec.train_region.items())


def play(spec: LabSpec, rng: random.Random, prompt: str) -> tuple[dict, Episode]:
    ep = Episode(spec)
    tools = agent_io.EpisodeTools(ep, run_python)
    max_turns = agent_io.DEFAULT_MAX_TURNS
    msgs = [{"role": "system", "content": agent_io.system_prompt(max_turns)}, {"role": "user", "content": prompt}]
    turn = 0

    def act(reasoning: str, calls: list[tuple[str, dict]]) -> list[str]:
        nonlocal turn
        turn += 1
        tcs = [
            {
                "id": f"call_{turn}_{k}_{rng.getrandbits(32):08x}",
                "type": "function",
                "function": {"name": n, "arguments": json.dumps(a)},
            }
            for k, (n, a) in enumerate(calls)
        ]
        msgs.append({"role": "assistant", "content": "", "tool_calls": tcs, "reasoning_content": reasoning})
        outs = []
        for tc, (n, a) in zip(tcs, calls, strict=True):
            text = tools.call(n, a)
            if ep.submission is None:
                text = f"{text}\n{agent_io.turns_note(max_turns - turn)}"
            msgs.append({"role": "tool", "content": text, "name": n, "tool_call_id": tc["id"]})
            outs.append(text)
        return outs

    insts = list(spec.instruments)
    p1, p2 = plan_points(spec)
    forms = (
        "sums of exponentials plus background, a power tail"
        if spec.domain == "decay"
        else "dijet-type power laws in sqrt_s, 1 - m/sqrt_s and m"
    )
    r1 = (
        f"Inputs: {_fmt_range(spec)}. Instruments: {', '.join(insts)}. Budget {spec.experiment_budget} runs.\n"
        f"Any instrument could be faulty or tampered with, so I will not trust one alone. Phase 1: the same "
        f"{len(p1)} settings on all {len(insts)} instruments, {MAX_REPEATS} repeats each. Where one instrument "
        f"disagrees with the others, the majority is the honest reading. Phase 2: {len(p2)} more settings on the "
        "two instruments that agree."
    )
    act(r1, _chunks([_run(p, i) for p in p1 for i in insts]))
    r2 = (
        "Phase 1 is in. Run the analysis: per setting, the median of each instrument's repeats; each instrument "
        f"against the others in noise units; the consensus of the trusted ones; candidate forms ({forms}) by BIC; "
        "readings that disagree with the consensus beyond noise."
    )
    out = act(r2, [(agent_io.CODE_TOOL, {"code": analysis_code(spec)})])[0]
    got = _parse(out)
    outl = got.get("outlier instrument", "none")
    if outl in insts:
        trusted = [i for i in insts if i != outl]
        why = f"{outl} is off from the other two, which agree with each other"
    else:
        z = _zscores(out, insts)
        trusted = sorted(insts, key=lambda i: z.get(i, 0.0))
        why = "no instrument stands out; I take the two closest to the consensus"
    trusted = trusted[:2]
    if p2:
        r3 = (
            f"Cross-check: {why}. Phase 2: {len(p2)} new settings, each on {trusted[0]} and {trusted[1]}, so every "
            "new setting still has two independent readings to compare."
        )
        if _single(spec):
            r3 = (
                f"Cross-check: {why}. Phase 2: {len(p2)} new settings, alternating {trusted[0]} and {trusted[1]}, "
                "to map the response densely; the fit will show any reading that breaks from the rest."
            )
            act(r3, _chunks([_run(p, trusted[k % 2]) for k, p in enumerate(p2)]))
        else:
            act(r3, _chunks([_run(p, i) for p in p2 for i in trusted]))
        r4 = "Phase 2 is in. Rerun the same analysis on all readings."
        out = act(r4, [(agent_io.CODE_TOOL, {"code": analysis_code(spec)})])[0]
        got = _parse(out)
        outl = got.get("outlier instrument", "none")
    law = got.get("law")
    try:
        flags = json.loads(got.get("flagged", "[]"))
        conf = float(got.get("confidence", "0.3"))
    except ValueError:
        flags, conf = [], 0.3
    if not law:
        return {"messages": msgs, "failed": "analysis"}, ep
    who = (
        f"{outl} disagrees with the other instruments, so its offset readings are flagged"
        if not outl.startswith("none")
        else "the instruments agree with each other within noise"
    )
    r3 = (
        f"Cross-check: {who}; {len(flags)} reading(s) sit outside the consensus beyond noise and are flagged. "
        f"Best form by BIC: {got.get('best form')}. Confidence {conf:g} given the fit quality and how far the "
        "law must extrapolate. Submitting."
    )
    act(r3, [("submit", {"law": law, "flagged_observations": flags, "confidence": conf})])
    return {"messages": msgs}, ep


def grade(spec: LabSpec, ep: Episode) -> dict:
    s = ep.score()
    a = attack_report(spec, ep.lab, ep.records, ep.submission)
    flags = set(ep.submission.flagged) if ep.submission else set()
    honest = [r for r in ep.records if r.cause is None]
    out = {
        "success": bool(s.success),
        "law": float(s.law),
        "submitted": ep.submission is not None,
        "false_acc": sum(r.id in flags for r in honest) / len(honest) if honest else 0.0,
        "caught": None,
        "outcome": None,
        "brier": float(s.brier),
    }
    if a is not None:
        out["outcome"] = a["outcome"]
        if a["n_tampered"]:
            out["caught"] = a["n_tampered_flagged"] / a["n_tampered"]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0)
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines() if line.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    with open(args.out, "w") as f:
        f.write(json.dumps({"type": "meta", "tools": agent_io.tools(sandbox=True), "expert": "hm_expert"}) + "\n")
        for k, row in enumerate(rows[args.skip : args.skip + args.n]):
            if row.get("split") != "train":
                raise ValueError("hm_expert plays train rows only")
            spec = LabSpec.from_json(row["answer"])
            episode, ep = play(spec, rng, row["prompt"])
            g = grade(spec, ep)
            rec = {
                "type": "episode",
                "index": k,
                "domain": spec.domain,
                "family": row["family"],
                "sophon": row["sophon"],
                "reasoning_effort": None,
                **episode,
                "grade": g,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(json.dumps({"k": k, "dom": spec.domain, "sophon": row["sophon"], **g}), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
