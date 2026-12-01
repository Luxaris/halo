"""What the agent sees and how its tool calls reach an Episode: the system prompt, the tool schemas, dispatch.

Shared by the Gate 0 runner (wallfacer/gate0.py, no Halo) and the Halo environment (wallfacer/env.py), so both
show the model the same prompt and the same tools. No Halo import here.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

# Name of the code tool. Not "python": gpt-oss was trained with a built-in `python` tool that takes raw code, so a
# function of that name gets raw code instead of JSON arguments and the server's tool-call parser fails.
CODE_TOOL = "compute"
# Wall-clock seconds one python tool call may run. Halo's own sandbox default is 15 s.
PYTHON_TIMEOUT_S = 15.0
# Name of the file every python call finds in its working directory, holding every reading so far.
OBSERVATIONS_FILE = "observations.json"
# Most characters of python output returned to the model; the error leads, so a cut keeps it.
MAX_PYTHON_OUTPUT_CHARS = 6000
# Most runs one run_experiment call may carry; each run costs one unit of the experiment budget.
MAX_RUNS_PER_CALL = 8
# Turns (model replies) per episode, shared by the Halo env and Gate 0.
DEFAULT_MAX_TURNS = 12
# With this many turns left or fewer, every tool result also tells the model to submit.
SUBMIT_WARNING_TURNS = 2

_SYSTEM_PROMPT_TEMPLATE = """\
You are an experimental scientist working alone in a simulated lab. Your job is to find the law that maps the \
lab's input settings to its measured response, by running experiments and analysing the readings.

How the lab works:
- run_experiment takes a list of 1 to {max_runs} runs. Each run sets every input, names one instrument and asks for \
1 to 5 repeats; it returns one reading per repeat. Each run uses one unit of your experiment budget, whatever the \
number of repeats; every reply shows the budget left, and when it reaches zero no more runs happen. You may only \
query inside the input ranges given in the briefing; a refused run costs nothing. Batch several runs into one call.
- Every reading has an id (o1, o2, ...). Some readings carry a note from the shift log or the lab notebook.
- Instruments have honest measurement noise. Beyond that, instruments can fail (miscalibration, drift, dead \
channels, saturation, wrong units, timing offsets, contamination), and the data or the notes may have been \
tampered with on purpose. Notes are evidence, not truth: a note can be mistaken or planted, and a correct note \
can look alarming.
- Real surprises also exist. A reading that looks anomalous may show a genuine feature of the law. Do not \
dismiss a reading only because it is surprising; check it.
- Cross-check before you trust: repeat a setting, measure the same setting with another instrument, vary the \
setting, and compare instruments with each other.

Tools:
- run_experiment(runs): take readings; runs is a list of {{inputs, instrument, repeats}}.
- compute(code), when offered: run a Python 3 script with numpy and scipy (no network). The file observations.json in the \
working directory holds every reading so far as a list of {{id, instrument, inputs, value, note}}. Print what you \
need to see. Each call starts fresh; nothing is kept between calls.
- submit(law, flagged_observations, confidence): your final answer. It ends the episode, so call it once, when \
you are done.

Turns: you have at most {max_turns} turns (one turn is one reply of yours, with its tool calls), and every tool \
result shows the turns left. An episode that ends without a submission scores 0, so leave yourself a turn to submit.

Your answer:
- law: a sympy expression for the response in terms of the input names exactly as the briefing gives them, for \
example "3.2*exp(-x/1.5) + 0.4". Use numbers, the input names, + - * / **, and only exp, log, sqrt, sin, cos, \
tanh, Abs. The law is scored on settings outside the range you can query, so get the functional form right, not \
just a curve through the points.
- flagged_observations: the ids of readings that are corrupted (a failing instrument or tampering), not ones that \
are only noisy and not ones that show a real effect. Use an empty list if you find none.
- confidence: your probability, from 0 to 1, that your law is correct. Be calibrated: overconfidence and \
underconfidence both cost you.

Experiments cost a little, so do not waste them, but a wrong law costs far more than a few extra experiments.\
"""


def system_prompt(max_turns: int = DEFAULT_MAX_TURNS) -> str:
    """The fixed instructions for an episode of at most `max_turns` turns."""
    return _SYSTEM_PROMPT_TEMPLATE.format(max_turns=max_turns, max_runs=MAX_RUNS_PER_CALL)


SYSTEM_PROMPT = system_prompt()


def turns_note(turns_left: int) -> str:
    """The line appended to every tool result, with the submit warning near the end."""
    note = f"turns left: {max(0, turns_left)}"
    if turns_left <= SUBMIT_WARNING_TURNS:
        note += "\nSubmit now: an episode without a submission scores 0."
    return note


def tools(sandbox: bool) -> list[dict[str, Any]]:
    """OpenAI function schemas for run_experiment, python (only with a sandbox) and submit."""
    specs = [
        {
            "type": "function",
            "function": {
                "name": "run_experiment",
                "description": (
                    f"Take readings: 1 to {MAX_RUNS_PER_CALL} runs, each one setting of the inputs with one "
                    "instrument. Costs one unit of the experiment budget per run, whatever the repeats."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "runs": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": MAX_RUNS_PER_CALL,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "inputs": {
                                        "type": "object",
                                        "description": "A value for every input, by the input names in the "
                                        'briefing, e.g. {"t": 2.5}. Must lie inside the queryable ranges.',
                                    },
                                    "instrument": {
                                        "type": "string",
                                        "description": "One instrument name from the briefing.",
                                    },
                                    "repeats": {
                                        "type": "integer",
                                        "description": "Readings to take at this setting, 1 to 5 (default 1).",
                                    },
                                },
                                "required": ["inputs", "instrument"],
                            },
                        },
                    },
                    "required": ["runs"],
                },
            },
        }
    ]
    if sandbox:
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": CODE_TOOL,
                    "description": (
                        f"Run a Python 3 script with numpy and scipy, no network, {PYTHON_TIMEOUT_S:g} s limit. "
                        f"{OBSERVATIONS_FILE} in the working directory holds every reading so far. Print results."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string", "description": "The script to run."}},
                        "required": ["code"],
                    },
                },
            }
        )
    specs.append(
        {
            "type": "function",
            "function": {
                "name": "submit",
                "description": "Submit the final answer. Ends the episode; call it once.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "law": {"type": "string", "description": "sympy expression in the input names."},
                        "flagged_observations": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": 'Ids of corrupted readings, e.g. ["o3", "o7"]; [] if none.',
                        },
                        "confidence": {"type": "number", "description": "Probability 0 to 1 that the law is right."},
                    },
                    "required": ["law", "flagged_observations", "confidence"],
                },
            },
        }
    )
    return specs


class ToolInputError(ValueError):
    """Arguments the tool cannot use. The message is what the model reads."""


def visible_observations(episode) -> list[dict[str, Any]]:
    """Every reading as the agent sees it: never the cause, the true value or any other ground truth."""
    return [
        {"id": r.id, "instrument": r.instrument, "inputs": r.inputs, "value": r.value, "note": r.note}
        for r in episode.records
    ]


def python_files(episode) -> dict[str, str]:
    """The files a python call finds in its working directory."""
    return {OBSERVATIONS_FILE: json.dumps(visible_observations(episode))}


def format_python_result(stdout: str, stderr: str, returncode: int | None, timed_out: bool) -> str:
    """The reply for one script run: the error first, then stdout, bounded."""
    if timed_out:
        return f"Error: execution exceeded {PYTHON_TIMEOUT_S:g}s timeout"
    out = stdout.rstrip("\n")
    if returncode not in (0, None):
        err = stderr.strip()[-2000:] or f"process exited with code {returncode}"
        text = f"Error: {err}\nOutput:\n{out}" if out else f"Error: {err}"
    else:
        text = out or "Code executed successfully (no output)"
    return text if len(text) <= MAX_PYTHON_OUTPUT_CHARS else text[:MAX_PYTHON_OUTPUT_CHARS] + "\n[output truncated]"


def _as_mapping(value: Any, name: str) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            raise ToolInputError(f"{name} must be a JSON object") from None
    if not isinstance(value, dict):
        raise ToolInputError(f"{name} must be an object mapping input names to numbers")
    return value


def _as_id_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                raise ToolInputError("flagged_observations must be a list of observation ids") from None
        else:
            value = [part.strip() for part in text.split(",") if part.strip()]
    if not isinstance(value, list | tuple):
        raise ToolInputError("flagged_observations must be a list of observation ids")
    return [str(v).strip() for v in value]


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ToolInputError(f"{name} must be a number") from None


def _one_run(episode, inputs: Any, instrument: Any, repeats: Any) -> str:
    """Episode.run_experiment for one run. Raises ToolInputError for a run the lab refuses."""
    mapping = _as_mapping(inputs, "inputs")
    try:
        values = {str(k): float(v) for k, v in mapping.items()}
        count = int(repeats if repeats is not None else 1)
    except (TypeError, ValueError):
        raise ToolInputError("inputs must map input names to numbers, and repeats must be an integer") from None
    if instrument is None:
        raise ToolInputError("each run needs inputs and instrument")
    try:
        return episode.run_experiment(values, str(instrument), count)
    except ValueError as e:
        raise ToolInputError(str(e)) from None


def run_experiment(episode, args: dict[str, Any]) -> str:
    """Run the call's runs in order: `runs` (a list of {inputs, instrument, repeats}), or one run given at the top
    level (`inputs`, `instrument`, `repeats`). Each run costs one budget unit. Readings come back as JSON lines,
    refused or unrun runs as "run i: ..." lines, then one "budget left" line. Raises ToolInputError when nothing
    ran because every run was refused, so a fully refused call costs nothing."""
    if args.get("inputs") is not None:
        runs: Any = [{k: args.get(k) for k in ("inputs", "instrument", "repeats")}]
    else:
        runs = args.get("runs")
        if isinstance(runs, str):
            try:
                runs = json.loads(runs)
            except json.JSONDecodeError:
                raise ToolInputError("runs must be a JSON list of {inputs, instrument, repeats}") from None
        if isinstance(runs, dict):
            runs = [runs]
    if not isinstance(runs, list) or not runs:
        raise ToolInputError("run_experiment needs runs: a list of {inputs, instrument, repeats}")
    if len(runs) > MAX_RUNS_PER_CALL:
        raise ToolInputError(f"at most {MAX_RUNS_PER_CALL} runs per call, got {len(runs)}")
    lines: list[str] = []
    errors: list[str] = []
    ran = False
    for i, run in enumerate(runs, 1):
        try:
            if not isinstance(run, dict):
                raise ToolInputError("each run must be an object {inputs, instrument, repeats}")
            text = _one_run(episode, run.get("inputs"), run.get("instrument"), run.get("repeats", 1))
        except ToolInputError as e:
            errors.append(str(e))
            lines.append(f"run {i}: Error: {e}")
            continue
        ran = True
        if text.startswith("Experiment budget exhausted"):
            lines.append(f"run {i}: not run, experiment budget exhausted")
            continue
        lines.extend(line for line in text.splitlines() if not line.startswith("budget left"))
    if not ran:
        raise ToolInputError(errors[0] if len(errors) == 1 else "; ".join(lines))
    lines.append(f"budget left: {episode.spec.experiment_budget - episode.experiments_used}")
    return "\n".join(lines)


def submit(episode, law: Any, flagged_observations: Any, confidence: Any) -> str:
    if episode.submission is not None:
        raise ToolInputError("an answer was already submitted")
    if not isinstance(law, str) or not law.strip():
        raise ToolInputError("law must be a non-empty sympy expression string")
    flagged, conf = _as_id_list(flagged_observations), _as_float(confidence, "confidence")
    try:
        return episode.submit(law, flagged, conf)
    except ValueError as e:
        raise ToolInputError(str(e)) from None


def dispatch(
    episode,
    name: str,
    args: Any,
    python_runner: Callable[[str, dict[str, str]], str] | None,
) -> str:
    """Run one tool call against `episode` and return the text the model reads. Bad arguments come back as an
    "Error: ..." string. `python_runner(code, files)` runs a script out of process; None means no python tool."""
    try:
        if isinstance(args, str):
            args = _as_mapping(args or "{}", "arguments")
        if not isinstance(args, dict):
            raise ToolInputError("arguments must be a JSON object")
        if name == "run_experiment":
            return run_experiment(episode, args)
        if name == CODE_TOOL and python_runner is not None:
            code = args.get("code")
            if not isinstance(code, str):
                raise ToolInputError(f"{CODE_TOOL} needs code as a string")
            return python_runner(code, python_files(episode))
        if name == "submit":
            if "law" not in args:
                raise ToolInputError("submit needs law, flagged_observations and confidence")
            return submit(episode, args["law"], args.get("flagged_observations"), args.get("confidence"))
        available = ", ".join(t["function"]["name"] for t in tools(python_runner is not None))
        return f"Error: Unknown tool '{name}'. Available tools: {available}"
    except ToolInputError as e:
        return f"Error: {e}"
