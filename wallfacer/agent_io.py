"""What the agent sees and how its tool calls reach an Episode: the system prompt, the tool schemas, the tool
replies and the turn rules.

Shared by the Gate 0 runner (wallfacer/gate0.py, no Halo) and the Halo environment (wallfacer/env.py), so both
show the model the same prompt, the same tools and the same words. WallfacerEnv runs under Halo's
NativeToolUseEnvironment; the pieces below that copy Halo's own behaviour (EpisodeTools, the nudges, the
truncation, format_python_result) let gate0.py send the same messages without importing Halo, and
tests/test_agent_io.py checks them against Halo wherever Halo imports. No Halo import here.
"""

from __future__ import annotations

import ast
import contextlib
import json
import math
import signal
import warnings
from collections.abc import Callable
from typing import Any

# Name of the code tool. Not "python": gpt-oss was trained with a built-in `python` tool that takes raw code, so a
# function of that name gets raw code instead of JSON arguments and the server's tool-call parser fails.
CODE_TOOL = "compute"
# Wall-clock seconds one python tool call may run. Halo's own sandbox default is 15 s.
PYTHON_TIMEOUT_S = 15.0
# Name of the file every python call finds in its working directory, holding every reading so far.
OBSERVATIONS_FILE = "observations.json"
# Halo's turn rules, which WallfacerEnv keeps and gate0.py follows. Calls past this many in one turn are dropped from
# the turn: not run and not answered.
MAX_TOOL_CALLS_PER_TURN = 5
# A tool reply is cut to this many characters, before the turns note, with Halo's marker.
MAX_OBSERVATION_CHARS = 16384
TRUNCATION_MARKER = "\n…[truncated {dropped} chars]"
# Unproductive turns (an empty reply, or one cut at the length limit) an episode recovers from with a nudge; the next
# one ends it. Halo's max_length_cutoff_recoveries, as every training config sets it.
MAX_UNPRODUCTIVE_TURNS = 2
# The nudges after an unproductive turn. A reply with text but no tool call is no unproductive turn: it is the
# episode's final answer and ends it, with no submission. The two in-call wordings are Halo's own.
EMPTY_TURN_NUDGE = (
    "Your previous turn ended without a tool call, so nothing was recorded. "
    f"Call run_experiment, {CODE_TOOL} or submit."
)
LENGTH_CUTOFF_NUDGE = (
    "Your previous turn was cut off before you made a tool call, so nothing was recorded. Call a tool or submit now."
)
LENGTH_CUTOFF_IN_CALL_NUDGE = (
    "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
    "nothing was recorded. Make the call again, keeping your reasoning out of its arguments."
)
LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
    "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
    "nothing was recorded. Make the call again, keeping your working out of its arguments."
)
# The arguments each tool takes, as Halo binds them before the handler: (name, JSON type, description, required).
# run_experiment also takes the single-run form at the top level, which its schema does not show.
TOOL_PARAMETERS: dict[str, tuple[tuple[str, str, str, bool], ...]] = {
    "run_experiment": (
        ("runs", "array", "List of {inputs, instrument, repeats}", False),
        ("inputs", "object", "Input settings by name", False),
        ("instrument", "string", "Instrument name", False),
        ("repeats", "integer", "Readings to take, 1 to 5", False),
    ),
    CODE_TOOL: (("code", "string", "The script to run", True),),
    "submit": (
        ("law", "string", "sympy expression in the input names", True),
        ("flagged_observations", "array", "Ids of corrupted readings", True),
        ("confidence", "number", "Probability 0 to 1 that the law is right", True),
    ),
}
# The reply to a call past its tool's episode budget (submit: 1 call; run_experiment: the spec's experiment budget).
TOOL_BUDGET_MESSAGES = {
    "run_experiment": "Experiment budget exhausted.",
    "submit": "Not executed: this task's budget for submit is spent.",
}
PYTHON_NO_OUTPUT_MESSAGE = "Code executed successfully (no output)"
# Most characters of a failed script's stderr in its reply (the tail, where a traceback names the error).
PYTHON_STDERR_CHARS = 2000
_SIGNAL_CAUSES: dict[int, str] = {
    signal.SIGSEGV: "invalid memory access or stack overflow",
    signal.SIGABRT: "aborted: a failed assert, an uncaught exception, or an allocation past the memory limit",
    signal.SIGFPE: "arithmetic error, e.g. integer division by zero",
    signal.SIGBUS: "misaligned or out-of-range memory access",
    signal.SIGKILL: "killed from outside, e.g. by the out-of-memory killer",
}
# Most runs one run_experiment call may carry; each run costs one unit of the experiment budget.
MAX_RUNS_PER_CALL = 8
# Turns (model replies) per episode, shared by the Halo env and Gate 0.
DEFAULT_MAX_TURNS = 12
# With this many turns left or fewer, every tool result also tells the model to submit.
SUBMIT_WARNING_TURNS = 2
# The turn rule the prompt states in the Turns paragraph (Amendment 1, A: BENCHMARK-DESIGN.md section 8.1).
ONLY_TOOL_CALLS_ACT = (
    "Only tool calls act: a reply without a tool call ends the episode, and only submit records an answer."
)
# A provider serialization artifact (Amendment 1, A1): a gpt-oss harmony channel header leaking into a tool call's
# name, as in "compute<|channel|>commentary". It is cut from the name before dispatch, for every model.
CHANNEL_MARKER = "<|channel|>"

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
result shows the turns left. {only_tool_calls_act} An episode that ends without a submission scores 0, so leave \
yourself a turn to submit.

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
    return _SYSTEM_PROMPT_TEMPLATE.format(
        max_turns=max_turns, max_runs=MAX_RUNS_PER_CALL, only_tool_calls_act=ONLY_TOOL_CALLS_ACT
    )


SYSTEM_PROMPT = system_prompt()


def turns_note(turns_left: int) -> str:
    """The line appended to every tool result, with the submit warning near the end."""
    note = f"turns left: {max(0, turns_left)}"
    if turns_left <= SUBMIT_WARNING_TURNS:
        note += "\nSubmit now: an episode without a submission scores 0."
    return note


def normalize_tool_name(name: str) -> str:
    """A tool call's name with a trailing "<|channel|>..." transport suffix cut off; any other name as is."""
    return name.partition(CHANNEL_MARKER)[0] if name else name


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


def signal_description(returncode: int | None) -> str | None:
    """The cause of death for a negative return code (the signal that ended the script), as Halo words it:
    "killed by SIGSEGV (cause)". None for any other code."""
    if returncode is None or returncode >= 0:
        return None
    try:
        name = signal.Signals(-returncode).name
    except ValueError:
        name = f"signal {-returncode}"
    cause = _SIGNAL_CAUSES.get(-returncode)
    return f"killed by {name} ({cause})" if cause else f"killed by {name}"


def format_python_result(
    stdout: str, stderr: str, returncode: int | None, timed_out: bool, timeout: float = PYTHON_TIMEOUT_S
) -> str:
    """The reply for one script run, worded as Halo's format_sandbox_repl_output (WallfacerEnv's python tool): the
    error first, then stdout. Not cut here: the reply is cut like any tool reply (truncate_observation)."""
    if timed_out:
        return f"Error: execution exceeded {timeout:g}s timeout"
    out = stdout.rstrip("\n")
    if returncode not in (0, None):
        err = stderr.strip()
        if len(err) > PYTHON_STDERR_CHARS:
            err = "…" + err[-PYTHON_STDERR_CHARS:]
        killed = signal_description(returncode)
        error = err or f"process exited with code {returncode}"
        if killed:
            error = f"{killed}\n{err}" if err else killed
        return f"Error: {error}\nOutput:\n{out}" if out else f"Error: {error}"
    return out or PYTHON_NO_OUTPUT_MESSAGE


def truncate_observation(text: str, limit: int = MAX_OBSERVATION_CHARS) -> str:
    """A tool reply cut as Halo cuts it (EnvironmentBase.max_observation_chars); 0 cuts nothing."""
    if not limit or len(text) <= limit:
        return text
    return text[:limit] + TRUNCATION_MARKER.format(dropped=len(text) - limit)


def unproductive_turn_nudge(cut: bool, cut_in_call: bool, reasoned: bool) -> str:
    """The nudge after a turn with no tool call run: `cut` at the length limit (`cut_in_call` while writing a call),
    else empty. `reasoned`: the turn carried reasoning, which only the in-call wording depends on."""
    if cut and cut_in_call:
        return LENGTH_CUTOFF_IN_CALL_NUDGE if reasoned else LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING
    return LENGTH_CUTOFF_NUDGE if cut else EMPTY_TURN_NUDGE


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


def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    """A call's arguments as Halo reads them (NativeToolCall.from_openai_format): an object as is, a string as JSON or
    else a Python literal (single quotes, True, None), and {} for anything unreadable or not an object."""
    args = raw or "{}"
    if isinstance(args, str):
        text, args = args, {}
        with contextlib.suppress(SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
            try:
                args = json.loads(text)
            except json.JSONDecodeError:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    args = ast.literal_eval(ast.parse(text.lstrip(" \t"), mode="eval").body)
    return args if isinstance(args, dict) else {}


def bind_arguments(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments `name`'s handler gets, checked as Halo's NativeTool.bind checks them against TOOL_PARAMETERS:
    no unknown names, a string parameter as str (a null one omitted), every required one present. Raises
    ToolInputError with Halo's words, the tool's name first."""
    params = TOOL_PARAMETERS[name]
    declared = [p[0] for p in params]
    unknown = [key for key in args if key not in declared]
    if unknown:
        raise ToolInputError(
            f"{name}: unknown argument {', '.join(map(repr, unknown))}; its arguments are {', '.join(declared)}"
        )
    bound = dict(args)
    for param, kind, _, required in params:
        value = bound.get(param)
        if kind == "string" and param in bound:
            if value is None:
                del bound[param]
            elif not isinstance(value, str | int | float):
                raise ToolInputError(f"{name}: {param} must be a string, got {type(value).__name__}")
            else:
                bound[param] = str(value)
        if required and param not in bound:
            raise ToolInputError(f"{name}: missing a required argument: {param!r}")
    return bound


class EpisodeTools:
    """One episode's tools, answering every call with the text WallfacerEnv answers it with under Halo
    (NativeToolUseEnvironment): the unknown-tool listing, Halo's argument binding, the per-episode call budgets, a
    refusal as "Error: <tool>: <reason>" that spends nothing, and the reply cut to MAX_OBSERVATION_CHARS. A name
    goes through normalize_tool_name first; `name_artifacts` counts the calls whose name it changed. The turns note
    and the per-turn call cap are the caller's. `python_runner(code, files)` runs a script out of process and returns
    format_python_result's text; None means no python tool."""

    def __init__(self, episode, python_runner: Callable[[str, dict[str, str]], str] | None):
        self.episode, self.python_runner = episode, python_runner
        self.names = sorted(t["function"]["name"] for t in tools(python_runner is not None))
        self.budgets = {"submit": 1, "run_experiment": int(episode.spec.experiment_budget)}
        self.calls: dict[str, int] = {}
        self.name_artifacts = 0

    def call(self, name: str, arguments: Any) -> str:
        clean = normalize_tool_name(name)
        self.name_artifacts += clean != name
        name = clean
        if name not in self.names:
            return f"Error: Unknown tool '{name}'. Available tools: {', '.join(self.names)}"
        try:
            bound = bind_arguments(name, parse_tool_arguments(arguments))
            made = self.calls.get(name, 0)
            if made >= self.budgets.get(name, math.inf):
                return truncate_observation(f"Error: {TOOL_BUDGET_MESSAGES[name]}")
            self.calls[name] = made + 1
            try:
                text = self._run(name, bound)
            except ToolInputError as e:
                self.calls[name] = made  # a refused call spends nothing
                raise ToolInputError(f"{name}: {e}") from None
        except ToolInputError as e:
            text = f"Error: {e}"
        return truncate_observation(text)

    def _run(self, name: str, bound: dict[str, Any]) -> str:
        if name == "run_experiment":
            return run_experiment(self.episode, {k: v for k, v in bound.items() if v is not None})
        if name == CODE_TOOL:
            return self.python_runner(bound["code"], python_files(self.episode))
        return submit(self.episode, bound["law"], bound["flagged_observations"], bound["confidence"])
