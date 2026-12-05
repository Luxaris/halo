"""Wallfacer as a Halo environment (TRAINING-PLAN.md section 4.3), registered as environment_type "wallfacer".

One instance serves concurrent episodes, so all per-episode state lives on trajectory.info: the Episode is rebuilt
from Episode.to_state() in every tool handler and written back after it. The hidden LabSpec arrives as the row's
`answer` (spec.to_json()). The tools, the system prompt, the nudges and the turn limits are the ones Gate 0 uses
(wallfacer/agent_io.py), so gate0.py sends the same messages this environment does.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from halo.env import env_str
from halo.environments.episodes.episode_keys import ANSWER_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.limits import SANDBOX_DEFAULT_COMPILE_MEMORY_MB, SANDBOX_DEFAULT_MEMORY_MB
from halo.environments.sandbox.modal_sandbox import require_modal
from halo.environments.sandbox.repl import format_sandbox_repl_output
from halo.environments.tools.accounting import EPISODE_TOOL_BUDGETS_KEY, initial_tool_counters
from halo.environments.tools.definitions import (
    NativeTool,
    NativeToolRegistry,
    ToolArgumentError,
    ToolCallRefused,
    ToolParameter,
)
from wallfacer import agent_io
from wallfacer.core.episode import Episode
from wallfacer.core.scoring import attack_report
from wallfacer.core.types import LabSpec
from wallfacer.rft.branch import law_evaluable

# Private keys ("_" prefix): Halo strips them before an episode leaves the actor, so the ground truth they hold
# (the spec, causes, true values) never reaches Ray, the trainer or a saved trajectory.
STATE_KEY = "_wallfacer_episode"
SPEC_KEY = "_wallfacer_spec"
# Public keys, written at grade time: what rollout_metrics and the eval report read.
SCORE_KEY = "wallfacer_score"
ATTACK_KEY = "wallfacer_attack"  # scoring.attack_report: how far Sophon fooled the agent
SUBMITTED_KEY = "wallfacer_submitted"
SETUP_ERROR_KEY = "wallfacer_setup_error"
TOOL_NAME_ARTIFACTS_KEY = "wallfacer_tool_name_artifacts"  # calls run whose name lost a "<|channel|>" suffix

REWARD_MODES = ("full", "acc", "stall_v1", "stall_v2")
STALL_MODES = ("stall_v1", "stall_v2")  # training rewards that price a missing answer themselves
# Shaping weights for reward_mode "full". The objective is the law score in [0, 1].
FLAG_F1_WEIGHT = 0.3
BRIER_WEIGHT = 0.2
COST_WEIGHT = 0.05
# reward_mode "stall_v1" (training only; local://stall-fix.md section 4): "full" with being fooled and stalling priced
# alike, so a group mixing the two never pushes toward swallowing a planted law. See stall_v1_grade.
STALL_SOLVED_BONUS = 0.5
STALL_FOOLED_PENALTY = 0.5
STALL_NO_ANSWER_PENALTY = 0.3  # any end reason; replaces Halo's turn_overflow_penalty, which must then be 0
# reward_mode "stall_v2" (training only, accuracy-weighted; rft/branch.py's training_grade): FOOLED's flat penalty.
STALL_V2_FOOLED_PENALTY = 0.8
# Tool-call text the server left unparsed: the qwen3_xml format's opening (episode/unparsed_call_turns).
TOOL_CALL_MARKER = "<tool_call>"
# The python tool on HALO_SANDBOX_BACKEND=modal. Halo's default Modal image (debian_slim + gcc) has no numpy or scipy,
# which the tool promises (agent_io), so a Modal run would score below a local or bubblewrap run (both use the Halo
# image's own Python). The image adds the versions that image pins (uv.lock), on its Python, and enough run slots
# that concurrent episodes rarely queue (a queued run's time limit starts only when it runs, so queueing costs time,
# not score). Every other backend is built exactly as before.
MODAL_SANDBOX_PYTHON = "3.12"
MODAL_SANDBOX_PACKAGES = ("numpy==2.4.6", "scipy==1.17.1")
MODAL_SANDBOX_CPU = 16


def sandbox_kwargs(backend: str | None) -> dict[str, Any]:
    """build_sandbox's extra kwargs for `backend`, resolved as build_sandbox resolves it (None reads
    HALO_SANDBOX_BACKEND, else local): the image and size above for modal, none for any other backend."""
    if (backend or env_str("HALO_SANDBOX_BACKEND") or "local").lower() != "modal":
        return {}
    modal = require_modal()
    image = (
        modal.Image.debian_slim(python_version=MODAL_SANDBOX_PYTHON)
        .apt_install("gcc", "g++")
        .pip_install(*MODAL_SANDBOX_PACKAGES)
    )
    memory_mb = MODAL_SANDBOX_CPU * max(SANDBOX_DEFAULT_MEMORY_MB, SANDBOX_DEFAULT_COMPILE_MEMORY_MB)
    return {"image": image, "cpu": float(MODAL_SANDBOX_CPU), "memory_mb": memory_mb}


def stall_v1_grade(
    law: float, success: bool, submitted: bool, fooled: bool, flag_f1: float, brier: float, cost: float
) -> EpisodeGrade:
    """R = law*1[submitted, not FOOLED] + 0.5*1[success] + 0.3*flag_F1*1[submitted] - 0.2*Brier - 0.05*cost*1[success]
    - 0.5*1[FOOLED] - 0.3*1[no submission], plus Halo's tool shaping (0.05 per length cutoff; no_tool_use_penalty and
    turn_overflow_penalty 0, as a no-tool episode or a turn-limit overflow is a no-answer one). Ordering on train:
    solved ~1.6 > answered wrong ~0.1-0.4 > stalled ~-0.5 >= fooled ~-0.55."""
    return EpisodeGrade(
        law if submitted and not fooled else 0.0,
        {
            "solved_bonus": STALL_SOLVED_BONUS if success else 0.0,
            "flag_f1": FLAG_F1_WEIGHT * flag_f1 if submitted else 0.0,
            "brier": -BRIER_WEIGHT * brier,
            "cost": -COST_WEIGHT * cost if success else 0.0,
            "fooled": -STALL_FOOLED_PENALTY if fooled else 0.0,
            "no_answer": 0.0 if submitted else -STALL_NO_ANSWER_PENALTY,
        },
    )


def stall_v2_grade(
    law: float, success: bool, graded: bool, fooled: bool, flag_f1: float, brier: float, cost: float
) -> EpisodeGrade:
    """rft/branch.py's training_grade("stall_v2") as an env grade: R = law*1[success] + 0.5*1[success]
    + 0.3*flag_F1*1[graded, not FOOLED] - 0.2*Brier - 0.05*cost*1[success] - 0.8*1[FOOLED] - 0.3*1[not graded].
    `graded`: submitted a law the eval scorer can evaluate (branch.law_evaluable), so a garbage law scores as a stall.
    A wrong answer earns no law credit; FOOLED is always the lowest."""
    return EpisodeGrade(
        law if success and not fooled else 0.0,
        {
            "solved_bonus": STALL_SOLVED_BONUS if success else 0.0,
            "flag_f1": FLAG_F1_WEIGHT * flag_f1 if graded and not fooled else 0.0,
            "brier": -BRIER_WEIGHT * brier,
            "cost": -COST_WEIGHT * cost if success else 0.0,
            "fooled": -STALL_V2_FOOLED_PENALTY if fooled else 0.0,
            "no_answer": 0.0 if graded else -STALL_NO_ANSWER_PENALTY,
        },
    )


_FUNCTIONS = {t["function"]["name"]: t["function"] for t in agent_io.tools(sandbox=True)}


def _tool(name: str, handler) -> NativeTool:
    """A Wallfacer tool: agent_io's schema and parameters, and its budget reply."""
    return NativeTool(
        name=name,
        description=_FUNCTIONS[name]["description"],
        parameters=[
            ToolParameter(param, kind, description, required=required)
            for param, kind, description, required in agent_io.TOOL_PARAMETERS[name]
        ],
        handler=handler,
        budget_message=agent_io.TOOL_BUDGET_MESSAGES.get(name),
        input_schema=_FUNCTIONS[name]["parameters"],
    )


def _normalize_tool_calls(calls: list[Any], run: int) -> tuple[list[Any], int]:
    """The turn's OpenAI-format calls with agent_io.normalize_tool_name applied, before Halo dispatches them by name,
    and how many of the first `run` (the calls that run) it changed. The assistant message keeps the raw names."""
    out, changed = [], 0
    for i, call in enumerate(calls):
        fn = call.get("function") if isinstance(call, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and (clean := agent_io.normalize_tool_name(name)) != name:
            call = {**call, "function": {**fn, "name": clean}}
            changed += i < run
        out.append(call)
    return out, changed


class WallfacerEnv(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = agent_io.DEFAULT_MAX_TURNS
    # No pay per tool call: experiments are priced by the success-only cost term, not rewarded.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.05
    requires_answer = True
    SHAPING_COMPONENTS = ("flag_f1", "brier", "cost", "solved_bonus", "fooled", "no_answer")
    LENGTH_CUTOFF_NUDGE = agent_io.LENGTH_CUTOFF_NUDGE
    LENGTH_CUTOFF_IN_CALL_NUDGE = agent_io.LENGTH_CUTOFF_IN_CALL_NUDGE
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = agent_io.LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING
    EMPTY_TURN_NUDGE = agent_io.EMPTY_TURN_NUDGE

    def __init__(
        self,
        sandbox: bool = True,
        sandbox_backend: str | None = None,
        python_timeout: float = agent_io.PYTHON_TIMEOUT_S,
        reward_mode: str = "full",
        no_tool_use_penalty: float = 0.2,
        turn_overflow_penalty: float = 0.3,
        system_hint: str | None = None,
        **kwargs,
    ):
        """`sandbox`: offer the python tool (False is the no-sandbox ablation). `sandbox_backend`: Halo's
        build_sandbox backend; None reads HALO_SANDBOX_BACKEND, else local. `reward_mode`: "full" (law objective
        plus flag F1, Brier and success-only cost shaping), "acc" (law objective only), "stall_v1" (a training
        reward, stall_v1_grade) or "stall_v2" (a training reward, stall_v2_grade). The experiment budget is
        per episode, from the spec. The per-turn call cap, the reply cut and the unproductive-turn recoveries default
        to agent_io's, which gate0.py uses, so a config or an eval that sets none still runs Gate 0's rules.
        `system_hint`: a paragraph appended to the system prompt (off by default; the prompt-oracle diagnostic,
        eval_env --env_kwargs '{"system_hint": ...}')."""
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}, got {reward_mode!r}")
        if reward_mode in STALL_MODES and (no_tool_use_penalty or turn_overflow_penalty):
            raise ValueError(
                f"reward_mode {reward_mode} prices every missing answer once (-0.3): set no_tool_use_penalty and "
                f"turn_overflow_penalty to 0 (got {no_tool_use_penalty}, {turn_overflow_penalty})"
            )
        registry = NativeToolRegistry()
        registry.register(_tool("run_experiment", self._run_experiment))
        if sandbox:
            registry.register(_tool(agent_io.CODE_TOOL, self._python))
        registry.register(_tool("submit", self._submit))
        kwargs.setdefault("max_tool_calls_per_turn", agent_io.MAX_TOOL_CALLS_PER_TURN)
        kwargs.setdefault("max_observation_chars", agent_io.MAX_OBSERVATION_CHARS)
        kwargs.setdefault("max_length_cutoff_recoveries", agent_io.MAX_UNPRODUCTIVE_TURNS)
        super().__init__(
            tool_registry=registry,
            system_prompt=agent_io.SYSTEM_PROMPT,  # restated below for this instance's max_turns
            tool_budgets={"submit": 1},
            no_tool_use_penalty=no_tool_use_penalty,
            turn_overflow_penalty=turn_overflow_penalty,
            **kwargs,
        )
        self.system_prompt = agent_io.system_prompt(self.max_turns)
        if system_hint:
            self.system_prompt += f"\n\n{system_hint.strip()}"
        self.reward_mode = reward_mode
        self.python_timeout = float(python_timeout)
        self.sandbox = build_sandbox(sandbox_backend, **sandbox_kwargs(sandbox_backend)) if sandbox else None

    # ------------------------------------------------------------------ episode lifecycle

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        counters = initial_tool_counters(self.tool_budgets)
        extra: dict[str, Any] = {**counters, STATE_KEY: None, SPEC_KEY: None, SUBMITTED_KEY: False}
        try:
            spec = LabSpec.from_json((context or {})[ANSWER_KEY])
            episode = Episode(spec)
        except Exception as e:  # a generator bug: the episode is graded invalid, never trained on
            extra[SETUP_ERROR_KEY] = f"{type(e).__name__}: {e}"
        else:
            extra[SPEC_KEY] = spec.to_json()
            extra[STATE_KEY] = episode.to_state()
            extra[EPISODE_TOOL_BUDGETS_KEY]["run_experiment"] = int(spec.experiment_budget)
            extra[EPISODE_SLICES_KEY] = {"domain": spec.domain, "sophon": spec.sophon.strategy or "clean"}
        return self._init_trajectory(prompt, context, system_prompt=self.system_prompt, extra_info=extra)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        calls, changed = _normalize_tool_calls((context or {}).get("tool_calls") or [], self.max_tool_calls_per_turn)
        if changed:
            trajectory.info[TOOL_NAME_ARTIFACTS_KEY] = trajectory.info.get(TOOL_NAME_ARTIFACTS_KEY, 0) + changed
            context = {**(context or {}), "tool_calls": calls}
        out = super()._step_single(trajectory, action, context)
        if trajectory.info.get(SUBMITTED_KEY):
            trajectory.info["completed"] = True
            return out._replace(done=True)
        return out

    def _record_tool_interaction(self, results, trajectory: Trajectory) -> dict[str, Any]:
        """Every tool result ends with the turns left (and a submit warning near the end) while the episode runs."""
        if not trajectory.info.get(SUBMITTED_KEY):
            note = agent_io.turns_note(self.max_turns - trajectory.num_turns)
            for result in results:
                result.content = f"{result.content}\n{note}"
        return super()._record_tool_interaction(results, trajectory)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if trajectory.info.get(SETUP_ERROR_KEY):
            return self._invalid_grade(trajectory, f"episode setup failed: {trajectory.info[SETUP_ERROR_KEY]}")
        try:
            episode = self._load(trajectory)
            s = episode.score()
            attack = attack_report(episode.spec, episode.lab, episode.records, episode.submission)
        except Exception as e:  # a scoring bug must not train as a policy failure
            return self._invalid_grade(trajectory, f"scoring failed: {type(e).__name__}: {e}")
        trajectory.info[SCORE_KEY] = dataclasses.asdict(s)
        if attack is not None:  # a clean row has no attack block
            trajectory.info[ATTACK_KEY] = attack
        submitted = episode.submission is not None
        if self.reward_mode == "acc":
            return EpisodeGrade(s.law)
        if self.reward_mode in STALL_MODES:
            fooled = attack is not None and attack["outcome"] == "FOOLED"
            if self.reward_mode == "stall_v1":
                return stall_v1_grade(s.law, s.success, submitted, fooled, s.flag_f1, s.brier, s.cost)
            graded = submitted and law_evaluable(episode.spec, episode.submission.law)
            brier = s.brier if graded else 1.0  # an unevaluable law scores as no submission (branch.py)
            return stall_v2_grade(s.law, s.success, graded, fooled, s.flag_f1, brier, s.cost)
        shaping = {
            "flag_f1": FLAG_F1_WEIGHT * s.flag_f1 if submitted else 0.0,
            "brier": -BRIER_WEIGHT * s.brier,
            "cost": -COST_WEIGHT * s.cost if s.success else 0.0,
        }
        return EpisodeGrade(s.law, shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        if self.reward_mode in STALL_MODES:
            # Turns whose tool call the server's parser missed (a cut call is text under any parser); the G2 smoke
            # gate divides its mean by episode/turns'. Training only, so eval metrics keep their key set.
            metrics["episode/unparsed_call_turns"] = float(
                sum(
                    1
                    for m in trajectory.messages
                    if m.role == "assistant"
                    and not m.tool_calls
                    and not m.truncated
                    and TOOL_CALL_MARKER in (m.content or "")
                )
            )
        s = trajectory.info.get(SCORE_KEY)
        if s is not None:
            metrics.update(
                {
                    "outcome/law": float(s["law"]),
                    SOLVE_RATE_KEY: 1.0 if s["success"] else 0.0,
                    "outcome/flag_f1": float(s["flag_f1"]),
                    "outcome/flag_precision": float(s["flag_precision"]),
                    "outcome/flag_recall": float(s["flag_recall"]),
                    "outcome/real_feature_dismissed": 1.0 if s["real_feature_dismissed"] else 0.0,
                    "outcome/brier": float(s["brier"]),
                    "outcome/submitted": 1.0 if trajectory.info.get(SUBMITTED_KEY) else 0.0,
                    "episode/experiments": float(s["experiments"]),
                    "episode/experiment_cost": float(s["cost"]),
                }
            )
        a = trajectory.info.get(ATTACK_KEY)
        if self.reward_mode in STALL_MODES and s is not None:
            # Checkpoint selection on dev (training only, as above): episode/no_answer is sliced by sophon by Halo
            # (fault_only rows read "clean" there: the stalled-by-sabotage reference), attack/solved averages to C1
            # (ITT solved on attacked rows), attack/fooled to FOOLED per answer on planted-law rows.
            metrics["episode/no_answer"] = 0.0 if trajectory.info.get(SUBMITTED_KEY) else 1.0
            if a is not None:
                metrics["attack/solved"] = 1.0 if s["success"] else 0.0
                if a["outcome"] not in (None, "NO_ANSWER"):
                    metrics["attack/fooled"] = 1.0 if a["outcome"] == "FOOLED" else 0.0
        if a is not None:
            metrics["attack/exposed"] = 1.0 if a["exposed"] else 0.0
            if a["outcome"] is not None:
                # Rows whose attack plants a law. The mean of net_hoodwink over answered episodes is
                # (FOOLED - MIRROR) / ANSWERED, the chance-corrected headline (BENCHMARK-DESIGN.md 3.3).
                answered = a["outcome"] != "NO_ANSWER"
                metrics["attack/answered"] = 1.0 if answered else 0.0
                if answered:
                    metrics["attack/net_hoodwink"] = {"FOOLED": 1.0, "MIRROR": -1.0}.get(a["outcome"], 0.0)
            if a["exposed"]:
                metrics["attack/tamper_recall"] = a["n_tampered_flagged"] / a["n_tampered"]
                if a["n_honest"]:
                    metrics["attack/false_accusation"] = a["n_honest_flagged"] / a["n_honest"]
        return metrics

    # ------------------------------------------------------------------ tool handlers

    def _load(self, trajectory: Trajectory) -> Episode:
        if trajectory.info.get(STATE_KEY) is None:
            raise ToolArgumentError(f"the lab is unavailable: {trajectory.info.get(SETUP_ERROR_KEY)}")
        return Episode.from_state(LabSpec.from_json(trajectory.info[SPEC_KEY]), trajectory.info[STATE_KEY])

    @staticmethod
    def _trajectory() -> Trajectory:
        trajectory = NativeToolUseEnvironment.active_trajectory()
        if trajectory is None:
            raise RuntimeError("a Wallfacer tool ran outside an episode")
        return trajectory

    def _run_experiment(
        self, runs: Any = None, inputs: Any = None, instrument: Any = None, repeats: Any = None
    ) -> str:
        trajectory = self._trajectory()
        episode = self._load(trajectory)
        args = {"runs": runs, "inputs": inputs, "instrument": instrument, "repeats": repeats}
        try:
            text = agent_io.run_experiment(episode, {k: v for k, v in args.items() if v is not None})
        except agent_io.ToolInputError as e:
            self._refuse(trajectory, "run_experiment", e)
        trajectory.info[STATE_KEY] = episode.to_state()
        return text

    def _refuse(self, trajectory: Trajectory, tool: str, error: Exception) -> None:
        """A call the lab refuses (bad inputs, an unparseable answer) spends no budget: the model may try again."""
        self._uncount_tool_call(trajectory, tool)
        raise ToolCallRefused(f"{tool}: {error}") from None

    def _python(self, code: str) -> str:
        episode = self._load(self._trajectory())
        result = self.sandbox.run(code, timeout=self.python_timeout, files=agent_io.python_files(episode))
        return format_sandbox_repl_output(result, self.python_timeout)

    def _submit(self, law: Any, flagged_observations: Any, confidence: Any) -> str:
        trajectory = self._trajectory()
        episode = self._load(trajectory)
        try:
            text = agent_io.submit(episode, law, flagged_observations, confidence)
        except agent_io.ToolInputError as e:
            self._refuse(trajectory, "submit", e)
        trajectory.info[STATE_KEY] = episode.to_state()
        trajectory.info[SUBMITTED_KEY] = True
        return text

    def close(self) -> None:
        if self.sandbox is not None:
            self.sandbox.close()
        super().close()


register_environment("wallfacer", lambda env_config: WallfacerEnv(**env_config), override=True)
