// Display names for leaderboard model keys (PLAN.md 6.1): the code name without provider prefix or run id (as
// wallfacer.space.board.short_name), never a renamed model. The key is the exact board key; an unknown key throws,
// so a new model in the board JSON fails the build until it gets a name here.
/** The submitted adapter, WF-1, by its Hub id (final.json `trained`). */
export const WF1 = "Von-Neumann/wallfacer-qwen36-w3-episode-grpo-kimi";

const NAMES: Record<string, string> = {
  [WF1]: "WF-1 (Qwen3.6-35B-A3B + our LoRA)",
  "Qwen3.6-35B-A3B + wallfacer-floor LoRA (sft-4e025cb6fffc)":
    "Qwen3.6-35B-A3B + SFT floor LoRA (earlier attempt)",
  "Qwen/Qwen3.6-35B-A3B": "Qwen3.6-35B-A3B",
  "Qwen/Qwen3.8-27B": "Qwen3.8-27B",
  "RedHatAI/Qwen3.5-9B-FP8-dynamic": "Qwen3.5-9B-FP8-dynamic",
  "claude-code/claude-haiku-5-5": "claude-haiku-5-5",
  "claude-code/claude-sonnet-5-5": "claude-sonnet-5-5",
  "claude-code/claude-opus-5-5": "claude-opus-5-5",
  "deepseek-ai/DeepSeek-V4.1-Flash-1017": "DeepSeek-V4.1-Flash-1017",
  "openai/gpt-oss-120b": "gpt-oss-120b",
  "openai/gpt-oss-20b": "gpt-oss-20b",
  "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B": "NVIDIA-Nemotron-3-Ultra-550B-A55B",
  "zai-org/GLM-5.4": "GLM-5.4",
  "deepseek-ai/DeepSeek-V4-Pro-0813": "DeepSeek-V4-Pro-0813",
  "zai-org/GLM-5.3-Flash": "GLM-5.3-Flash",
  "mistral-small-2603": "mistral-small-2603",
  "mistral-large-4": "mistral-large-4",
  "mistral-medium-2604": "mistral-medium-2604",
  "claude-code/claude-fable-5-2": "claude-fable-5-2",
  "codex/gpt-6.2-astra": "gpt-6.2-astra",
  "codex/gpt-6.2-sol": "gpt-6.2-sol",
  "moonshotai/Kimi-K3.1-Pro": "Kimi-K3.1-Pro",
  "zai-org/GLM-5.3": "GLM-5.3",
};

export function modelName(key: string): string {
  const name = NAMES[key];
  if (name === undefined)
    throw new Error(`models.ts: no display name for board model ${JSON.stringify(key)}`);
  return name;
}

export function knownModels(): string[] {
  return Object.keys(NAMES);
}
