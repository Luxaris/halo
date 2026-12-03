"""wallfacer/train.py's opt-in hooks on a tiny CPU PEFT model: the warm start copies a saved adapter into a fresh
LoRA (keys spelled as the SFT adapter spells them), refuses a mismatched one, keeps a resumed one; the metrics sink
writes one JSON line per log."""

import json
from pathlib import Path

import pytest

pytest.importorskip("halo")
torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
from safetensors.torch import save_file  # noqa: E402

from wallfacer import train  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def _model(r: int = 4, alpha: int = 8):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2,
    )  # fmt: skip
    base = transformers.LlamaForCausalLM(config)
    return peft.get_peft_model(base, peft.LoraConfig(r=r, lora_alpha=alpha, target_modules=TARGETS))


def _save_sft_style(model, out: Path, drop: str | None = None, extra: str | None = None) -> dict:
    """An adapter dir as the SFT floor's: keys base_model.model.model.language_model.layers..., no adapter name."""
    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, param in model.named_parameters():
        if ".lora_" in name:
            key = name.replace(".default.", ".").replace(
                "base_model.model.model.", "base_model.model.model.language_model."
            )
            tensors[key] = torch.randn_like(param)
    if drop:
        tensors = {k: v for k, v in tensors.items() if drop not in k}
    if extra:
        tensors[extra] = torch.zeros(4, 16)
    save_file(tensors, str(out / "adapter_model.safetensors"))
    config = {"r": 4, "lora_alpha": 8, "target_modules": TARGETS, "peft_type": "LORA"}
    (out / "adapter_config.json").write_text(json.dumps(config))
    return tensors


def test_lora_key_meets_both_spellings() -> None:
    saved = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"
    live = "_fsdp_wrapped_module.base_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight"
    assert train.lora_key(saved) == train.lora_key(live) == "model.layers.3.self_attn.q_proj.lora_A.weight"
    assert train.lora_key("base_model.model.model.layers.3.self_attn.q_proj.base_layer.weight") is None


def test_warm_start_copies_every_tensor(tmp_path: Path) -> None:
    model = _model()
    saved = _save_sft_style(model, tmp_path / "adapter")
    got = train.warm_start(model, tmp_path / "adapter")
    assert got == {"landed": len(saved), "fresh": 0}
    live = {train.lora_key(n): p for n, p in model.named_parameters() if train.lora_key(n)}
    for key, tensor in saved.items():
        assert torch.equal(live[train.lora_key(key)], tensor)
    # A second call sees a nonzero B: a resumed run keeps what it holds.
    assert train.warm_start(model, tmp_path / "adapter") == {"skipped": 1}


def test_warm_start_leaves_extra_trainer_lora_fresh(tmp_path: Path) -> None:
    model = _model()
    saved = _save_sft_style(model, tmp_path / "adapter", drop="layers.1.")
    assert train.warm_start(model, tmp_path / "adapter") == {"landed": len(saved), "fresh": len(saved)}


def test_warm_start_refuses_a_mismatch(tmp_path: Path) -> None:
    _save_sft_style(_model(), tmp_path / "a")
    with pytest.raises(RuntimeError, match="r, alpha, targets"):
        train.warm_start(_model(r=8, alpha=16), tmp_path / "a")
    extra = "base_model.model.model.language_model.layers.9.self_attn.q_proj.lora_A.weight"
    _save_sft_style(_model(), tmp_path / "b", extra=extra)
    with pytest.raises(RuntimeError, match="found no trainer parameter"):
        train.warm_start(_model(), tmp_path / "b")


def test_callbacks_are_opt_in_and_the_sink_writes_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(train.WARM_START_ENV, raising=False)
    monkeypatch.delenv(train.METRICS_ENV, raising=False)
    assert train._callbacks() == []
    sink = tmp_path / "metrics.jsonl"
    monkeypatch.setenv(train.METRICS_ENV, str(sink))
    (cb,) = train._callbacks()
    state = transformers.TrainerState()
    state.global_step = 3
    cb.on_log(None, state, None, logs={"reward/within_group_std": 0.2, "eval_attack/solved": 0.25})
    row = json.loads(sink.read_text())
    assert row["step"] == 3 and row["reward/within_group_std"] == 0.2 and row["eval_attack/solved"] == 0.25
    monkeypatch.setenv(train.WARM_START_ENV, str(tmp_path))
    _, metrics = train._callbacks()
    with pytest.raises(RuntimeError, match="never ran"):
        metrics.on_log(None, state, None, logs={})
