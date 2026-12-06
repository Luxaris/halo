WF-2a retry (warm start from WF-1, own 54% / Kimi+W3 46%, lr 5e-5, 1 epoch): H 0.160, dev seed 0 0.24, tool errors 30%; fails the SFT gate, WF-2 killed.
Diff against the floor LoRA (sft-4e025cb6fffc, own turns only): same config (r64/a128 q/k/v/o, max_length 32768, packing, last-assistant loss), template and Halo image; no row near 32k tokens; warm start copied 80 tensors with matching keys, shapes, r and alpha.
Tool errors on dev are garbled code (SyntaxError 104 of 269), not escaping; arguments render as vLLM's qwen3_xml parser reads them; the loss mask trains the last assistant turn only.
Packing is not a cause: the fla fast path isolates packed rows, and the floor packed too.
Verdict: no pipeline bug; Kimi-K3.1-Pro low-effort turns (terse reasoning, fast code) corrupt the student's code even from WF-1.
