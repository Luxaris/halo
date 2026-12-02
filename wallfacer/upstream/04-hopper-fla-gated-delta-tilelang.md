Title: [bug] hopper-1.3.0: Qwen3.5/3.6 SFT dies at the first backward (fla #640); tilelang 0.1.16 fixes it

Before filing: same failure as #309 (fixed by PR #312's torch fallback); post as a comment on #309 instead.

- [x] I'm taking part in the Halo Competition

## Environment

- 1x H200 (Modal), `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, Halo `main` aece45c1; Qwen3.6-35B-A3B LoRA SFT
- torch 2.11.0+cu130, triton 3.6.0+git5d72932fc5.nv26.3, flash-linear-attention 0.6.0, nvcc in /usr/local/cuda/bin

## What happens

SFT exits at step 0 in `fla.ops.common.chunk_o.chunk_bwd_dqkwg`: `RuntimeError: Triton >= 3.4.0 and < 3.7.1 on
Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg (see #640). Please upgrade Triton to >= 3.7.1 or
install tilelang`. The image pins both: `Dockerfile:287-288` (`flash-linear-attention==0.6.0`), `uv.lock:3109-3110`
(triton 3.6.0). Expected: training runs (it does on `blackwell-1.3.0`, per #309).

## Minimal repro (inside the image, any Hopper GPU)

```python
import torch, torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
torch.manual_seed(0); H, K, V, lens = 32, 128, 128, [300, 212]; T = sum(lens)  # Qwen3.6 linear-attn shapes
cu = torch.tensor([0, lens[0], T], device="cuda", dtype=torch.int32)
q, k, v, do = (torch.randn(1, T, H, d, device="cuda") for d in (K, K, V, V))
g, beta = F.logsigmoid(torch.randn(1, T, H, device="cuda")) * 0.5, torch.sigmoid(torch.randn(1, T, H, device="cuda"))
def ref(q, k, v, g, beta):  # fp32 recurrence of one sequence
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1); S = q.new_zeros(H, K, V); out = []
    for t in range(q.shape[1]):
        S = S * g[0, t].exp()[:, None, None]
        u = beta[0, t][:, None] * (v[0, t] - torch.einsum("hk,hkv->hv", k[0, t], S))
        S = S + k[0, t][:, :, None] * u[:, None, :]
        out.append(torch.einsum("hk,hkv->hv", q[0, t] * K**-0.5, S))
    return torch.stack(out)[None]
xs = [x.bfloat16().requires_grad_() for x in (q, k, v)] + [g.clone().requires_grad_(), beta.bfloat16().requires_grad_()]
o, _ = chunk_gated_delta_rule(*xs, scale=K**-0.5, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
o.backward(do.bfloat16())  # without tilelang: RuntimeError "Triton >= 3.4.0 and < 3.7.1 on Hopper ... (see #640)"
ys = [x.clone().requires_grad_() for x in (q, k, v, g, beta)]
r = torch.cat([ref(*(y[:, a:b] for y in ys)) for a, b in zip(cu[:-1].tolist(), cu[1:].tolist())], 1)
r.backward(do)
rel = lambda a, b: f"{float((a.float() - b).norm() / b.norm()):.4f}"
print("o", rel(o.detach(), r.detach()), *(f"{n} {rel(x.grad, y.grad)}" for n, x, y in zip("q k v g beta".split(), xs, ys)))
```

## Workaround we used

`pip install tilelang==0.1.16` on top of the image. fla's TileLang backend is on by default (`FLA_TILELANG`) once
tilelang imports and nvcc works; the log shows `[FLA Backend] common.chunk_bwd_dqkwg -> tilelang`. Our probe (same
shapes and method as above) on H200: o and q/k/v/g/beta grads within 0.55% of the fp32 recurrence (bf16 level);
a 32k-token packed row JIT-compiles once in 19 s, then fwd+bwd takes 9 to 18 ms. Qwen3.6-35B-A3B LoRA SFT then
ran all 160 steps on 1x H200. torch and triton were unchanged, but pip replaced nvidia-nccl-cu13 2.31.2 with
2.28.9 and nvidia-cublas 13.8.0.4 with 13.1.0.3 (tilelang's deps); we did not test multi-GPU after that.

## Suggested fix

Add tilelang to the hopper image and lock, installed so the image keeps its NCCL and cuBLAS (for example
`--no-deps` plus `z3-solver<4.15.5` and `cloudpickle`; untested by us). With #312 also merged, Hopper uses fla's
own TileLang kernel and the torch fallback only covers images without it.
