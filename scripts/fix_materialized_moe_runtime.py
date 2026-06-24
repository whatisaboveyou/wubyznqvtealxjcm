#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Patch materialized golden.py MoE reference helper."""

from pathlib import Path


MOE_FFN = '''def _moe_ffn(names, args, attrs, device):
    x = _safe_float(_arg("x", names, args), (1, 1), device)
    expert_idx = _safe_int(_arg("expert_idx", names, args), (x.shape[0], 1), device)
    probs = _optional_float(_arg("probs", names, args), expert_idx.shape, device, 1.0)
    out_base = _optional_float(_arg("out", names, args), x.shape, device, 0.0)
    weight1 = _safe_float(_arg("weight1", names, args), (1, x.shape[1] * 2, x.shape[1]), device)
    weight2 = _safe_float(_arg("weight2", names, args), (weight1.shape[0], x.shape[1], max(1, weight1.shape[1] // 2)), device)
    out = out_base.clone()
    counts = torch.zeros(weight1.shape[0], device=device)
    for t in range(x.shape[0]):
        accum = torch.zeros(out.shape[1], device=device)
        for j in range(expert_idx.shape[1]):
            e = int(expert_idx[t, j].item()) % weight1.shape[0]
            hidden = x[t].float().matmul(weight1[e].float().transpose(0, 1))
            if hidden.shape[-1] >= 2:
                a, b = hidden.chunk(2, dim=-1)
                mid = torch.nn.functional.silu(a) * b
            else:
                mid = torch.nn.functional.silu(hidden)
            w2 = weight2[e].float()
            if w2.dim() == 1:
                proj = mid.reshape(-1)[:1] * w2.reshape(-1)
            elif w2.shape[-1] == mid.shape[-1]:
                proj = mid.matmul(w2.transpose(0, 1))
            elif w2.shape[0] == mid.shape[-1]:
                proj = mid.matmul(w2)
            else:
                k = max(1, min(mid.shape[-1], w2.shape[-1]))
                proj = mid[..., :k].matmul(w2[..., :k].transpose(0, 1))
            usable = min(accum.numel(), proj.numel())
            accum[:usable] += float(probs[t, j].item()) * proj.reshape(-1)[:usable]
            counts[e] += 1
        out[t] = out[t] + accum
    return [out, counts.to(torch.int32)]
'''


def patch_file(path: Path) -> bool:
    text = path.read_text()
    start = text.find("def _moe_ffn(")
    if start == -1:
        return False
    end = text.find("\ndef _epilogue_cache(", start)
    if end == -1:
        raise RuntimeError(f"could not find _epilogue_cache after _moe_ffn in {path}")
    end += 1
    updated = text[:start] + MOE_FFN + "\n" + text[end:]
    if updated != text:
        path.write_text(updated)
        return True
    return False


def main() -> None:
    paths = list(Path("tasks/level0").glob("*/golden.py")) + [Path("scripts/materialize_level0_candidate_bank.py")]
    changed = sum(1 for path in paths if patch_file(path))
    print({"changed": changed})


if __name__ == "__main__":
    main()
