"""Score a fixed teacher-forced history with the Transformers 5.26.0 Qwen4 text graph.

Read checkpoint slots on demand to avoid materializing expert packs and Engram tables.
The dynamic FP8 mode emulates per-token, per-128-channel E4M3 activations in PyTorch on
the CPU with separate block scales. The W8A16 mode rounds scaled weights to BF16 and
uses the Transformers expert graph with FP32 routed accumulation.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextRotaryEmbedding


class Checkpoint:
    def __init__(self, path, stack):
        self.path = path
        self.stack = stack
        self.index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def shard(self, name):
        file = self.index[name]
        if file not in self.files:
            self.files[file] = self.stack.enter_context(safe_open(self.path / file, framework="pt", device="cpu"))
        return self.files[file]

    def tensor(self, name):
        return self.shard(name).get_tensor(name)

    def slice(self, name):
        return self.shard(name).get_slice(name)


class Lookup(nn.Module):
    def __init__(self, ckpt, key):
        super().__init__()
        self.ckpt = ckpt
        self.keys = sorted(
            (name for name in ckpt.index if re.fullmatch(re.escape(key) + r"\.shard_\d+\.weight", name)),
            key=lambda name: int(name.split(".shard_")[1].split(".")[0]),
        )
        if not self.keys:
            self.keys = [key + ".weight"]
        self.weight = torch.empty(0)
        self.boundaries = [0]
        for name in self.keys:
            self.boundaries.append(self.boundaries[-1] + ckpt.slice(name).get_shape()[0])
        self.scale = ckpt.tensor(key + ".weight_scale").float() if key + ".weight_scale" in ckpt.index else None

    def forward(self, ids):
        width = self.ckpt.slice(self.keys[0]).get_shape()[1]
        out = torch.empty((*ids.shape, width), dtype=torch.bfloat16)
        found = 0
        for j, name in enumerate(self.keys):
            start, end = self.boundaries[j : j + 2]
            mask = (ids >= start) & (ids < end)
            if not mask.any():
                continue
            row_ids = ids[mask] - start
            # PyTorch cannot gather float8 on CPU, so fetch only the indexed rows from the mmap.
            if self.scale is not None:
                table = self.ckpt.tensor(name).view(torch.uint8)
                rows = table[row_ids].view(torch.float8_e4m3fn).float() * self.scale
            else:
                rows = self.ckpt.tensor(name)[row_ids]
            out[mask] = rows.to(out.dtype)
            found += row_ids.numel()
        if found != ids.numel():
            raise RuntimeError("Engram index outside all shards")
        return out


def linear_fp8(x, w, scale, mode):
    n, k = w.shape
    if tuple(scale.shape) != (n // 128, k // 128):
        raise ValueError(f"unsupported scale shape {scale.shape} for {w.shape}")
    if mode == "w8a16":
        dequant = (w.float().reshape(n // 128, 128, k // 128, 128) * scale[:, None, :, None]).reshape(n, k)
        return F.linear(x, dequant.bfloat16())
    blocks = x.float().reshape(-1, k // 128, 128)
    xscale = blocks.abs().amax(-1).clamp_min(1e-10) / 448.0
    xcodes = (blocks / xscale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    wblocks = w.float().reshape(n, k // 128, 128)
    partials = torch.bmm(xcodes.transpose(0, 1), wblocks.permute(1, 2, 0))
    block_scale = scale.repeat_interleave(128, 0).T
    output = (partials * xscale.T.unsqueeze(-1) * block_scale.unsqueeze(1)).sum(dim=0)
    return output.to(x.dtype)


class Experts(nn.Module):
    def __init__(self, ckpt, prefix, mode):
        super().__init__()
        self.ckpt, self.prefix, self.mode = ckpt, prefix, mode

    def linear(self, x, key):
        w = self.ckpt.tensor(key + ".weight")
        return linear_fp8(x, w, self.ckpt.tensor(key + ".weight_scale_inv"), self.mode)

    def forward(self, h, selected, weights):
        result = torch.zeros_like(h, dtype=h.dtype if self.mode == "bf16" else torch.float32)
        for expert in torch.unique(selected).tolist():
            pos, rows = torch.where(selected.T == expert)
            prefix = f"{self.prefix}.{expert}."
            x = h[rows]
            if self.mode == "bf16":
                gate_up = self.ckpt.slice(self.prefix + ".gate_up_proj")[expert]
                down = self.ckpt.slice(self.prefix + ".down_proj")[expert]
                gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
                y = F.linear(F.silu(gate) * up, down) * weights[rows, pos, None]
            else:
                gate = self.linear(x, prefix + "gate_proj")
                up = self.linear(x, prefix + "up_proj")
                y = self.linear(F.silu(gate) * up, prefix + "down_proj")
                y = y.float() * weights[rows, pos, None].float()
            result.index_add_(0, rows, y.to(result.dtype))
        return result.to(h.dtype)


def model_load(path, ckpt, mode):
    spec = json.loads((path / "config.json").read_text())["text_config"]
    cfg = Qwen4MoeTextConfig(**spec)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    cfg.use_cache = False
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Qwen4MoeForCausalLM(cfg)
    finally:
        torch.set_default_dtype(torch.float32)
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg)
    model.model.rotary_emb.to("cpu")
    prefix = "model.language_model"
    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts = Experts(ckpt, f"{prefix}.layers.{i}.mlp.experts", mode)
        if layer.ple is not None:
            key = f"{prefix}.layers.{i}.ple.ple_embedding.ngram_embedding"
            layer.ple.ple_embedding.ngram_embedding = Lookup(ckpt, key)

    names = list(model.named_parameters()) + list(model.named_buffers())
    for name, old in names:
        if not old.is_meta and name.startswith("model.rotary_emb."):
            continue
        key = name.replace("model.", f"{prefix}.", 1) if name.startswith("model.") else name
        value = ckpt.tensor(key)
        if value.shape != old.shape:
            raise ValueError(f"{name} geometry differs: {value.shape} vs {old.shape}")
        path, attr = name.rsplit(".", 1)
        owner = model.get_submodule(path)
        setattr(owner, attr, nn.Parameter(value, requires_grad=False) if isinstance(old, nn.Parameter) else value)
    return model.eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("ids", type=Path)
    parser.add_argument("prompt_length", type=int)
    parser.add_argument("mode", choices=("bf16", "w8a16", "dynamic-fp8"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("REF_THREADS", 6)))
    torch.set_num_interop_threads(1)
    ids = [int(v) for v in re.findall(r"\d+", args.ids.read_text())]
    if not 0 < args.prompt_length < len(ids):
        parser.error("the fixture must contain a nonempty prompt and continuation")
    with ExitStack() as stack:
        ckpt = Checkpoint(args.checkpoint, stack)
        model = model_load(args.checkpoint, ckpt, args.mode)
        for i, layer in enumerate(model.model.layers):
            layer.register_forward_hook(lambda *_args, idx=i: print(f"layer {idx} done", flush=True))
        # Position prefix_length - 1 predicts the first supplied label.
        output = model(input_ids=torch.tensor([ids[:-1]]), use_cache=False).logits[0].float()
        logits = output[args.prompt_length - 1:]
        labels = ids[args.prompt_length:]
        # Stable sort breaks exact ties toward the lower token ID, as the Xe2 reader does.
        best = torch.argsort(logits, dim=1, descending=True, stable=True)[:, :2]
        rows = []
        for i, (label, pair) in enumerate(zip(labels, best.tolist(), strict=True)):
            a, b = pair
            x, y, label_logit = logits[i, [a, b, label]].tolist()
            rows.append({"step": i, "label": label, "top": a, "runner_up": b,
                         "logit": x, "next": y, "margin": x - y, "label_logit": label_logit})
        args.out.write_text(json.dumps({"mode": args.mode, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
