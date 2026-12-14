"""Bounded loading of the official Qwen4 FP8 text graph on four XPUs for fixed-history scoring."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import json
import re

from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from kernels import get_kernel
import torch
from torch import nn
from transformers import Qwen4MoeTextConfig
from transformers.integrations import finegrained_fp8 as fp8
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextRotaryEmbedding

from qwen4_xpu_reference import Checkpoint, top_rows

KERNEL = "d46ff509c2cad46f4390ca41fe9d7dcbb1559d92"


def copy_weight(dst, src):
    if dst.shape != src.shape or dst.dtype != src.dtype:
        raise ValueError(f"checkpoint {src.shape}/{src.dtype}, destination {dst.shape}/{dst.dtype}")
    dst.copy_(src)


def install_experts(cfg, ckpt, layer, prefix, device):
    with torch.device("meta"):
        experts = fp8.FP8Experts(cfg, block_size=(128, 128))
    experts.to_empty(device=device)
    for expert in range(cfg.num_experts):
        for suffix, field in (("weight", ""), ("weight_scale_inv", "_scale_inv")):
            dst = getattr(experts, "gate_up_proj" + field)[expert]
            gate, up = dst.chunk(2, dim=0)
            for proj, target in (("gate_proj", gate), ("up_proj", up), ("down_proj", getattr(experts, "down_proj" + field)[expert])):
                copy_weight(target, ckpt.tensor(f"{prefix}.{expert}.{proj}.{suffix}"))
    add_hook_to_module(experts, AlignDevicesHook(execution_device=device, io_same_device=True))
    layer.mlp.experts = experts


def install_table(ckpt, ple, prefix):
    old = ple.ngram_embedding
    with torch.device("meta"):
        table = fp8.FP8Embedding(old.num_embeddings, old.embedding_dim, old.padding_idx)
    table.to_empty(device="xpu:3")
    # Preserve the checkpoint scale dtype, as in the Transformers loader.
    table.weight_scale = nn.Parameter(ckpt.tensor(prefix + ".weight_scale").to("xpu:3"), requires_grad=False)
    shards = sorted((key for key in ckpt.index if re.fullmatch(re.escape(prefix) + r"\.shard_\d+\.weight", key)),
                    key=lambda key: int(key.split(".shard_")[1].split(".")[0]))
    start = 0
    for i, key in enumerate(shards):
        if not key.endswith(f".shard_{i}.weight"):
            raise ValueError(f"noncontiguous table at {key}")
        shard = ckpt.tensor(key)
        copy_weight(table.weight[start:start + len(shard)], shard)
        start += len(shard)
    if start != old.num_embeddings:
        raise ValueError(f"loaded {start} of {old.num_embeddings} embedding rows")
    ple.ngram_embedding = table


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("ids", type=Path)
    parser.add_argument("prompt_length", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    spec = json.loads((args.checkpoint / "config.json").read_text())
    cfg = Qwen4MoeTextConfig(**spec["text_config"])
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    q = spec["quantization_config"]
    if q["activation_scheme"] != "dynamic" or q["weight_block_size"] != [128, 128] or cfg.num_hidden_layers != 40:
        raise ValueError("requires the official 40-layer, block-scaled dynamic FP8 checkpoint")
    kernel = get_kernel("kernels-community/finegrained-fp8", revision=KERNEL, backend="xpu")
    # Bind Transformers' standard fine-grained FP8 functions to the recorded publisher build.
    original = fp8.lazy_load_kernel
    fp8.lazy_load_kernel = lambda name, *a, **kw: kernel if name == "finegrained-fp8" else original(name, *a, **kw)
    calls = {}
    original_matmul = kernel.matmul_2d

    def counted(*a, **kw):
        result = original_matmul(*a, **kw)
        key = str(result.device)
        calls[key] = calls.get(key, 0) + 1
        return result

    kernel.matmul_2d = counted
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Qwen4MoeForCausalLM(cfg)
    finally:
        torch.set_default_dtype(torch.float32)
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to("xpu:0")
    prefix = "model.language_model"
    with ExitStack() as stack:
        ckpt = Checkpoint(args.checkpoint, stack)
        for i, layer in enumerate(model.model.layers):
            device = torch.device("xpu", 0 if i < 10 else 1 if i < 23 else 2 if i < 36 else 3)
            install_experts(cfg, ckpt, layer, f"{prefix}.layers.{i}.mlp.experts", device)
            if layer.ple is not None:
                install_table(ckpt, layer.ple.ple_embedding, f"{prefix}.layers.{i}.ple.ple_embedding.ngram_embedding")
            print(f"installed layer {i}", flush=True)
        for name, old in list(model.named_parameters()) + list(model.named_buffers()):
            if not old.is_meta:
                continue
            key = name.replace("model.", prefix + ".", 1) if name.startswith("model.") else name
            value = ckpt.tensor(key)
            if value.shape != old.shape:
                raise ValueError(f"{key} geometry {value.shape}, expected {old.shape}")
            path, attr = name.rsplit(".", 1)
            v = value.to("xpu:0")
            setattr(model.get_submodule(path), attr, nn.Parameter(v, requires_grad=False) if isinstance(old, nn.Parameter) else v)
        ids = list(map(int, args.ids.read_text().split()))
        if not 0 < args.prompt_length < len(ids):
            parser.error("expected a prompt and a continuation")
        logits = model.eval()(input_ids=torch.tensor([ids[:-1]], device="xpu:0"), use_cache=False).logits[0, args.prompt_length-1:].float().cpu()
    if not torch.isfinite(logits).all() or len(calls) != 4:
        raise RuntimeError(f"nonfinite output or missing FP8 device calls: {calls}")
    rows = top_rows(logits, ids[args.prompt_length:])
    args.out.write_text(json.dumps(dict(kernel=KERNEL, matmul_calls=calls, mode="transformers-xpu", rows=rows), indent=2) + "\n")
    print(f"{len(rows)} rows, {calls}", flush=True)


if __name__ == "__main__":
    main()
