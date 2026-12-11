"""Compare the next token of a native Qwen4 TFQ5 server with eager Transformers."""

# Tested with Transformers 5.26.0, PyTorch, tokenizers, NumPy, safetensors and the repository Zig.

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


class PackedExperts:
    def __init__(self, snapshot, library, config):
        self.library = ctypes.CDLL(str(library))
        size, ptr = ctypes.c_size_t, ctypes.c_void_p
        self.hidden = config.hidden_size
        self.intermediate = config.moe_intermediate_size
        self.library.configure.argtypes = [size] * 5
        if self.library.configure(config.num_hidden_layers, config.num_experts, config.num_experts_per_tok, self.hidden, self.intermediate):
            raise ValueError("Unsupported packed Qwen4 geometry")
        self.library.setTables.argtypes = [ptr, size]
        self.library.setLayer.argtypes = [size, ptr, size]
        self.library.project.argtypes = [size, size, size, ptr, size, ptr, size]
        self.mappings = []
        def mapped(name):
            data = np.memmap(snapshot / name, mode="r", dtype="u1")
            self.mappings.append(data)
            return data.ctypes.data, data.nbytes
        if self.library.setTables(*mapped("pw_v5_tables.bin")):
            raise ValueError("Invalid TFQ5 tables")
        for layer in range(config.num_hidden_layers):
            if self.library.setLayer(layer, *mapped(f"moe_L{layer:02}.tffp5")):
                raise ValueError(f"Invalid TFQ5 expert shard at layer {layer}")

    def linear(self, layer, expert, index, x):
        result = []
        for row in x.reshape(-1, x.shape[-1]):
            src = row.float().contiguous().numpy()
            dst = np.empty(self.hidden if index == 2 else self.intermediate, dtype=np.float64)
            if self.library.project(layer, expert, index, src.ctypes.data, src.size, dst.ctypes.data, dst.size):
                raise ValueError(f"Invalid projection in layer {layer}, expert {expert}")
            result.append(torch.from_numpy(dst).to(dtype=x.dtype))
        return torch.stack(result).reshape(*x.shape[:-1], -1)


class ExpertWeight:
    """The official expert loop indexes a weight and calls F.linear. Replace only its packed projection."""
    def __init__(self, packed, layer, indices, expert=None):
        self.packed, self.layer, self.indices, self.expert = packed, layer, indices, expert

    def __getitem__(self, expert):
        return ExpertWeight(self.packed, self.layer, self.indices, int(expert))

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is not torch.nn.functional.linear:
            return NotImplemented
        x, weight = args
        return torch.cat([weight.packed.linear(weight.layer, weight.expert, j, x) for j in weight.indices], dim=-1)


class PackedTable(torch.nn.Module):
    def __init__(self, snapshot, prefix):
        super().__init__()
        self.weight = torch.empty(0)  # Transformers checks the embedding device before gathering.
        self.scale = json.loads((snapshot / "ngram-format.json").read_text())["scale"]
        found = {}
        for path in sorted(snapshot.glob("ngram-fp8-*.safetensors")):
            reader = safe_open(path, framework="pt")
            for key in reader.keys():
                match = re.fullmatch(re.escape(prefix) + r"\.shard_(\d+)\.weight", key)
                if match:
                    found[int(match[1])] = reader.get_slice(key)
        self.shards = [found[i] for i in range(len(found))]
        self.rows = self.shards[0].get_shape()[0]
        if any(shard.get_shape()[0] != self.rows for shard in self.shards[:-1]):
            raise ValueError("Nonuniform PLE shard layout")

    def forward(self, ids):
        values = []
        for token in ids.flatten().tolist():
            part, row = divmod(token, self.rows)
            values.append((self.shards[part][row:row+1].float() * self.scale).bfloat16())
        return torch.cat(values).reshape(*ids.shape, -1)


def load(snapshot, packed, config):
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    with torch.device("meta"):
        model = hf.Qwen4MoeTextModel(config).eval()
    model.rotary_emb = hf.Qwen4MoeTextRotaryEmbedding(config)
    for i, layer in enumerate(model.layers):
        experts = layer.mlp.experts
        del experts.gate_up_proj, experts.down_proj
        experts.gate_up_proj = ExpertWeight(packed, i, (0, 1))
        experts.down_proj = ExpertWeight(packed, i, (2,))
        if getattr(layer, "ple", None) is not None:
            prefix = f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding"
            layer.ple.ple_embedding.ngram_embedding = PackedTable(snapshot, prefix)
    weights = {}
    head = None
    for path in snapshot.glob("*.safetensors"):
        if path.name.startswith("ngram-fp8-"):
            continue
        reader = safe_open(path, framework="pt")
        for key in reader.keys():
            if key.startswith("model.language_model."):
                weights[key.removeprefix("model.language_model.")] = reader.get_tensor(key)
            elif key == "lm_head.weight":
                head = reader.get_tensor(key)
    model.load_state_dict(weights, assign=True, strict=True)
    if head is None or any(v.is_meta for v in list(model.parameters()) + list(model.buffers())):
        raise ValueError("Incomplete checkpoint")
    return model, head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--zig", default="zig")
    parser.add_argument("--url", help="Optional OpenAI-compatible server, e.g. http://127.0.0.1:8888")
    parser.add_argument("--model", default="Qwen4-35B-A3B-TFQ-Ultra")
    parser.add_argument("--prompt", action="append")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    prompts = args.prompt or ["Hello", "Paris", "The capital of France is", "2 + 2 =", "A B C",
                              "The largest planet in our solar system is",
                              "Write a short Python function that computes the Fibonacci sequence and explain it.",
                              "What is the meaning of life? Explain in 5000 words"]
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    mismatches = 0
    with tempfile.TemporaryDirectory() as temp, torch.inference_mode():
        library = Path(temp) / ("reference.dylib" if sys.platform == "darwin" else "reference.so")
        subprocess.run([args.zig, "build-lib", "-dynamic", "-O", "ReleaseFast", "--dep", "tfq5", "--dep", "moe_geometry",
                        f"-Mroot={here}/qwen4_moe_reference.zig",
                        f"-Mtfq5={here.parent.parent}/zig/src/core/tfq5_format.zig", f"-Mmoe_geometry={here.parent.parent}/zig/src/families/qwen4/moe_geometry.zig", f"-femit-bin={library}"], check=True)
        config = hf.Qwen4MoeTextConfig.from_dict(json.loads((args.snapshot / "config.json").read_text())["text_config"])
        model, head = load(args.snapshot, PackedExperts(args.snapshot, library, config), config)
        for prompt in prompts:
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            hidden = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0, -1]
            values, indices = torch.nn.functional.linear(hidden, head).float().topk(8)
            result = dict(prompt=prompt, ids=ids, top=indices.tolist(), logits=values.tolist())
            if args.url:
                body = dict(model=args.model, prompt=ids, temperature=0, draft=False, max_tokens=1)
                req = urllib.request.Request(args.url.rstrip("/") + "/v1/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as response:
                    actual = json.load(response)["tensorfold"]["token_sha256"]
                result["equal"] = actual == hashlib.sha256(str(indices[0].item()).encode()).hexdigest()
                mismatches += int(not result["equal"])
            print(json.dumps(result), flush=True)
    return int(bool(mismatches))


if __name__ == "__main__":
    sys.exit(main())
