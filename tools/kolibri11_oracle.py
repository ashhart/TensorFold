#!/usr/bin/env python3
"""Kolibri 1.1 oracle: the publisher-named Transformers implementation run layer by layer against TensorFold's taps.

Reads `kolibri-audit-taps` dumps (tf-cuda-test) and runs the reference's own modules (Kolibri1_1DecoderLayer and its
parts) on the checkpoint's tensors, FP8 blocks dequantized exactly. Nothing of the reference is copied here: its
classes are imported from the Transformers tree given by --transformers (run with python3 -I from a separate cwd).

  free    the reference from the embeddings, every layer, in variants (fp32 with and without NVFP4 K/V, bf16),
          compared per layer and at the logits with each --tf dump; --dump keeps its detail layers' inputs
  layers  the reference's detail layers on given inputs (TF's own taps, or a free run's dump) in float64, every
          stage compared with a TF dump; exits 1 when a stage passes its tolerance
  pool    past index_pool_size: the reference's Kolibri1_1Indexer on an indexer's keys and queries as the engine
          wrote them (`tf-cuda-test kolibri11-long pool ... DIR`), its summaries, blocks and lists against the
          engine's; exits 1 when a row differs outside an fp32 tie
"""
import argparse, json, math, os, sys, time

DETAIL = (2, 4, 9, 14, 24, 49)
# Relative L2 bounds a clean bf16 engine stays well inside against float64 on the same inputs (stage: bound)
# res_out: layer 24 sits at 1.15 % both ways (router ties within 0.0033 flip 1.4 % of picks)
# k_nvfp4/v_nvfp4: an indexed owner's K and V against the reference's NVFP4 rows (bf16 rows sit ~9 % away)
TOLERANCE = {"q": 0.02, "k": 0.02, "v": 0.02, "att": 0.03, "o": 0.03, "res_mid": 0.01, "mo": 0.05, "res_out": 0.02,
             "pick_mismatch": 0.02, "wts": 0.02, "select_mismatch": 0.02, "k_nvfp4": 0.04, "v_nvfp4": 0.04}


def load_reference(path):
    sys.path.insert(0, path)
    import torch
    import transformers
    from transformers.models.kolibri1_1 import modeling_kolibri1_1 as mod
    from transformers.models.kolibri1_1.configuration_kolibri1_1 import Kolibri1_1Config
    from transformers import masking_utils, cache_utils
    return torch, transformers, mod, Kolibri1_1Config, masking_utils, cache_utils


class Checkpoint:
    """The checkpoint's tensors by name, FP8 weights dequantized with their 128 x 128 block scales."""

    def __init__(self, torch, model_dir):
        from safetensors import safe_open
        self.torch, self.dir = torch, model_dir
        self.map = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        self.files = {}
        self.safe_open = safe_open

    def raw(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = self.safe_open(os.path.join(self.dir, f), framework="pt")
        return self.files[f].get_tensor(name)

    def get(self, name, dtype, device):
        t = self.raw(name)
        scale_name = name[: -len("weight")] + "weight_scale_inv"
        if t.dtype == self.torch.float8_e4m3fn and scale_name in self.map:
            w = t.to(device).to(self.torch.float64)
            s = self.raw(scale_name).to(device).to(self.torch.float64)
            s = s.repeat_interleave(128, 0)[: w.shape[0]].repeat_interleave(128, 1)[:, : w.shape[1]]
            return (w * s).to(dtype)
        return t.to(device).to(dtype)


def layer_state(ck, cfg, i, dtype, device, attention_only=False):
    """Layer i's tensors under the reference's module names (the publisher's conversion: renames, stacked experts)."""
    torch = ck.torch
    p = f"model.layers.{i}."
    g = lambda n: ck.get(p + n, dtype, device)
    sd = {"input_layernorm.weight": g("input_layernorm.weight"),
          "self_attn.q_proj.weight": g("self_attn.q_proj.weight"), "self_attn.q_norm.weight": g("self_attn.q_norm.weight"),
          "self_attn.o_proj.weight": g("self_attn.o_proj.weight")}
    if cfg.kv_source_layers[i] == i:
        for n in ("k_proj", "v_proj", "k_norm"):
            sd[f"self_attn.{n}.weight"] = g(f"self_attn.{n}.weight")
    if attention_only:
        return sd
    sd["post_self_attn_layernorm.weight"] = g("post_attn_norm.weight")
    sd["post_attention_layernorm.weight"] = g("post_attention_layernorm.weight")
    sd["post_mlp_layernorm.weight"] = g("post_ffn_norm.weight")
    if i in cfg.mlp_only_layers:
        for n in ("gate_proj", "up_proj", "down_proj"):
            sd[f"mlp.{n}.weight"] = g(f"mlp.{n}.weight")
        return sd
    sd["mlp.gate.weight"] = g("mlp.gate.weight")
    sd["mlp.gate.e_score_correction_bias"] = ck.get(p + "moe.router.expert_bias", torch.float32, device)
    for n in ("gate_proj", "up_proj", "down_proj"):
        sd[f"mlp.shared_experts.{n}.weight"] = g(f"mlp.shared_experts.{n}.weight")
    e = cfg.num_experts
    sd["mlp.experts.gate_up_proj"] = torch.stack([torch.cat([g(f"mlp.experts.{j}.gate_proj.weight"),
                                                             g(f"mlp.experts.{j}.up_proj.weight")]) for j in range(e)])
    sd["mlp.experts.down_proj"] = torch.stack([g(f"mlp.experts.{j}.down_proj.weight") for j in range(e)])
    return sd


class Reference:
    def __init__(self, args):
        (self.torch, self.tf, self.mod, Config, self.masks, self.caches) = load_reference(args.transformers)
        torch = self.torch
        self.cfg = Config.from_pretrained(args.model)
        self.cfg._attn_implementation = "eager"
        if hasattr(self.cfg, "_experts_implementation"):
            self.cfg._experts_implementation = "eager"
        self.ck = Checkpoint(torch, args.model)
        self.device = args.device
        torch.set_grad_enabled(False)

    def layer(self, i, dtype, attention_only=False):
        torch = self.torch
        with torch.device("meta"):
            m = (self.mod.Kolibri1_1Attention(self.cfg, i) if attention_only else self.mod.Kolibri1_1DecoderLayer(self.cfg, i))
        sd = layer_state(self.ck, self.cfg, i, dtype, self.device, attention_only)
        if attention_only:
            sd = {k[len("self_attn."):]: v for k, v in sd.items() if k.startswith("self_attn.")}
        m.load_state_dict(sd, strict=True, assign=True)
        return m.eval()

    def masks_for(self, x, pos):
        kw = dict(config=self.cfg, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos)
        return {"indexed_attention": self.masks.create_causal_mask(**kw, allow_is_causal_skip=False),
                "sliding_attention": self.masks.create_sliding_window_causal_mask(**kw)}

    def rope(self, x, pos):
        with self.torch.device(self.device):
            r = self.mod.Kolibri1_1RotaryEmbedding(self.cfg)
        return r(x, pos)


def route_missing(pick, wts):
    """The router ran, so both its taps are owed: true when either is absent (None)."""
    return pick is None or wts is None


def breach(val, bound):
    """A metric past its bound or not a number (NaN, inf). None (no tap in this mode) is not a breach."""
    return val is not None and (not math.isfinite(val) or val > bound)


def stats(a, b):
    """a: the engine, b: the reference (float64 on the host)."""
    import numpy as np
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "rel_l2": float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)), "ref_max": float(np.abs(b).max())}


def read_tf(d, name, layer, dtype, shape):
    import numpy as np
    path = os.path.join(d, f"{name}-{layer}.bin")
    if not os.path.exists(path):
        return None
    if dtype == "bf16":
        raw = np.fromfile(path, np.uint16).astype(np.uint32) << 16
        return raw.view(np.float32).reshape(shape)
    return np.fromfile(path, {"f32": np.float32, "i32": np.int32}[dtype]).reshape(shape)


def logit_rows(n):
    return [r for r in range(n) if r % 4 == 3 or (r + 1) % 512 == 0 or r + 1 == n]


def out_rows(n):
    return logit_rows(n)


def logit_stats(tf_logits, ref_logits, rows, buckets):
    import numpy as np
    out = {}
    lt = tf_logits.astype(np.float64)
    lr = ref_logits.astype(np.float64)
    lt = lt - lt.max(1, keepdims=True)
    lr = lr - lr.max(1, keepdims=True)
    pt = lt - np.log(np.exp(lt).sum(1, keepdims=True))
    pr = lr - np.log(np.exp(lr).sum(1, keepdims=True))
    kl = (np.exp(pr) * (pr - pt)).sum(1)
    top = lt.argmax(1) == lr.argmax(1)
    rows = np.asarray(rows)
    for lo, hi in buckets:
        sel = (rows >= lo) & (rows < hi)
        if sel.any():
            out[f"{lo}-{hi}"] = {"rows": int(sel.sum()), "kl_mean": float(kl[sel].mean()), "kl_max": float(kl[sel].max()),
                                 "top1_agree": float(top[sel].mean()), "max_abs_logit": float(np.abs(tf_logits[sel] - ref_logits[sel]).max())}
    return out


def free(args):
    """The reference from the embeddings in variants, compared per layer and at the logits with each TF dump."""
    import numpy as np
    R = Reference(args)
    torch, cfg = R.torch, R.cfg
    ids = [int(x) for x in open(args.ids).read().replace(",", " ").split()][: args.n]
    n = len(ids)
    variants = args.variants.split(",")
    dtypes = {"fp32-qat": torch.float32, "fp32-noqat": torch.float32, "bf16-qat": torch.bfloat16, "fp64-qat": torch.float64}
    tfs = dict(x.split("=", 1) for x in args.tf)
    rows = out_rows(n)
    buckets = [(0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 1 << 30), (0, 1 << 30)]
    emb = R.ck.raw("model.embed_tokens.weight")[torch.tensor(ids)]
    state = {v: {"x": emb.to(R.device, dtypes[v])[None], "shared": R.caches.KVSharingDict(), "pool": None} for v in variants}
    pos = torch.arange(n, device=R.device)[None]
    report = {"n": n, "variants": variants, "tf": list(tfs), "layers": []}
    if args.dump:
        os.makedirs(args.dump, exist_ok=True)
    for i in range(args.stop or cfg.num_hidden_layers):
        t0 = time.time()
        built = {}
        entry = {"layer": i, "type": cfg.layer_types[i], "kv_from": cfg.kv_source_layers[i], "mlp": "dense" if i in cfg.mlp_only_layers else "moe"}
        for v in variants:
            dt = dtypes[v]
            if dt not in built:
                built = {dt: R.layer(i, dt)}
            layer = built[dt]
            st = state[v]
            if i in cfg.index_layers:
                st["pool"] = None
            if args.dump and v == variants[0] and i in DETAIL:
                st["x"][0].float().cpu().numpy().tofile(os.path.join(args.dump, f"res-in-{i}.bin"))
            masks = R.masks_for(st["x"], pos)
            pe = R.rope(st["x"], pos)
            keep = R.mod.nvfp4_fake_quantize
            if v.endswith("noqat"):
                R.mod.nvfp4_fake_quantize = lambda h: h
            try:
                st["x"], st["pool"] = layer(st["x"], shared_kv_states=st["shared"], attention_mask=masks[cfg.layer_types[i]],
                                            position_ids=pos, position_embeddings=pe, index_pool=st["pool"])
            finally:
                R.mod.nvfp4_fake_quantize = keep
        ref = state[variants[0]]["x"][0, rows].double().cpu().numpy()
        for v in variants[1:]:
            entry[f"{v}_vs_{variants[0]}"] = stats(state[v]["x"][0, rows].double().cpu().numpy(), ref)
        for name, d in tfs.items():
            got = np.fromfile(os.path.join(d, f"res-out-{i}.bin"), np.float32)
            got = got.reshape(-1, cfg.hidden_size)
            if got.shape[0] == n:
                got = got[rows]
            for v in variants:
                entry[f"{name}_vs_{v}"] = stats(got, state[v]["x"][0, rows].double().cpu().numpy())
        entry["seconds"] = round(time.time() - t0, 1)
        report["layers"].append(entry)
        print(json.dumps({k: (v if not isinstance(v, dict) else {"rel_l2": round(v["rel_l2"], 5), "max_abs": round(v["max_abs"], 4)}) for k, v in entry.items()}), flush=True)
        del built
    if args.stop:
        json.dump(report, open(args.out, "w"), indent=1)
        return 0
    norm = R.ck.get("model.norm.weight", torch.float32, R.device)
    head = R.ck.get("lm_head.weight", torch.float32, R.device)
    lr = logit_rows(n)
    logits = {}
    for v in variants:
        x = state[v]["x"][0, lr].float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * norm
        logits[v] = (x @ head.T).double().cpu().numpy()
    report["logits"] = {f"{v}_vs_{variants[0]}": logit_stats(logits[v], logits[variants[0]], lr, buckets) for v in variants[1:]}
    for name, d in tfs.items():
        got = np.fromfile(os.path.join(d, "logits.bin"), np.float32).reshape(len(lr), -1)
        for v in variants:
            report["logits"][f"{name}_vs_{v}"] = logit_stats(got, logits[v], lr, buckets)
    json.dump(report, open(args.out, "w"), indent=1)
    print(json.dumps(report["logits"], indent=1))
    return 0


def layers(args):
    """The reference's detail layers in float64 on given inputs, each stage against the TF dump; 1 when any fails."""
    import numpy as np
    R = Reference(args)
    torch, cfg = R.torch, R.cfg
    meta = json.load(open(os.path.join(args.tf, "meta.json")))
    n, H = meta["rows"], cfg.hidden_size
    h, hk, dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    dt = torch.float64
    pos = torch.arange(n, device=R.device)[None]
    report = {"n": n, "plant": meta.get("plant"), "inputs": args.inputs, "tf": args.tf, "noqat": args.noqat,
              "attention_only": args.attention_only, "layers": {}}
    if args.noqat:  # the counterfactual: the reference without its NVFP4 rounding of indexed K and V
        R.mod.nvfp4_fake_quantize = lambda t: t
    bad = []
    want = [int(x) for x in args.layers.split(",")]
    base = json.load(open(args.baseline)) if args.baseline else None

    def x_in(i):
        a = read_tf(args.inputs, "res-in", i, "f32", (n, H))
        if a is None:
            raise SystemExit(f"no res-in-{i}.bin in {args.inputs}")
        return torch.from_numpy(a.astype(np.float64)).to(R.device)[None]

    for i in want:
        shared = R.caches.KVSharingDict()
        src = cfg.kv_source_layers[i]
        x = x_in(i)
        masks = R.masks_for(x, pos)
        pe = R.rope(x, pos)
        if src != i:  # the owner's K and V from its own input, as the reference's forward shares them
            xs = x_in(src)
            att = R.layer(src, dt, attention_only=True)
            with torch.device("meta"):
                norm = R.mod.Kolibri1_1RMSNorm(H, eps=cfg.rms_norm_eps)
            norm.load_state_dict({"weight": R.ck.get(f"model.layers.{src}.input_layernorm.weight", dt, R.device)}, assign=True)
            att(norm(xs), position_embeddings=pe, attention_mask=masks[cfg.layer_types[src]], shared_kv_states=shared, index_pool=None)
            del att
        only = args.attention_only  # the attention alone: q, k, v, its output and the selection, no MLP (minutes, not hours)
        layer = R.layer(i, dt, attention_only=only)
        sa = layer if only else layer.self_attn
        cap = {}
        hooks = [sa.q_norm.register_forward_hook(lambda m, a, o: cap.__setitem__("q", o)),
                 sa.o_proj.register_forward_pre_hook(lambda m, a: cap.__setitem__("att", a[0])),
                 sa.register_forward_hook(lambda m, a, o: cap.__setitem__("o", o[0]))]
        if not only:
            hooks += [layer.mlp.register_forward_hook(lambda m, a, o: cap.__setitem__("mo", o)),
                      layer.post_attention_layernorm.register_forward_pre_hook(lambda m, a: cap.__setitem__("res_mid", a[0]))]
        if src == i:
            hooks += [sa.k_norm.register_forward_hook(lambda m, a, o: cap.__setitem__("k", o)),
                      sa.v_proj.register_forward_hook(lambda m, a, o: cap.__setitem__("v", o))]
        if not only and i not in cfg.mlp_only_layers:
            hooks.append(layer.mlp.gate.register_forward_hook(lambda m, a, o: cap.__setitem__("route", o)))
        if sa.indexer is not None:
            hooks.append(sa.indexer.register_forward_hook(lambda m, a, o: cap.__setitem__("sel", o[0])))
        pool = None
        if cfg.layer_types[i] == "indexed_attention" and i not in cfg.index_layers:
            if n > cfg.index_pool_size:
                raise SystemExit("a reindexer past index_pool_size needs its indexer's pool: run the free mode")
            m4 = masks["indexed_attention"]  # under the pool size an indexer's pool is every visible key
            pool = (m4[:, 0] if m4.dtype == torch.bool else m4[:, 0] == 0).clone()
        if only:
            with torch.device("meta"):
                norm = R.mod.Kolibri1_1RMSNorm(H, eps=cfg.rms_norm_eps)
            norm.load_state_dict({"weight": R.ck.get(f"model.layers.{i}.input_layernorm.weight", dt, R.device)}, assign=True)
            layer(norm(x), position_embeddings=pe, attention_mask=masks[cfg.layer_types[i]], shared_kv_states=shared, index_pool=pool)
            out = None
        else:
            out, _ = layer(x, shared_kv_states=shared, attention_mask=masks[cfg.layer_types[i]], position_ids=pos,
                           position_embeddings=pe, index_pool=pool)
        for hk_ in hooks:
            hk_.remove()
        e = {"type": cfg.layer_types[i], "kv_from": src, "mlp": "dense" if i in cfg.mlp_only_layers else "moe"}
        sliding = cfg.layer_types[i] == "sliding_attention"
        q = cap["q"]
        if "k" in cap:
            k = cap["k"]
            v = cap["v"].view(1, n, hk, dh).transpose(1, 2)
        else:
            k, v = shared[str(src)]
        if sliding:
            q, k = R.mod.apply_rotary_pos_emb(q, k, *pe)
        ref = {"q": q.transpose(1, 2).reshape(n, h * dh), "att": cap["att"].reshape(n, h * dh), "o": cap["o"].reshape(n, H)}
        if not only:
            ref.update(res_mid=cap["res_mid"].reshape(n, H), mo=cap["mo"].reshape(n, H), res_out=out.reshape(n, H))
        kk, vv = k.transpose(1, 2).reshape(n, hk * dh), v.transpose(1, 2).reshape(n, hk * dh)
        ref["k"], ref["v"] = kk, vv
        for name, tfname, typ, shape in (("q", "q", "bf16", (n, h * dh)), ("k", "k", "bf16", (n, hk * dh)),
                                         ("v", "v", "bf16", (n, hk * dh)), ("att", "att", "bf16", (n, h * dh)),
                                         ("o", "o", "bf16", (n, H)), ("res_mid", "res-mid", "f32", (n, H)),
                                         ("mo", "mo", "bf16", (n, H)), ("res_out", "res-out", "f32", (n, H))):
            got = read_tf(args.tf, tfname, i, typ, shape) if name in ref else None
            if got is None:
                if name in ref:  # this mode's tap is missing: a failure, not a pass
                    bad.append(f"layer {i} {name} tap missing")
                continue
            e[name] = stats(got, ref[name].cpu().numpy())
            if not sliding and name in ("k", "v"):  # what the reference attends: NVFP4 rows
                e[name + "_nvfp4"] = stats(got, R.mod.nvfp4_fake_quantize(ref[name].float()).double().cpu().numpy())
                e[name + "_nvfp4"]["equal_bits"] = float((got == R.mod.nvfp4_fake_quantize(ref[name].to(torch.bfloat16)).float().cpu().numpy()).mean())
        if "route" in cap:
            logits, scores, idx = cap["route"]
            pick = read_tf(args.tf, "pick", i, "i32", (n, cfg.num_experts_per_tok + 1))
            wts = read_tf(args.tf, "wts", i, "f32", (n, cfg.num_experts_per_tok + 1))
            if route_missing(pick, wts):
                bad.append(f"layer {i} route tap missing (pick {pick is None}, wts {wts is None})")
            if not route_missing(pick, wts):
                k6 = cfg.num_experts_per_tok
                rs = idx.cpu().numpy()
                same = np.array([set(pick[r, :k6]) == set(rs[r]) for r in range(n)])
                biased = (logits.float() + layer.mlp.gate.e_score_correction_bias).double()
                srt = biased.sort(-1, descending=True).values
                gap = (srt[:, k6 - 1] - srt[:, k6]).cpu().numpy()
                e["pick_mismatch"] = float(1 - same.mean())
                e["pick_mismatch_rows_gap_max"] = float(gap[~same].max()) if (~same).any() else 0.0
                order = np.argsort(rs, 1)
                ref_w = np.take_along_axis(scores.cpu().numpy(), order, 1)
                tf_w = np.take_along_axis(wts[:, :k6], np.argsort(pick[:, :k6], 1), 1)
                e["wts"] = stats(tf_w[same], ref_w[same])
                e["shared_slot"] = {"ids": sorted(set(pick[:, k6].tolist())), "weights": sorted(set(wts[:, k6].tolist()))}
        if "sel" in cap and n > cfg.index_topk + cfg.index_num_local_tokens + cfg.index_num_sink_tokens:
            top = read_tf(args.tf, "top", i, "i32", (n, cfg.index_topk))
            picked = read_tf(args.tf, "picked", i, "i32", (n,))
            if top is not None:
                sel = cap["sel"][0, 0].cpu().numpy()
                budget = cfg.index_topk + cfg.index_num_local_tokens + cfg.index_num_sink_tokens
                miss, rows_bad, checked = 0, 0, 0
                for r in range(budget, n):
                    want_set = set(np.nonzero(sel[r])[0].tolist())
                    want_set = {p for p in want_set if cfg.index_num_sink_tokens <= p <= r - cfg.index_num_local_tokens}
                    got_set = set((top[r, : picked[r]] + cfg.index_num_sink_tokens).tolist())  # picks count past the sinks
                    d = len(want_set ^ got_set)
                    miss += d
                    rows_bad += d > 0
                    checked += 1
                e["select_mismatch"] = rows_bad / max(checked, 1)
                e["select_symdiff_keys"] = miss
        for name, bound in TOLERANCE.items():
            if not sliding and name in ("k", "v"):  # indexed rows are judged against the reference's NVFP4 rows
                continue
            val = e.get(name)
            val = val["rel_l2"] if isinstance(val, dict) else val
            if base is not None:  # a plant's run: past twice the unplanted run's distance, or the bound
                b0 = base["layers"].get(str(i), {}).get(name)
                b0 = b0["rel_l2"] if isinstance(b0, dict) else b0
                bound = max(bound, 2 * b0) if b0 is not None else bound
            if breach(val, bound):
                bad.append(f"layer {i} {name} {val:.4g} > {bound}")
        report["layers"][str(i)] = e
        print(json.dumps({"layer": i, **{k: (round(v["rel_l2"], 6) if isinstance(v, dict) and "rel_l2" in v else v) for k, v in e.items()}}), flush=True)
        del layer
    report["fail"] = bad
    json.dump(report, open(args.out, "w"), indent=1)
    for b in bad:
        print("FAIL", b)
    print(("FAIL" if bad else "PASS") + f" kolibri11 oracle layers {want}: {len(bad)} stages past tolerance (plant {meta.get('plant')})")
    return 1 if bad else 0


def pool(args):
    """The reference's indexer, one query row at a time, on the engine's keys and queries; pool and lists compared."""
    import numpy as np
    torch, _, mod, Config, _, _ = load_reference(args.transformers)
    torch.set_grad_enabled(False)
    cfg = Config.from_pretrained(args.model)
    meta = json.load(open(os.path.join(args.tf, "meta.json")))
    n, first, h, kb, k, li = meta["n"], meta["first"], meta["heads"], meta["kb"], meta["topk"], meta["layer"]
    D, B, sink, local = cfg.head_dim, cfg.index_compression, cfg.index_num_sink_tokens, cfg.index_num_local_tokens
    raw = lambda name, dt: np.fromfile(os.path.join(args.tf, name + ".bin"), dt)
    bf16 = lambda name, shape: torch.from_numpy(raw(name, np.int16)).view(torch.bfloat16).view(*shape)
    keys, q, sums = bf16("keys", (n, D)), bf16("q", (n - first, h, D)), bf16("sums", (n // B, D))
    blocks, counts = raw("blocks", np.int32).reshape(n - first, kb), raw("counts", np.int32)
    top, picked = raw("top", np.int32).reshape(n - first, k), raw("picked", np.int32)
    ix = mod.Kolibri1_1Indexer(cfg, li)
    if not ix.is_pool_source:
        raise SystemExit(f"layer {li} is not in index_layers")
    seen = []  # the summaries the reference rounds: the first NVFP4 call of select_pool, during its ix call only
    quant = mod.nvfp4_fake_quantize

    def keep_first(t):
        out = quant(t)
        if not seen:
            seen.append(out)
        return out

    lo = max(first, cfg.index_pool_size)  # rows the reference pools, and rows the engine holds queries for
    rows = [int(x) for x in args.rows.split(",")] if args.rows else [16384, 16385, 16399, 16400, 16415, 16416, 16417,
                                                                       17000, 18000, 19000, n - 2, n - 1]
    rows = sorted({t for t in rows if lo <= t < n})
    if not rows:
        raise SystemExit(f"no row in [{lo}, {n}): the tap holds queries from {first} to {n - 1}, past {cfg.index_pool_size} keys")
    report, bad, worst = {"n": n, "layer": li, "rows": {}}, [], 0.0

    def tie(a, b, score):  # entries only one side has; each pair must tie within 1e-5 relative in the reference's fp32
        a, b = sorted(a - b), sorted(b - a)
        if len(a) != len(b):
            return len(a) + len(b), float("inf")
        g = max((abs(score[x] - score[y]) / (abs(score[x]) + abs(score[y]) + 1e-30) for x, y in zip(a, b)), default=0.0)
        return len(a), float(g)

    for t in rows:
        r = t - first
        seen.clear()
        mask = (torch.arange(n) <= t).view(1, 1, 1, n)
        mod.nvfp4_fake_quantize = keep_first
        try:
            sel, ref_pool = ix(q[r].view(1, h, 1, D), keys.view(1, 1, n, D), mask)
        finally:
            mod.nvfp4_fake_quantize = quant
        nb = (t + 1) // B
        summ = seen[0].float()
        # bit patterns, so that +0 and -0 summaries differ as they do in the engine's bf16 storage
        summ_bits = summ[:nb].to(torch.bfloat16).view(torch.int16)
        sums_differ = int((summ_bits != sums[:nb].view(torch.int16)).any(-1).sum())
        rq = mod.nvfp4_fake_quantize(q[r, : ix.num_heads].view(ix.num_heads, 1, D)).float()
        bscore = ix.score(rq, summ)[0].tolist()
        kscore = ix.score(rq, mod.nvfp4_fake_quantize(keys).float())[0].tolist()
        want_b = set(np.nonzero(ref_pool[0, 0, ::B].numpy())[0].tolist())
        open_won = nb in want_b
        # the engine's lists are checked for range, uniqueness and membership before any score compares them
        got_b_list = blocks[r, : counts[r]].tolist()
        got_b = set(got_b_list)
        legal_b = len(got_b_list) == len(got_b) and all(0 <= b < nb for b in got_b)
        got_k_list = (top[r, : picked[r]] + sink).tolist()
        got_k = set(got_k_list)
        legal_k = (len(got_k_list) == len(got_k) and all(sink <= p <= t - local and p // B in got_b for p in got_k))
        want_k = {p for p in np.nonzero(sel[0, 0, 0].numpy())[0].tolist() if sink <= p <= t - local}
        bs, bg = tie(got_b, want_b - {nb}, bscore) if legal_b else (len(got_b ^ want_b), float("inf"))
        ks, kg = tie(got_k, want_k, kscore) if legal_k else (len(got_k ^ want_k), float("inf"))
        e = {"legal_blocks": legal_b, "legal_picks": legal_k, "blocks": len(got_b), "ref_blocks": len(want_b), "block_swaps": bs,
             "block_tie_gap": bg, "open_block_won": open_won,
             "picks": len(got_k), "ref_picks": len(want_k), "pick_swaps": ks, "pick_tie_gap": kg, "sums_differ": sums_differ}
        report["rows"][t] = e
        worst = max(worst, bg, kg)
        if not (legal_b and legal_k) or bg > 1e-5 or kg > 1e-5 or open_won or len(got_b) != kb or sums_differ:
            bad.append(t)
        print(json.dumps({"row": t, **e}), flush=True)
    report["fail_rows"] = bad
    json.dump(report, open(args.out, "w"), indent=1)
    print(("FAIL" if bad else "PASS") + f" kolibri11 oracle pool layer {li}: {len(rows)} rows past {cfg.index_pool_size} keys,"
          f" summaries, {kb} blocks and {k} picks a row against the reference, worst tie gap {worst:.3g}, rows off {bad}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transformers", required=True, help="the reference tree's src dir (its transformers package)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu")
    sub = ap.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("free")
    f.add_argument("--ids", required=True)
    f.add_argument("--n", type=int, required=True)
    f.add_argument("--tf", action="append", default=[], help="NAME=DIR of a kolibri-audit-taps dump")
    f.add_argument("--variants", default="fp32-qat,fp32-noqat,bf16-qat")
    f.add_argument("--dump", help="keep the first variant's detail-layer inputs here (res-in-L.bin), for injection")
    f.add_argument("--out", required=True)
    f.add_argument("--stop", type=int, default=0, help="stop after this many layers (a smoke run, no logits)")
    l = sub.add_parser("layers")
    l.add_argument("--inputs", required=True, help="dir with res-in-L.bin: a TF dump (its own inputs) or a free --dump")
    l.add_argument("--tf", required=True)
    l.add_argument("--layers", default=",".join(map(str, DETAIL)))
    l.add_argument("--out", required=True)
    l.add_argument("--baseline", help="an unplanted run's --out: a stage fails past twice its distance there")
    l.add_argument("--attention-only", action="store_true", help="each layer's attention alone (no MLP stages)")
    l.add_argument("--noqat", action="store_true", help="the reference with nvfp4_fake_quantize as the identity")
    o = sub.add_parser("pool")
    o.add_argument("--tf", required=True, help="the dir `tf-cuda-test kolibri11-long pool MODEL IDS N DIR` wrote")
    o.add_argument("--rows", help="positions past index_pool_size, comma separated (default: twelve from 16,384)")
    o.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    print(json.dumps({"torch": torch.__version__, "python": sys.version.split()[0], "mode": args.mode}), flush=True)
    sys.exit({"free": free, "layers": layers, "pool": pool}[args.mode](args))


if __name__ == "__main__":
    main()
