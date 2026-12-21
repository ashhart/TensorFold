//! ModelOpt NVFP4 / W4A16_NVFP4 weight loader for Muse Glimmer 1.5 (GPU-packed via cuda.modelopt.Packer).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");

const Weight = cuda.qmmf.Weight;
const Buffer = cuda.DeviceBuffer;

/// Embedding table kept on device: either W4A16_NVFP4 (~0.75 GiB) or BF16 (~2.50 GiB for mixed checkpoints).
pub const Nvfp4Embed = struct {
    codes: u64 = 0, // [vocab, hidden/2] u8 (NVFP4)
    scales: u64 = 0, // [vocab, hidden/16] f8_e4m3 (NVFP4)
    global: f32 = 1.0,
    bf16: u64 = 0, // [vocab, hidden] bf16 (non-zero when embed_tokens is BF16)
};

pub const Layer = struct {
    input_norm: u64, // fp32 [H] pre-shifted by +1.0
    post_attn_norm: u64, // fp32 [H] pre-shifted by +1.0
    pre_ffn_norm: u64, // fp32 [H] pre-shifted by +1.0
    post_ffn_norm: u64, // fp32 [H] pre-shifted by +1.0
    q: Weight,
    k: Weight,
    v: Weight,
    gate: Weight,
    o: Weight,
    mlp_gate: Weight,
    mlp_up: Weight,
    mlp_down: Weight,
    mlp_gate_act: f32,
    mlp_up_act: f32,
    mlp_down_act: f32,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    cfg: cfg.Config,
    buffers: std.ArrayList(Buffer) = .empty,
    embed: Nvfp4Embed = .{},
    norm: u64 = 0, // fp32 [H] raw (NOT +1.0)
    head: Weight = undefined,
    layers: []Layer = &.{},
    mlp_mma4: bool = false, // true when mlp_gate/up/down codes are pre-swizzled in-place to native mma_fp4 B layout
    attn_mma4: bool = false, // true when q/k/v/gate/o codes are pre-swizzled in-place for dynamic W4A4 prefill

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
    }

    fn alloc(w: *Weights, d: *const cuda.Driver, bytes: usize) !Buffer {
        const b = try Buffer.alloc(d, @max(bytes, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        return b;
    }
};

fn readScalarF32(t: core.safetensors.Tensor) !f32 {
    if (t.dtype != .f32 or t.bytes.len < 4) return error.BadNvfp4;
    return std.mem.bytesToValue(f32, t.bytes[0..4]);
}

/// Read an NVFP4 / W4A16_NVFP4 module (weight, weight_scale, weight_scale_2; optional input_scale).
pub const RawNvfp4 = struct {
    n: usize,
    k: usize,
    codes: []const u8,
    scales: []const u8,
    global: f32,
    act: f32 = 0.0,
};

pub fn readNvfp4OptAct(ck: *core.Checkpoint, module: []const u8, read_act: bool) !RawNvfp4 {
    var b0: [256]u8 = undefined;
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    var b3: [256]u8 = undefined;
    const w = try ck.get(try std.fmt.bufPrint(&b0, "{s}.weight", .{module}));
    const s = try ck.get(try std.fmt.bufPrint(&b1, "{s}.weight_scale", .{module}));
    const g = try ck.get(try std.fmt.bufPrint(&b2, "{s}.weight_scale_2", .{module}));
    if (w.dtype != .u8 or w.rank != 2 or s.dtype != .f8_e4m3 or s.rank != 2) return error.BadNvfp4;
    const n = w.shape[0];
    const k = 2 * w.shape[1];
    if (k % 16 != 0 or s.shape[0] != n or s.shape[1] * 16 != k) return error.BadNvfp4;
    const act: f32 = if (read_act) (if (ck.get(try std.fmt.bufPrint(&b3, "{s}.input_scale", .{module}))) |t|
        try readScalarF32(t)
    else |_|
        0.0) else 0.0;
    return .{
        .n = n,
        .k = k,
        .codes = w.bytes,
        .scales = s.bytes,
        .global = try readScalarF32(g),
        .act = act,
    };
}

pub fn readNvfp4(ck: *core.Checkpoint, module: []const u8) !RawNvfp4 {
    return readNvfp4OptAct(ck, module, false);
}

/// Estimate device weight bytes for the text decoder (supports pure NVFP4 and mixed FP8-attn / BF16-embed+head checkpoints).
pub fn weightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const c = try cfg.read(a, io, dir);
    const pad = cuda.nvfp4.padded;
    const h = c.hidden;
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const mid = c.intermediate;
    const fp4Bytes = struct {
        fn f(n: usize, k: usize) u64 {
            const np = pad(n);
            return @as(u64, np) * (k / 2) + @as(u64, np) * (k / 16);
        }
    }.f;
    const fp8Bytes = struct {
        fn f(n: usize, k: usize) u64 {
            return @as(u64, pad(n)) * k;
        }
    }.f;
    const bf16Bytes = struct {
        fn f(n: usize, k: usize) u64 {
            return @as(u64, pad(n)) * k * 2;
        }
    }.f;

    var embed_bf16 = false;
    var head_bf16 = false;
    var attn_fp8 = false;
    if (core.Checkpoint.openModel(a, io, dir)) |*ck_ptr| {
        var ck = ck_ptr.*;
        defer ck.close();
        const prefix: []const u8 = if (ck.get("model.language_model.norm.weight")) |_| "model.language_model" else |_| "model";
        var nb: [256]u8 = undefined;
        if (ck.get(std.fmt.bufPrint(&nb, "{s}.embed_tokens.weight", .{prefix}) catch "")) |t| {
            embed_bf16 = (t.dtype == .bf16);
        } else |_| {}
        if (ck.get("lm_head.weight")) |t| {
            head_bf16 = (t.dtype == .bf16);
        } else |_| {}
        if (ck.get(std.fmt.bufPrint(&nb, "{s}.layers.0.self_attn.q_proj.weight", .{prefix}) catch "")) |t| {
            attn_fp8 = (t.dtype == .f8_e4m3);
        } else |_| {}
    } else |_| {}

    var total: u64 = 0;
    total += if (embed_bf16) (@as(u64, c.vocab) * h * 2) else (@as(u64, c.vocab) * (h / 2) + @as(u64, c.vocab) * (h / 16));
    total += if (head_bf16) bf16Bytes(c.vocab, h) else fp4Bytes(c.vocab, h);
    total += @as(u64, h) * 4;
    const attn_layer: u64 = if (attn_fp8)
        (fp8Bytes(qw, h) + fp8Bytes(kvw, h) + fp8Bytes(kvw, h) + fp8Bytes(qw, h) + fp8Bytes(h, qw))
    else
        (fp4Bytes(qw, h) + fp4Bytes(kvw, h) + fp4Bytes(kvw, h) + fp4Bytes(qw, h) + fp4Bytes(h, qw));
    const mlp_layer: u64 = fp4Bytes(mid, h) + fp4Bytes(mid, h) + fp4Bytes(h, mid);
    total += @as(u64, c.layers) * (4 * @as(u64, h) * 4 + attn_layer + mlp_layer);
    return total;
}

fn uploadNorm(w: *Weights, d: *const cuda.Driver, ck: *core.Checkpoint, name: []const u8, hidden: usize, add_one: bool) !u64 {
    const t = try ck.get(name);
    if (t.dtype != .bf16 or t.rank != 1 or t.shape[0] != hidden) return error.UnexpectedTensor;
    const tmp = try w.gpa.alloc(f32, hidden);
    defer w.gpa.free(tmp);
    const bias: f32 = if (add_one) 1.0 else 0.0;
    for (tmp, 0..) |*dst, i| {
        const bits = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
        const f: f32 = @bitCast(@as(u32, bits) << 16);
        dst.* = f + bias;
    }
    const buf = try w.alloc(d, hidden * 4);
    try buf.upload(0, std.mem.sliceAsBytes(tmp));
    return buf.ptr;
}

fn uploadNvfp4Linear(
    w: *Weights,
    d: *const cuda.Driver,
    s: cuda.Stream,
    packer: *const cuda.modelopt.Packer,
    stage_c: Buffer,
    stage_s: Buffer,
    ck: *core.Checkpoint,
    module: []const u8,
    want_n: usize,
    want_k: usize,
    read_act: bool,
) !Weight {
    const raw = try readNvfp4OptAct(ck, module, read_act);
    if (raw.n != want_n or raw.k != want_k) return error.UnexpectedTensor;
    const np = cuda.nvfp4.padded(raw.n);
    const words_bytes = np / 64 * (raw.k / 64) * 512 * 4;
    const scales_bytes = np * (raw.k / 16);
    const dst_words = try w.alloc(d, words_bytes);
    const dst_scales = try w.alloc(d, scales_bytes);

    try stage_c.upload(0, raw.codes);
    try stage_s.upload(0, raw.scales);
    try packer.fp4Lane(s, stage_c.ptr, stage_s.ptr, dst_words.ptr, dst_scales.ptr, raw.n, raw.k);
    try s.synchronize();
    var out = cuda.nvfp4.weight(dst_words.ptr, dst_scales.ptr, raw.global, raw.n, raw.k);
    out.act = raw.act;
    return out;
}

/// Upload a linear projection in NVFP4 (.u8), static per-tensor FP8 (.f8_e4m3), or BF16 (.bf16).
fn uploadLinear(
    w: *Weights,
    d: *const cuda.Driver,
    s: cuda.Stream,
    packer: *const cuda.modelopt.Packer,
    stage_c: Buffer,
    stage_s: Buffer,
    ck: *core.Checkpoint,
    module: []const u8,
    want_n: usize,
    want_k: usize,
    read_act: bool,
) !Weight {
    var b0: [256]u8 = undefined;
    var b1: [256]u8 = undefined;
    const wt = try ck.get(try std.fmt.bufPrint(&b0, "{s}.weight", .{module}));
    if (wt.dtype == .u8) {
        return uploadNvfp4Linear(w, d, s, packer, stage_c, stage_s, ck, module, want_n, want_k, read_act);
    } else if (wt.dtype == .f8_e4m3) {
        if (wt.rank != 2 or wt.shape[0] != want_n or wt.shape[1] != want_k) return error.UnexpectedTensor;
        const sc_t = try ck.get(try std.fmt.bufPrint(&b1, "{s}.weight_scale", .{module}));
        const scale = try readScalarF32(sc_t);
        const np = cuda.nvfp4.padded(want_n);
        const dst = try w.alloc(d, np * want_k);
        if (wt.bytes.len <= stage_c.len) {
            try stage_c.upload(0, wt.bytes);
            try packer.fp8Lane(s, stage_c.ptr, dst.ptr, want_n, want_k);
        } else {
            var tmp = try Buffer.alloc(d, wt.bytes.len);
            defer tmp.free();
            try tmp.upload(0, wt.bytes);
            try packer.fp8Lane(s, tmp.ptr, dst.ptr, want_n, want_k);
        }
        try s.synchronize();
        return cuda.modelopt.fp8Weight(dst.ptr, scale, want_n, want_k);
    } else if (wt.dtype == .bf16) {
        if (wt.rank != 2 or wt.shape[0] != want_n or wt.shape[1] != want_k) return error.UnexpectedTensor;
        const np = cuda.nvfp4.padded(want_n);
        const dst = try w.alloc(d, np * want_k * 2);
        if (wt.bytes.len <= stage_c.len) {
            try stage_c.upload(0, wt.bytes);
            try packer.bf16Lane(s, stage_c.ptr, dst.ptr, want_n, want_k);
        } else {
            var tmp = try Buffer.alloc(d, wt.bytes.len);
            defer tmp.free();
            try tmp.upload(0, wt.bytes);
            try packer.bf16Lane(s, tmp.ptr, dst.ptr, want_n, want_k);
        }
        try s.synchronize();
        return cuda.modelopt.bf16Weight(dst.ptr, want_n, want_k);
    }
    return error.UnexpectedTensor;
}

pub fn load(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8) !Weights {
    const c = try cfg.read(a, io, dir);
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();

    // Detect tensor prefix (vendor multimodal checkpoint uses "model.language_model.", text-only uses "model.").
    const prefix: []const u8 = if (ck.get("model.language_model.norm.weight")) |_|
        "model.language_model"
    else |_|
        "model";

    var packer = try cuda.modelopt.Packer.load(d);
    defer packer.unload();

    // Staging buffers sized for NVFP4/FP8 linears (BF16 lm_head uses a short-lived temp buffer).
    const max_c_bytes = @max(c.vocab * (c.hidden / 2), c.intermediate * (c.hidden / 2));
    const max_s_bytes = @max(c.vocab * (c.hidden / 16), c.intermediate * (c.hidden / 16));
    var stage_c = try Buffer.alloc(d, max_c_bytes);
    defer stage_c.free();
    var stage_s = try Buffer.alloc(d, max_s_bytes);
    defer stage_s.free();

    var w: Weights = .{ .gpa = a, .cfg = c };
    errdefer w.deinit();

    var nb: [256]u8 = undefined;
    // 1. embed_tokens (W4A16_NVFP4 or BF16) on GPU
    {
        const em_w = try ck.get(try std.fmt.bufPrint(&nb, "{s}.embed_tokens.weight", .{prefix}));
        if (em_w.dtype == .bf16) {
            if (em_w.rank != 2 or em_w.shape[0] != c.vocab or em_w.shape[1] != c.hidden) return error.UnexpectedTensor;
            const bb = try w.alloc(d, em_w.bytes.len);
            try bb.upload(0, em_w.bytes);
            w.embed = .{ .bf16 = bb.ptr };
        } else {
            const raw = try readNvfp4(&ck, try std.fmt.bufPrint(&nb, "{s}.embed_tokens", .{prefix}));
            if (raw.n != c.vocab or raw.k != c.hidden) return error.UnexpectedTensor;
            const bc = try w.alloc(d, raw.codes.len);
            const bs = try w.alloc(d, raw.scales.len);
            try bc.upload(0, raw.codes);
            try bs.upload(0, raw.scales);
            w.embed = .{ .codes = bc.ptr, .scales = bs.ptr, .global = raw.global };
        }
    }

    // 2. Final norm (standard RMSNorm, NOT +1.0)
    w.norm = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&nb, "{s}.norm.weight", .{prefix}), c.hidden, false);

    // 3. Untied lm_head (W4A16_NVFP4 or BF16)
    w.head = try uploadLinear(&w, d, s, &packer, stage_c, stage_s, &ck, "lm_head", c.vocab, c.hidden, false);

    // 4. 52 Decoder layers (NVFP4 or mixed FP8-attn + NVFP4-MLP)
    w.layers = try a.alloc(Layer, c.layers);
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    for (w.layers, 0..) |*L, i| {
        const q_w = try uploadLinear(&w, d, s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.self_attn.q_proj", .{ prefix, i }), qw, c.hidden, false);
        const q_sk = cuda.qmmf.slices(q_w);
        const k_raw = try uploadLinear(&w, d, s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.self_attn.k_proj", .{ prefix, i }), kvw, c.hidden, false);
        const v_raw = try uploadLinear(&w, d, s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.self_attn.v_proj", .{ prefix, i }), kvw, c.hidden, false);
        const gate_w = try uploadLinear(&w, d, s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.self_attn.gate_proj", .{ prefix, i }), qw, c.hidden, false);
        const mg_w = try uploadLinear(&w, d, s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.gate_proj", .{ prefix, i }), c.intermediate, c.hidden, true);
        const mu_w = try uploadLinear(&w, d, s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.up_proj", .{ prefix, i }), c.intermediate, c.hidden, true);
        const md_w = try uploadLinear(&w, d, s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.down_proj", .{ prefix, i }), c.hidden, c.intermediate, true);
        L.* = .{
            .input_norm = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.input_layernorm.weight", .{ prefix, i }), c.hidden, true),
            .post_attn_norm = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.post_attention_layernorm.weight", .{ prefix, i }), c.hidden, true),
            .pre_ffn_norm = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.pre_feedforward_layernorm.weight", .{ prefix, i }), c.hidden, true),
            .post_ffn_norm = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.post_feedforward_layernorm.weight", .{ prefix, i }), c.hidden, true),
            .q = q_w,
            .k = cuda.qmmf.pinned(k_raw, q_sk) catch k_raw,
            .v = cuda.qmmf.pinned(v_raw, q_sk) catch v_raw,
            .gate = gate_w,
            .o = try uploadLinear(&w, d, s, &packer, stage_c, stage_s, &ck, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.self_attn.o_proj", .{ prefix, i }), c.hidden, qw, false),
            .mlp_gate = mg_w,
            .mlp_up = mu_w,
            .mlp_down = md_w,
            .mlp_gate_act = mg_w.act,
            .mlp_up_act = mu_w.act,
            .mlp_down_act = md_w.act,
        };
    }

    // Convert MLP weights (gate, up, down) in-place from qmmf to native sm_121a mma_fp4 B layout (0 extra RAM, +30% FP4 SwiGLU prefill!).
    var want_fast_decode = true;
    if (std.c.getenv("TF_MG_FAST_DECODE")) |v| {
        const sv = std.mem.span(v);
        want_fast_decode = !(std.mem.eql(u8, sv, "0") or std.mem.eql(u8, sv, "false"));
    }
    const cap = d.currentCapability() catch 0;
    var all_fp4_ffn = want_fast_decode and (cap == 120 or cap == 121) and c.hidden % 128 == 0 and c.intermediate % 128 == 0 and cuda.kernels.available;
    for (w.layers) |L| {
        if (!(L.mlp_gate.mode == .fp4 and L.mlp_up.mode == .fp4 and L.mlp_down.mode == .fp4 and
            L.mlp_gate_act > 0.0 and L.mlp_up_act > 0.0 and L.mlp_down_act > 0.0 and L.mlp_gate_act == L.mlp_up_act))
        {
            all_fp4_ffn = false;
            break;
        }
    }
    if (all_fp4_ffn) {
        var mod = try cuda.Module.load(d, cuda.kernels.muse_glimmer);
        defer mod.unload();
        const conv_fn = try mod.function("tf_mg_qmmf_to_mma4_inplace");
        for (w.layers) |L| {
            for ([_]Weight{ L.mlp_gate, L.mlp_up, L.mlp_down }) |mw| {
                const n_warps: i64 = @intCast((@as(usize, mw.npad) / 64) * (@as(usize, mw.k) / 64) * 8);
                const blocks: u32 = @intCast(@divTrunc(n_warps + 7, 8));
                var args: cuda.Args = .{};
                args.add(mw.codes);
                args.add(n_warps);
                try cuda.launch.launch(conv_fn, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &args);
            }
        }
        try s.synchronize();
        w.mlp_mma4 = true;
    }

    var want_prefill_attn_fp4 = true;
    if (std.c.getenv("TF_MG_PREFILL_ATTN_FP4")) |v| {
        const sv = std.mem.span(v);
        want_prefill_attn_fp4 = !(std.mem.eql(u8, sv, "0") or std.mem.eql(u8, sv, "false"));
    }
    var all_fp4_attn = want_prefill_attn_fp4 and want_fast_decode and (cap == 120 or cap == 121) and c.hidden % 128 == 0 and c.qWidth() % 128 == 0 and cuda.kernels.available;
    for (w.layers) |L| {
        if (!(L.q.mode == .fp4 and L.k.mode == .fp4 and L.v.mode == .fp4 and L.gate.mode == .fp4 and L.o.mode == .fp4)) {
            all_fp4_attn = false;
            break;
        }
    }
    if (all_fp4_attn) {
        var mod = try cuda.Module.load(d, cuda.kernels.muse_glimmer);
        defer mod.unload();
        const conv_fn = try mod.function("tf_mg_qmmf_to_mma4_inplace");
        for (w.layers) |L| {
            for ([_]Weight{ L.q, L.k, L.v, L.gate, L.o }) |aw| {
                const n_warps: i64 = @intCast((@as(usize, aw.npad) / 64) * (@as(usize, aw.k) / 64) * 8);
                const blocks: u32 = @intCast(@divTrunc(n_warps + 7, 8));
                var args: cuda.Args = .{};
                args.add(aw.codes);
                args.add(n_warps);
                try cuda.launch.launch(conv_fn, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &args);
            }
        }
        try s.synchronize();
        w.attn_mma4 = true;
    }

    std.log.info("muse_glimmer: loaded {d} layers (H={d}, I={d}, {d}Q/{d}KV, V={d}, embed={s}, head={s}, attn={s}, mlp={s}, mlp_mma4={}, attn_mma4={})", .{
        c.layers, c.hidden, c.intermediate, c.heads, c.kv_heads, c.vocab,
        if (w.embed.bf16 != 0) "bf16" else "nvfp4",
        @tagName(w.head.mode),
        if (w.layers.len > 0) @tagName(w.layers[0].q.mode) else "none",
        if (w.layers.len > 0) @tagName(w.layers[0].mlp_gate.mode) else "none",
        w.mlp_mma4,
        w.attn_mma4,
    });
    return w;
}
