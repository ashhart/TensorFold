//! Bit-exact host CPU forward pass for standard dense GQA GGUF models (Llama, Mistral, Qwen2, Qwen3).
const std = @import("std");
const gguf = @import("gguf.zig");
const admit = gguf.admit;
const loader = gguf.loader;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Pre-resolved per-layer tensor pointers and dense f32 norm/bias vectors for zero-lookup steps.
pub const Layer = struct {
    attn_norm: []f32,
    ffn_norm: []f32,
    wq: *const loader.Weight,
    wk: *const loader.Weight,
    wv: *const loader.Weight,
    wo: *const loader.Weight,
    bq: ?[]f32 = null,
    bk: ?[]f32 = null,
    bv: ?[]f32 = null,
    bo: ?[]f32 = null,
    q_norm: ?[]f32 = null,
    k_norm: ?[]f32 = null,
    w_gate: *const loader.Weight,
    w_up: *const loader.Weight,
    w_down: *const loader.Weight,
};

/// Loaded host GGUF model owning the mapped file, repacked affine weights and decoded 1D vectors.
pub const Model = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    io: std.Io,
    file: gguf.File,
    loaded: loader.Loaded,
    layers: []Layer,
    output_norm: []f32,
    lm_head: *const loader.Weight,
    neox_rope: bool,

    /// Opens, validates and prepares a dense GQA GGUF model on disk.
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8, pa: Allocator, problem: *[]const u8) !*Model {
        var unsupported: gguf.FileUnsupported = .{};
        var file = gguf.File.openDiagnosed(gpa, io, path, .{}, &unsupported) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = try admit.describeParseError(pa, err, unsupported.toBorrowed(), path);
            return error.Refused;
        };
        errdefer file.close(io);

        var loaded = try loader.Loaded.loadFromDocument(gpa, &file.document, pa, problem);
        errdefer loaded.deinit();

        const cfg = loaded.admitted;
        if (!cfg.architecture.isStandardDense()) {
            problem.* = try std.fmt.allocPrint(pa, "GGUF CPU engine serves standard dense GQA families (llama, mistral, qwen2, qwen3); '{s}' requires a specialized backend", .{cfg.gguf_architecture});
            return error.Refused;
        }

        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const output_norm = try readVec(a, loaded.get("model.norm.weight") orelse return error.Refused, cfg.hidden);
        const lm_head = loaded.lmHead() orelse return error.Refused;
        const layers = try a.alloc(Layer, cfg.layers);
        var name_buf: [128]u8 = undefined;
        const q_dim: usize = @as(usize, cfg.heads) * cfg.head_dim;
        const kv_dim: usize = @as(usize, cfg.kv_heads) * cfg.head_dim;

        for (0..cfg.layers) |l| {
            layers[l] = .{
                .attn_norm = try readVec(a, need(&loaded, &name_buf, l, "input_layernorm.weight") orelse return error.Refused, cfg.hidden),
                .ffn_norm = try readVec(a, need(&loaded, &name_buf, l, "post_attention_layernorm.weight") orelse return error.Refused, cfg.hidden),
                .wq = need(&loaded, &name_buf, l, "self_attn.q_proj.weight") orelse return error.Refused,
                .wk = need(&loaded, &name_buf, l, "self_attn.k_proj.weight") orelse return error.Refused,
                .wv = need(&loaded, &name_buf, l, "self_attn.v_proj.weight") orelse return error.Refused,
                .wo = need(&loaded, &name_buf, l, "self_attn.o_proj.weight") orelse return error.Refused,
                .bq = try optVec(a, need(&loaded, &name_buf, l, "self_attn.q_proj.bias"), q_dim),
                .bk = try optVec(a, need(&loaded, &name_buf, l, "self_attn.k_proj.bias"), kv_dim),
                .bv = try optVec(a, need(&loaded, &name_buf, l, "self_attn.v_proj.bias"), kv_dim),
                .bo = try optVec(a, need(&loaded, &name_buf, l, "self_attn.o_proj.bias"), cfg.hidden),
                .q_norm = try optVec(a, need(&loaded, &name_buf, l, "self_attn.q_norm.weight"), cfg.head_dim),
                .k_norm = try optVec(a, need(&loaded, &name_buf, l, "self_attn.k_norm.weight"), cfg.head_dim),
                .w_gate = need(&loaded, &name_buf, l, "mlp.gate_proj.weight") orelse return error.Refused,
                .w_up = need(&loaded, &name_buf, l, "mlp.up_proj.weight") orelse return error.Refused,
                .w_down = need(&loaded, &name_buf, l, "mlp.down_proj.weight") orelse return error.Refused,
            };
        }

        m.* = .{
            .gpa = gpa,
            .arena = arena,
            .io = io,
            .file = file,
            .loaded = loaded,
            .layers = layers,
            .output_norm = output_norm,
            .lm_head = lm_head,
            .neox_rope = cfg.architecture == .qwen2 or cfg.architecture == .qwen3,
        };
        return m;
    }

    pub fn deinit(m: *Model) void {
        const gpa = m.gpa;
        const io = m.io;
        m.arena.deinit();
        m.loaded.deinit();
        m.file.close(io);
        gpa.destroy(m);
    }

    pub fn info(m: *const Model) admit.Admitted {
        return m.loaded.admitted;
    }

    /// SHA-256 over the full mapped GGUF checkpoint file on disk.
    pub fn modelDigest(m: *const Model) [32]u8 {
        var digest: [32]u8 = undefined;
        Sha256.hash(m.file.map.memory, &digest, .{});
        return digest;
    }

    /// SHA-256 binding the host CPU FP32/FP64 forward contract and model geometry.
    pub fn contractDigest(m: *const Model) [32]u8 {
        const cfg = m.info();
        var h = Sha256.init(.{});
        h.update("tensorfold-cpu-gguf-fp32-contract-v1\n");
        h.update(cfg.gguf_architecture);
        h.update("\x00");
        var u32_buf: [4]u8 = undefined;
        for ([_]u32{
            cfg.layers,
            cfg.hidden,
            cfg.intermediate,
            cfg.heads,
            cfg.kv_heads,
            cfg.head_dim,
            cfg.rope_dims,
            cfg.vocab_size,
            cfg.embedding_rows,
            @bitCast(cfg.rms_norm_eps),
            @intFromBool(m.neox_rope),
        }) |v| {
            std.mem.writeInt(u32, &u32_buf, v, .little);
            h.update(&u32_buf);
        }
        var u64_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &u64_buf, @bitCast(cfg.rope_freq_base), .little);
        h.update(&u64_buf);
        var digest: [32]u8 = undefined;
        h.final(&digest);
        return digest;
    }
};

fn need(loaded: *const loader.Loaded, buf: []u8, layer: usize, suffix: []const u8) ?*const loader.Weight {
    const key = std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ layer, suffix }) catch return null;
    return loaded.get(key);
}

fn readVec(a: Allocator, w: *const loader.Weight, len: usize) ![]f32 {
    const out = try a.alloc(f32, len);
    try w.readVector(out);
    return out;
}

fn optVec(a: Allocator, w: ?*const loader.Weight, len: usize) !?[]f32 {
    const weight = w orelse return null;
    return try readVec(a, weight, len);
}

/// Per-stream exact FP32 KV cache and last-step logit buffer.
pub const KvCache = struct {
    gpa: Allocator,
    layers: usize,
    kv_dim: usize,
    capacity: usize,
    len: usize = 0,
    k: []f32,
    v: []f32,
    logits: []f32,

    pub fn init(gpa: Allocator, info: admit.Admitted, capacity: usize) !KvCache {
        const kv_dim: usize = @as(usize, info.kv_heads) * info.head_dim;
        const total = std.math.mul(usize, std.math.mul(usize, info.layers, capacity) catch return error.OutOfMemory, kv_dim) catch return error.OutOfMemory;
        const k = try gpa.alloc(f32, total);
        errdefer gpa.free(k);
        const v = try gpa.alloc(f32, total);
        errdefer gpa.free(v);
        const logits = try gpa.alloc(f32, info.embedding_rows);
        errdefer gpa.free(logits);
        return .{ .gpa = gpa, .layers = info.layers, .kv_dim = kv_dim, .capacity = capacity, .k = k, .v = v, .logits = logits };
    }

    pub fn deinit(c: *KvCache) void {
        c.gpa.free(c.logits);
        c.gpa.free(c.v);
        c.gpa.free(c.k);
        c.* = undefined;
    }

    pub fn slot(c: *const KvCache, layer: usize, pos: usize) usize {
        return (layer * c.capacity + pos) * c.kv_dim;
    }
};

/// Reusable single-thread scratch buffers for one forward step.
pub const Scratch = struct {
    gpa: Allocator,
    x: []f32,
    xn: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn: []f32,
    o: []f32,
    gate: []f32,
    up: []f32,
    scores: []f64,

    pub fn init(gpa: Allocator, info: admit.Admitted, max_seq: usize) !Scratch {
        const q_dim: usize = @as(usize, info.heads) * info.head_dim;
        const kv_dim: usize = @as(usize, info.kv_heads) * info.head_dim;
        const x = try gpa.alloc(f32, info.hidden);
        errdefer gpa.free(x);
        const xn = try gpa.alloc(f32, info.hidden);
        errdefer gpa.free(xn);
        const q = try gpa.alloc(f32, q_dim);
        errdefer gpa.free(q);
        const k = try gpa.alloc(f32, kv_dim);
        errdefer gpa.free(k);
        const v = try gpa.alloc(f32, kv_dim);
        errdefer gpa.free(v);
        const attn = try gpa.alloc(f32, q_dim);
        errdefer gpa.free(attn);
        const o = try gpa.alloc(f32, info.hidden);
        errdefer gpa.free(o);
        const gate = try gpa.alloc(f32, info.intermediate);
        errdefer gpa.free(gate);
        const up = try gpa.alloc(f32, info.intermediate);
        errdefer gpa.free(up);
        const scores = try gpa.alloc(f64, max_seq);
        errdefer gpa.free(scores);
        return .{ .gpa = gpa, .x = x, .xn = xn, .q = q, .k = k, .v = v, .attn = attn, .o = o, .gate = gate, .up = up, .scores = scores };
    }

    pub fn deinit(s: *Scratch) void {
        s.gpa.free(s.scores);
        s.gpa.free(s.up);
        s.gpa.free(s.gate);
        s.gpa.free(s.o);
        s.gpa.free(s.attn);
        s.gpa.free(s.v);
        s.gpa.free(s.k);
        s.gpa.free(s.q);
        s.gpa.free(s.xn);
        s.gpa.free(s.x);
        s.* = undefined;
    }
};

fn rmsNorm(x: []const f32, weight: []const f32, eps: f32, out: []f32) void {
    var sum_sq: f64 = 0.0;
    for (x) |val| {
        const d: f64 = val;
        sum_sq += d * d;
    }
    const inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (x, weight, out) |val, w, *dst| {
        dst.* = @floatCast(@as(f64, val) * inv * @as(f64, w));
    }
}

fn addBias(dst: []f32, bias: ?[]const f32) void {
    const b = bias orelse return;
    for (dst, b) |*d, bv| d.* = @floatCast(@as(f64, d.*) + @as(f64, bv));
}

fn applyRope(vec: []f32, n_heads: usize, head_dim: usize, rope_dims: usize, pos: usize, base: f64, neox: bool) void {
    const half = rope_dims / 2;
    const pos_f: f64 = @floatFromInt(pos);
    const dim_f: f64 = @floatFromInt(rope_dims);
    for (0..n_heads) |h| {
        const head = vec[h * head_dim ..][0..head_dim];
        for (0..half) |i| {
            const exp_arg = -2.0 * @as(f64, @floatFromInt(i)) / dim_f;
            const theta = pos_f * std.math.pow(f64, base, exp_arg);
            const c = @cos(theta);
            const s = @sin(theta);
            const idx0 = if (neox) i else 2 * i;
            const idx1 = if (neox) i + half else 2 * i + 1;
            const x0: f64 = head[idx0];
            const x1: f64 = head[idx1];
            head[idx0] = @floatCast(x0 * c - x1 * s);
            head[idx1] = @floatCast(x0 * s + x1 * c);
        }
    }
}

/// Runs one exact token step at `cache.len`, updating KV cache and optionally writing `cache.logits`.
pub fn stepToken(m: *const Model, cache: *KvCache, s: *Scratch, token_id: u32, compute_logits: bool) !void {
    const cfg = m.info();
    if (token_id >= cfg.embedding_rows or cache.len >= cache.capacity or cache.len >= s.scores.len) {
        return error.InvalidForwardPosition;
    }
    const pos = cache.len;
    const first: usize = if (cfg.sliding_window) |window| (pos + 1) -| window else 0;
    try m.loaded.embeddingRow(token_id, s.x);

    const heads: usize = cfg.heads;
    const kv_heads: usize = cfg.kv_heads;
    const hd: usize = cfg.head_dim;
    const group_size = heads / kv_heads;
    const inv_sqrt_hd = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

    for (m.layers, 0..) |layer, l| {
        rmsNorm(s.x, layer.attn_norm, cfg.rms_norm_eps, s.xn);
        try layer.wq.project(s.xn, s.q);
        try layer.wk.project(s.xn, s.k);
        try layer.wv.project(s.xn, s.v);
        addBias(s.q, layer.bq);
        addBias(s.k, layer.bk);
        addBias(s.v, layer.bv);

        if (layer.q_norm) |qn| for (0..heads) |h| {
            const slice = s.q[h * hd ..][0..hd];
            rmsNorm(slice, qn, cfg.rms_norm_eps, slice);
        };
        if (layer.k_norm) |kn| for (0..kv_heads) |h| {
            const slice = s.k[h * hd ..][0..hd];
            rmsNorm(slice, kn, cfg.rms_norm_eps, slice);
        };

        applyRope(s.q, heads, hd, cfg.rope_dims, pos, cfg.rope_freq_base, m.neox_rope);
        applyRope(s.k, kv_heads, hd, cfg.rope_dims, pos, cfg.rope_freq_base, m.neox_rope);

        const k_dst = cache.k[cache.slot(l, pos)..][0..cache.kv_dim];
        const v_dst = cache.v[cache.slot(l, pos)..][0..cache.kv_dim];
        @memcpy(k_dst, s.k);
        @memcpy(v_dst, s.v);

        for (0..heads) |h| {
            const qh = s.q[h * hd ..][0..hd];
            const kvh = h / group_size;
            var max_score: f64 = -std.math.inf(f64);
            for (first..pos + 1) |t| {
                const kt = cache.k[cache.slot(l, t) + kvh * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (qh, kt) |qv, kv| dot += @as(f64, qv) * @as(f64, kv);
                const sc = dot * inv_sqrt_hd;
                s.scores[t] = sc;
                if (sc > max_score) max_score = sc;
            }
            var sum_exp: f64 = 0.0;
            for (first..pos + 1) |t| {
                const e = @exp(s.scores[t] - max_score);
                s.scores[t] = e;
                sum_exp += e;
            }
            const out_h = s.attn[h * hd ..][0..hd];
            for (0..hd) |d| {
                var acc: f64 = 0.0;
                for (first..pos + 1) |t| {
                    const vt = cache.v[cache.slot(l, t) + kvh * hd + d];
                    acc += (s.scores[t] / sum_exp) * @as(f64, vt);
                }
                out_h[d] = @floatCast(acc);
            }
        }

        try layer.wo.project(s.attn, s.o);
        addBias(s.o, layer.bo);
        for (s.x, s.o) |*xv, ov| xv.* = @floatCast(@as(f64, xv.*) + @as(f64, ov));

        rmsNorm(s.x, layer.ffn_norm, cfg.rms_norm_eps, s.xn);
        try layer.w_gate.project(s.xn, s.gate);
        try layer.w_up.project(s.xn, s.up);
        for (s.gate, s.up) |*gv, uv| {
            const gf: f64 = gv.*;
            const silu = gf / (1.0 + @exp(-gf));
            gv.* = @floatCast(silu * @as(f64, uv));
        }
        try layer.w_down.project(s.gate, s.o);
        for (s.x, s.o) |*xv, ov| xv.* = @floatCast(@as(f64, xv.*) + @as(f64, ov));
    }

    cache.len = pos + 1;
    if (compute_logits) {
        rmsNorm(s.x, m.output_norm, cfg.rms_norm_eps, s.xn);
        try m.lm_head.project(s.xn, cache.logits);
    }
}
