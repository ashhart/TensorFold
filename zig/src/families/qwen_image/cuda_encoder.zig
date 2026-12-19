//! Native CUDA Qwen3-VL-8B Text Encoder for Qwen-Image-2.1 (36 layers, GQA 32/8, pre-final-norm output).
const std = @import("std");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");
const core = @import("core");
const tokenizer = @import("tokenizer");
const ks = @import("cuda_kernels.zig");

pub const vocab_size: usize = 151936;
pub const hidden: usize = 4096;
pub const intermediate: usize = 12288;
pub const layers: usize = 36;
pub const h_q: usize = 32;
pub const h_kv: usize = 8;
pub const head_dim: usize = 128;
pub const half: usize = head_dim / 2;
pub const eps: f32 = 1e-6;
pub const rope_theta: f64 = 5_000_000.0;
pub const im_start_id: i32 = 151644;

const T2I_PREFIX = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n";
const T2I_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n";

const TeLayer = struct {
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    qkv: u64, // fused [6144, 4096]
    o_proj: u64, // [4096, 4096]
    gate_up: u64, // fused [24576, 4096]
    down_proj: u64, // [4096, 12288]
};

const CacheEntry = struct {
    prompt: []u8,
    keep_len: usize,
    emb: []u16,
    last_used: u64,
};

pub const Encoder = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: ks.Kernels,
    gemms: cuda.vit.Gemms,
    att: diff.attention.CausalGqa4,
    tok: tokenizer.Tokenizer,
    ck: core.Checkpoint,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    embed_tokens: u64 = 0,
    blocks: [layers]TeLayer = undefined,
    bytes: u64 = 0,

    max_seq: usize = 0,
    ids_buf: cuda.DeviceBuffer,
    h_buf: cuda.DeviceBuffer,
    xn_buf: cuda.DeviceBuffer,
    qkv_buf: cuda.DeviceBuffer,
    q_buf: cuda.DeviceBuffer,
    k_buf: cuda.DeviceBuffer,
    v_buf: cuda.DeviceBuffer,
    attn_out: cuda.DeviceBuffer,
    proj_buf: cuda.DeviceBuffer,
    gu_buf: cuda.DeviceBuffer,
    act_buf: cuda.DeviceBuffer,
    rope_buf: cuda.DeviceBuffer,

    cache: std.ArrayList(CacheEntry) = .empty,
    clock: u64 = 0,
    max_cache: usize = 32,

    fn allocW(e: *Encoder, len: usize) !cuda.DeviceBuffer {
        const b = try cuda.DeviceBuffer.alloc(e.d, len);
        errdefer {
            var o = b;
            o.free();
        }
        try e.buffers.append(e.gpa, b);
        e.bytes += len;
        return b;
    }

    fn take(e: *Encoder, name: []const u8, shape: []const usize) !u64 {
        const t = try e.ck.get(name);
        if (t.dtype != .bf16 or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) {
            std.log.err("te: {s} mismatch", .{name});
            return error.UnexpectedTensor;
        }
        const b = try cuda.DeviceBuffer.fromHost(e.d, t.bytes);
        errdefer {
            var o = b;
            o.free();
        }
        try e.buffers.append(e.gpa, b);
        e.bytes += b.len;
        return b.ptr;
    }

    fn takeCat(e: *Encoder, names_list: []const []const u8, rows_list: []const usize, cols: usize) !u64 {
        var tot_rows: usize = 0;
        for (rows_list) |r| tot_rows += r;
        const b = try e.allocW(tot_rows * cols * 2);
        var off: usize = 0;
        for (names_list, rows_list) |nm, r| {
            const t = try e.ck.get(nm);
            const expected_bytes = r * cols * 2;
            if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != r or t.shape[1] != cols or t.bytes.len != expected_bytes) {
                std.log.err("te: fused {s} mismatch", .{nm});
                return error.UnexpectedTensor;
            }
            try b.uploadAsync(off, t.bytes, e.stream.handle);
            off += expected_bytes;
        }
        return b.ptr;
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, te_dir: []const u8) !*Encoder {
        const d = ctx.d;
        var stream = try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var k = try ks.Kernels.load(d);
        errdefer k.unload();
        var gemms = try cuda.vit.Gemms.init(gpa, d);
        errdefer gemms.deinit();
        var att = try diff.attention.CausalGqa4.load(d);
        errdefer att.unload();

        const tok_path = try std.fs.path.join(gpa, &.{ te_dir, "tokenizer.json" });
        defer gpa.free(tok_path);
        var tok = try tokenizer.loadTokenizer(io, gpa, tok_path);
        errdefer tok.deinit();

        const e = try gpa.create(Encoder);
        errdefer gpa.destroy(e);
        e.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .k = k,
            .gemms = gemms,
            .att = att,
            .tok = tok,
            .ck = .{ .gpa = gpa, .io = io },
            .ids_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .h_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .xn_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .qkv_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .q_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .k_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .v_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .attn_out = .{ .d = d, .ptr = 0, .len = 0 },
            .proj_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .gu_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .act_buf = .{ .d = d, .ptr = 0, .len = 0 },
            .rope_buf = .{ .d = d, .ptr = 0, .len = 0 },
        };
        errdefer {
            for (e.buffers.items) |*b| b.free();
            e.buffers.deinit(gpa);
            e.ck.close();
        }

        const shards = [_][]const u8{
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
        };
        for (shards) |sh| try e.ck.add(te_dir, sh);

        e.embed_tokens = try e.take("model.language_model.embed_tokens.weight", &.{ vocab_size, hidden });
        var n0: [128]u8 = undefined;
        var n1: [128]u8 = undefined;
        var n2: [128]u8 = undefined;

        for (0..layers) |l| {
            e.blocks[l] = .{
                .in_norm = try e.take(try std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.input_layernorm.weight", .{l}), &.{hidden}),
                .post_norm = try e.take(try std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{l}), &.{hidden}),
                .q_norm = try e.take(try std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l}), &.{head_dim}),
                .k_norm = try e.take(try std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l}), &.{head_dim}),
                .qkv = try e.takeCat(&.{
                    try std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{l}),
                    try std.fmt.bufPrint(&n1, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{l}),
                    try std.fmt.bufPrint(&n2, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{l}),
                }, &.{ h_q * head_dim, h_kv * head_dim, h_kv * head_dim }, hidden),
                .o_proj = try e.take(try std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l}), &.{ hidden, hidden }),
                .gate_up = try e.takeCat(&.{
                    try std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.mlp.gate_proj.weight", .{l}),
                    try std.fmt.bufPrint(&n1, "model.language_model.layers.{d}.mlp.up_proj.weight", .{l}),
                }, &.{ intermediate, intermediate }, hidden),
                .down_proj = try e.take(try std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.mlp.down_proj.weight", .{l}), &.{ hidden, intermediate }),
            };
        }
        try e.stream.synchronize();
        try e.ensureScratch(512);
        return e;
    }

    pub fn deinit(e: *Encoder) void {
        for (e.cache.items) |entry| {
            e.gpa.free(entry.prompt);
            e.gpa.free(entry.emb);
        }
        e.cache.deinit(e.gpa);
        for ([_]*cuda.DeviceBuffer{
            &e.rope_buf, &e.act_buf, &e.gu_buf,  &e.proj_buf, &e.attn_out, &e.v_buf,
            &e.k_buf,    &e.q_buf,   &e.qkv_buf, &e.xn_buf,   &e.h_buf,    &e.ids_buf,
        }) |b| diff.scratch.freeAndReset(b);
        for (e.buffers.items) |*b| b.free();
        e.buffers.deinit(e.gpa);
        e.ck.close();
        e.tok.deinit();
        e.att.unload();
        e.gemms.deinit();
        e.k.unload();
        e.stream.deinit();
        e.gpa.destroy(e);
    }

    fn ensureScratch(e: *Encoder, seq: usize) !void {
        if (seq <= e.max_seq) return;
        var tx: diff.scratch.Tx(cuda.DeviceBuffer, 12) = .{};
        errdefer tx.rollback(diff.scratch.freeAndReset);
        try diff.scratch.stageGrow(12, &tx, e.d, &e.ids_buf, try diff.scratch.checkedMul(seq, 4));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.h_buf, try diff.scratch.checkedMul(seq, hidden * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.xn_buf, try diff.scratch.checkedMul(seq, hidden * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.qkv_buf, try diff.scratch.checkedMul(seq, (h_q + 2 * h_kv) * head_dim * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.q_buf, try diff.scratch.checkedMul(seq, h_q * head_dim * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.k_buf, try diff.scratch.checkedMul(seq, h_kv * head_dim * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.v_buf, try diff.scratch.checkedMul(seq, h_kv * head_dim * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.attn_out, try diff.scratch.checkedMul(seq, hidden * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.proj_buf, try diff.scratch.checkedMul(seq, hidden * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.gu_buf, try diff.scratch.checkedMul(seq, 2 * intermediate * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.act_buf, try diff.scratch.checkedMul(seq, intermediate * 2));
        try diff.scratch.stageGrow(12, &tx, e.d, &e.rope_buf, try diff.scratch.checkedMul(seq, 2 * half * 4));
        if (tx.count > 0) try e.stream.synchronize();
        tx.commit(diff.scratch.freeAndReset);
        e.max_seq = seq;
    }

    pub fn tokenizePrompt(e: *Encoder, a: std.mem.Allocator, prompt: []const u8) ![]i32 {
        const text = try std.mem.concat(a, u8, &.{ T2I_PREFIX, prompt, T2I_SUFFIX });
        defer a.free(text);
        const raw_u32 = try e.tok.encode(a, text);
        defer a.free(raw_u32);
        const out = try a.alloc(i32, raw_u32.len);
        for (raw_u32, out) |v, *dst| dst.* = @intCast(v);
        return out;
    }

    pub fn encodeIds(e: *Encoder, a: std.mem.Allocator, ids: []align(1) const i32) ![]u16 {
        const l = ids.len;
        try e.ensureScratch(l);

        // Find 2nd occurrence of <|im_start|> (151644)
        var cut: usize = 0;
        var seen: usize = 0;
        for (ids, 0..) |tok_id, idx| {
            if (tok_id == im_start_id) {
                seen += 1;
                if (seen == 2) {
                    cut = idx;
                    break;
                }
            }
        }
        const keep = l - cut;

        // Upload IDs + 1D RoPE (cos, sin) with theta = 5_000_000
        try e.ids_buf.uploadAsync(0, std.mem.sliceAsBytes(ids), e.stream.handle);
        const rope_h = try a.alloc(f32, 2 * l * half);
        defer a.free(rope_h);
        const cs = rope_h[0 .. l * half];
        const sn = rope_h[l * half .. 2 * l * half];
        var omegas: [half]f64 = undefined;
        for (0..half) |j| {
            omegas[j] = 1.0 / std.math.pow(f64, rope_theta, @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(head_dim)));
        }
        for (0..l) |r| {
            const pos: f64 = @floatFromInt(r);
            for (0..half) |j| {
                const ang: f32 = @floatCast(pos * omegas[j]);
                cs[r * half + j] = @cos(ang);
                sn[r * half + j] = @sin(ang);
            }
        }
        try e.rope_buf.uploadAsync(0, std.mem.sliceAsBytes(rope_h), e.stream.handle);
        const cos_ptr = e.rope_buf.ptr;
        const sin_ptr = e.rope_buf.ptr + l * half * 4;
        const scale = @as(f32, @floatCast(1.0 / @sqrt(@as(f64, head_dim))));

        try ks.embedGather(&e.k, e.stream, e.ids_buf.ptr, e.embed_tokens, e.h_buf.ptr, l, hidden);

        for (0..layers) |layer| {
            const b = e.blocks[layer];
            try ks.rmsnorm(&e.k, e.stream, e.h_buf.ptr, b.in_norm, e.xn_buf.ptr, l, hidden, eps);
            try e.gemms.run(e.stream, e.xn_buf.ptr, b.qkv, e.qkv_buf.ptr, l, (h_q + 2 * h_kv) * head_dim, hidden, .bf16);
            try ks.qwen3QkRope(&e.k, e.stream, e.qkv_buf.ptr, b.q_norm, b.k_norm, cos_ptr, sin_ptr, e.q_buf.ptr, e.k_buf.ptr, e.v_buf.ptr, l, h_q, h_kv, eps);
            try e.att.run(e.stream, e.q_buf.ptr, e.k_buf.ptr, e.v_buf.ptr, e.attn_out.ptr, 0, l, h_q, h_kv, scale);
            try e.gemms.run(e.stream, e.attn_out.ptr, b.o_proj, e.proj_buf.ptr, l, hidden, hidden, .bf16);
            try ks.residualAdd(&e.k, e.stream, e.h_buf.ptr, e.proj_buf.ptr, l * hidden);

            try ks.rmsnorm(&e.k, e.stream, e.h_buf.ptr, b.post_norm, e.xn_buf.ptr, l, hidden, eps);
            try e.gemms.run(e.stream, e.xn_buf.ptr, b.gate_up, e.gu_buf.ptr, l, 2 * intermediate, hidden, .bf16);
            try ks.swiglu(&e.k, e.stream, e.gu_buf.ptr, e.act_buf.ptr, l, intermediate);
            try e.gemms.run(e.stream, e.act_buf.ptr, b.down_proj, e.proj_buf.ptr, l, hidden, intermediate, .bf16);
            try ks.residualAdd(&e.k, e.stream, e.h_buf.ptr, e.proj_buf.ptr, l * hidden);
        }
        try e.stream.synchronize();

        const out = try a.alloc(u16, keep * hidden);
        try cuda.memory.download(e.d, e.h_buf.ptr + cut * hidden * 2, std.mem.sliceAsBytes(out));
        return out;
    }

    /// Encode prompt with 32-entry LRU cache, returning a slice owned by the cache.
    pub fn encodePrompt(e: *Encoder, a: std.mem.Allocator, prompt: []const u8) ![]u16 {
        e.clock += 1;
        for (e.cache.items) |*item| {
            if (std.mem.eql(u8, item.prompt, prompt)) {
                item.last_used = e.clock;
                return try a.dupe(u16, item.emb);
            }
        }
        const ids = try e.tokenizePrompt(a, prompt);
        defer a.free(ids);
        const emb = try e.encodeIds(e.gpa, ids);
        errdefer e.gpa.free(emb);
        const prompt_copy = try e.gpa.dupe(u8, prompt);
        errdefer e.gpa.free(prompt_copy);
        const ret_copy = try a.dupe(u16, emb);
        errdefer a.free(ret_copy);
        try e.cache.ensureUnusedCapacity(e.gpa, 1);

        if (e.cache.items.len >= e.max_cache) {
            var evict: usize = 0;
            for (e.cache.items, 0..) |it, idx| {
                if (it.last_used < e.cache.items[evict].last_used) evict = idx;
            }
            const old = e.cache.orderedRemove(evict);
            e.gpa.free(old.prompt);
            e.gpa.free(old.emb);
        }
        e.cache.appendAssumeCapacity(.{
            .prompt = prompt_copy,
            .keep_len = emb.len / hidden,
            .emb = emb,
            .last_used = e.clock,
        });
        return ret_copy;
    }
};
