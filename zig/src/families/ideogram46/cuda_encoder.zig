//! Native CUDA Qwen3-VL-8B DeepStack Text Encoder for Ideogram 4.6 dev (36 layers, 13 interleaved taps -> [L, 53248]).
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
pub const num_taps: usize = 13;
pub const tap_layers = [num_taps]usize{ 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35 };

const TeLayer = struct {
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    qkv: u64,
    o_proj: u64,
    gate_up: u64,
    down_proj: u64,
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
    stacked_out_buf: cuda.DeviceBuffer,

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

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, te_dir: []const u8, tok_dir: []const u8) !*Encoder {
        const d = ctx.d;
        var stream = try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var k = try ks.Kernels.load(d);
        errdefer k.unload();
        var gemms = try cuda.vit.Gemms.init(gpa, d);
        errdefer gemms.deinit();
        var att = try diff.attention.CausalGqa4.load(d);
        errdefer att.unload();

        const tok_path = try std.fs.path.join(gpa, &.{ tok_dir, "tokenizer.json" });
        defer gpa.free(tok_path);
        var tok = try tokenizer.loadTokenizer(io, gpa, tok_path);
        errdefer tok.deinit();

        const e = try gpa.create(Encoder);
        errdefer gpa.destroy(e);
        const empty_buf = cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
        e.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .k = k,
            .gemms = gemms,
            .att = att,
            .tok = tok,
            .ck = .{ .gpa = gpa, .io = io },
            .ids_buf = empty_buf,
            .h_buf = empty_buf,
            .xn_buf = empty_buf,
            .qkv_buf = empty_buf,
            .q_buf = empty_buf,
            .k_buf = empty_buf,
            .v_buf = empty_buf,
            .attn_out = empty_buf,
            .proj_buf = empty_buf,
            .gu_buf = empty_buf,
            .act_buf = empty_buf,
            .rope_buf = empty_buf,
            .stacked_out_buf = empty_buf,
        };
        errdefer {
            for (e.buffers.items) |*b| b.free();
            e.buffers.deinit(gpa);
            e.ck.close();
        }

        try e.ck.add(te_dir, "model.safetensors");
        e.embed_tokens = try e.take("language_model.embed_tokens.weight", &.{ vocab_size, hidden });
        var n0: [128]u8 = undefined;
        var n1: [128]u8 = undefined;
        var n2: [128]u8 = undefined;

        for (0..layers) |l| {
            e.blocks[l] = .{
                .in_norm = try e.take(try std.fmt.bufPrint(&n0, "language_model.layers.{d}.input_layernorm.weight", .{l}), &.{hidden}),
                .post_norm = try e.take(try std.fmt.bufPrint(&n0, "language_model.layers.{d}.post_attention_layernorm.weight", .{l}), &.{hidden}),
                .q_norm = try e.take(try std.fmt.bufPrint(&n0, "language_model.layers.{d}.self_attn.q_norm.weight", .{l}), &.{head_dim}),
                .k_norm = try e.take(try std.fmt.bufPrint(&n0, "language_model.layers.{d}.self_attn.k_norm.weight", .{l}), &.{head_dim}),
                .qkv = try e.takeCat(&.{
                    try std.fmt.bufPrint(&n0, "language_model.layers.{d}.self_attn.q_proj.weight", .{l}),
                    try std.fmt.bufPrint(&n1, "language_model.layers.{d}.self_attn.k_proj.weight", .{l}),
                    try std.fmt.bufPrint(&n2, "language_model.layers.{d}.self_attn.v_proj.weight", .{l}),
                }, &.{ h_q * head_dim, h_kv * head_dim, h_kv * head_dim }, hidden),
                .o_proj = try e.take(try std.fmt.bufPrint(&n0, "language_model.layers.{d}.self_attn.o_proj.weight", .{l}), &.{ hidden, hidden }),
                .gate_up = try e.takeCat(&.{
                    try std.fmt.bufPrint(&n0, "language_model.layers.{d}.mlp.gate_proj.weight", .{l}),
                    try std.fmt.bufPrint(&n1, "language_model.layers.{d}.mlp.up_proj.weight", .{l}),
                }, &.{ intermediate, intermediate }, hidden),
                .down_proj = try e.take(try std.fmt.bufPrint(&n0, "language_model.layers.{d}.mlp.down_proj.weight", .{l}), &.{ hidden, intermediate }),
            };
        }
        try e.stream.synchronize();
        return e;
    }

    pub fn deinit(e: *Encoder) void {
        e.freeScratch();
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

    fn freeScratch(e: *Encoder) void {
        for ([_]*cuda.DeviceBuffer{
            &e.ids_buf,  &e.h_buf,    &e.xn_buf, &e.qkv_buf, &e.q_buf,    &e.k_buf,           &e.v_buf,
            &e.attn_out, &e.proj_buf, &e.gu_buf, &e.act_buf, &e.rope_buf, &e.stacked_out_buf,
        }) |b| diff.scratch.freeAndReset(b);
        e.max_seq = 0;
    }

    fn ensureScratch(e: *Encoder, l: usize) !void {
        if (l <= e.max_seq) return;
        const d = e.d;
        var tx: diff.scratch.Tx(cuda.DeviceBuffer, 13) = .{};
        errdefer tx.rollback(diff.scratch.freeAndReset);
        try diff.scratch.stageGrow(13, &tx, d, &e.ids_buf, try diff.scratch.checkedMul(l, 4));
        try diff.scratch.stageGrow(13, &tx, d, &e.h_buf, try diff.scratch.checkedMul(l, hidden * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.xn_buf, try diff.scratch.checkedMul(l, hidden * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.qkv_buf, try diff.scratch.checkedMul(l, (h_q + 2 * h_kv) * head_dim * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.q_buf, try diff.scratch.checkedMul(l, h_q * head_dim * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.k_buf, try diff.scratch.checkedMul(l, h_kv * head_dim * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.v_buf, try diff.scratch.checkedMul(l, h_kv * head_dim * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.attn_out, try diff.scratch.checkedMul(l, hidden * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.proj_buf, try diff.scratch.checkedMul(l, hidden * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.gu_buf, try diff.scratch.checkedMul(l, 2 * intermediate * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.act_buf, try diff.scratch.checkedMul(l, intermediate * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.rope_buf, try diff.scratch.checkedMul(l, half * 4 * 2));
        try diff.scratch.stageGrow(13, &tx, d, &e.stacked_out_buf, try diff.scratch.checkedMul(l, hidden * num_taps * 2));
        if (tx.count > 0) try e.stream.synchronize();
        tx.commit(diff.scratch.freeAndReset);
        e.max_seq = l;
    }

    pub fn tokenizePrompt(e: *Encoder, a: std.mem.Allocator, prompt: []const u8) ![]i32 {
        const text = try std.mem.concat(a, u8, &.{ "<|im_start|>user\n", prompt, "<|im_end|>\n<|im_start|>assistant\n" });
        defer a.free(text);
        const raw_u32 = try e.tok.encode(a, text);
        defer a.free(raw_u32);
        const out = try a.alloc(i32, raw_u32.len);
        for (raw_u32, out) |v, *dst| dst.* = @intCast(v);
        return out;
    }

    /// Run DeepStack Qwen3-VL-8B on `ids` into e.stacked_out_buf, optionally copying to `out_opt`.
    pub fn encodeIdsDevice(e: *Encoder, a: std.mem.Allocator, ids: []align(1) const i32) !u64 {
        const l = ids.len;
        try e.ensureScratch(l);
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

        var tap_idx: usize = 0;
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

            if (tap_idx < num_taps and layer == tap_layers[tap_idx]) {
                try ks.scatterTap(&e.k, e.stream, e.h_buf.ptr, e.stacked_out_buf.ptr, l, hidden, num_taps, tap_idx);
                tap_idx += 1;
            }
        }
        try e.stream.synchronize();
        return e.stacked_out_buf.ptr;
    }

    pub fn encodeIds(e: *Encoder, a: std.mem.Allocator, ids: []align(1) const i32) ![]u16 {
        const ptr = try e.encodeIdsDevice(a, ids);
        const out = try a.alloc(u16, ids.len * hidden * num_taps);
        try cuda.memory.download(e.d, ptr, std.mem.sliceAsBytes(out));
        return out;
    }
};
