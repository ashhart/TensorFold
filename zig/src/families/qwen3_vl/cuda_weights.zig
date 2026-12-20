//! Qwen3-VL CUDA weights: BF16 and FineGrainedFP8 (128x128 blocks), fused q|k|v and gate|up.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const bf16 = @import("cuda_dense").bf16_weights;
const cfg = @import("config.zig");

const Tensor = core.checkpoint_host.Tensor;
const DeviceBuffer = cuda.DeviceBuffer;
const Weight = cuda.qmmf.Weight;

const text_prefixes = [_][]const u8{
    "model.language_model.",
    "model.layers.",
    "model.embed_tokens.",
    "model.norm.",
    "lm_head.",
};

pub const Layer = struct {
    ln1: u64,
    ln2: u64,
    q_norm: u64,
    k_norm: u64,
    qkv: Weight,
    o: Weight,
    gate_up: Weight,
    down: Weight,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: cfg.Config,
    buffers: bf16.Buffers = .{},
    layers: []Layer = &.{},
    embed: u64 = 0,
    norm: u64 = 0,
    head: Weight = undefined,

    pub fn deinit(w: *Weights) void {
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }
};

fn aligned(n: u64) u64 {
    return (n + 255) & ~@as(u64, 255);
}

fn fp8LinearBytes(n: usize, k: usize) u64 {
    const npad = cuda.fp8.padded(n);
    const codes = aligned(@as(u64, npad) * k);
    const scales = aligned(@as(u64, npad) * (k / cuda.fp8.group) * 4);
    return codes + scales;
}

fn bf16LinearBytes(n: usize, k: usize) u64 {
    return aligned(@as(u64, cuda.modelopt.padded(n)) * k * 2);
}

/// Device bytes allocated for the text decoder's weights under BF16 or FineGrainedFP8.
pub fn textBytes(c: cfg.Config) u64 {
    const h: u64 = c.hidden;
    const qw: u64 = c.qWidth();
    const kvw: u64 = c.kvWidth();
    const m: u64 = c.intermediate;
    const hd: u64 = c.head_dim;
    const lin = struct {
        fn size(quant: cfg.Quant, n: usize, k: usize) u64 {
            return switch (quant) {
                .bf16 => bf16LinearBytes(n, k),
                .fp8_block128 => fp8LinearBytes(n, k),
            };
        }
    }.size;
    var total: u64 = aligned(@as(u64, c.vocab) * h * 2);
    total += aligned(h * 2);
    total += bf16LinearBytes(c.vocab, c.hidden);
    const norms = 2 * aligned(h * 2) + 2 * aligned(hd * 2);
    const linears = lin(c.quant, c.qWidth() + 2 * c.kvWidth(), c.hidden) +
        lin(c.quant, c.hidden, c.qWidth()) +
        lin(c.quant, 2 * c.intermediate, c.hidden) +
        lin(c.quant, c.hidden, c.intermediate);
    _ = .{ qw, kvw, m };
    return total + @as(u64, c.layers) * (norms + linears);
}

/// Text decoder weight bytes computed from config.json (plus optional mmap/header sanity check).
pub fn textWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const c = try cfg.Config.read(gpa, io, dir);
    return textBytes(c);
}

const Loader = struct {
    w: *Weights,
    ck: *core.Checkpoint,
    s: cuda.Stream,
    pack: *const cuda.modelopt.Packer,
    stage: DeviceBuffer,
    prefix: []const u8,
    scales_host: []f32,

    fn shared(l: *const Loader) bf16.Loader {
        return .{ .a = l.w.gpa, .buffers = &l.w.buffers, .s = l.s, .pack = l.pack, .stage = l.stage };
    }

    fn allocBuf(l: *Loader, len: usize) !DeviceBuffer {
        try l.w.buffers.list.ensureUnusedCapacity(l.w.gpa, 1);
        const buf = try DeviceBuffer.alloc(l.s.d, len);
        l.w.buffers.list.appendAssumeCapacity(buf);
        return buf;
    }

    fn raw(l: *Loader, rel: []const u8, shape: []const usize) !u64 {
        var buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ l.prefix, rel });
        const t = try l.ck.expect(name, .bf16, shape);
        return l.shared().raw(&.{t});
    }

    fn bf16Lane(l: *Loader, fulls: []const []const u8, rows: []const usize, k: usize) !Weight {
        var ts: [3]Tensor = undefined;
        for (fulls, rows, ts[0..fulls.len]) |name, r, *t| {
            t.* = try l.ck.expect(name, .bf16, &.{ r, k });
        }
        return l.shared().lane(ts[0..fulls.len], k);
    }

    fn relBf16Lane(l: *Loader, rels: []const []const u8, rows: []const usize, k: usize) !Weight {
        var bufs: [3][160]u8 = undefined;
        var names: [3][]const u8 = undefined;
        for (rels, 0..) |rel, idx| {
            names[idx] = try std.fmt.bufPrint(&bufs[idx], "{s}{s}", .{ l.prefix, rel });
        }
        return l.bf16Lane(names[0..rels.len], rows, k);
    }

    fn relFp8Lane(l: *Loader, stems: []const []const u8, rows: []const usize, k: usize) !Weight {
        const blk = cuda.fp8.block;
        if (k % blk != 0) return error.UnsupportedQwen3VLAlignment;
        const kb = k / blk;
        var n_total: usize = 0;
        var code_at: usize = 0;
        var scale_at: usize = 0;
        for (stems, rows) |stem, r| {
            if (r % blk != 0) return error.UnsupportedQwen3VLAlignment;
            var cbuf: [160]u8 = undefined;
            var sbuf: [160]u8 = undefined;
            const cname = try std.fmt.bufPrint(&cbuf, "{s}{s}.weight", .{ l.prefix, stem });
            const sname = try std.fmt.bufPrint(&sbuf, "{s}{s}.weight_scale_inv", .{ l.prefix, stem });
            const ct = try l.ck.expect(cname, .f8_e4m3, &.{ r, k });
            const st = try l.ck.expect(sname, .f32, &.{ r / blk, kb });
            try l.stage.upload(code_at, ct.bytes);
            const sf = std.mem.bytesAsSlice(f32, st.bytes);
            const scount = (r / blk) * kb;
            @memcpy(l.scales_host[scale_at..][0..scount], sf);
            code_at += ct.bytes.len;
            scale_at += scount;
            n_total += r;
        }
        const npad = cuda.fp8.padded(n_total);
        const cbuf_dev = try l.allocBuf(npad * k);
        const sbuf_dev = try l.allocBuf(npad * (k / cuda.fp8.group) * 4);
        try l.pack.fp8Lane(l.s, l.stage.ptr, cbuf_dev.ptr, n_total, k);
        const packed_scales = try l.w.gpa.alloc(f32, npad * (k / cuda.fp8.group));
        defer l.w.gpa.free(packed_scales);
        cuda.fp8.packScales(packed_scales, l.scales_host[0..scale_at], n_total, k);
        try sbuf_dev.upload(0, std.mem.sliceAsBytes(packed_scales));
        try l.s.synchronize();
        return cuda.fp8.weight(cbuf_dev.ptr, sbuf_dev.ptr, n_total, k);
    }

    fn linear(l: *Loader, stems: []const []const u8, rows: []const usize, k: usize) !Weight {
        if (l.w.config.quant == .fp8_block128) return l.relFp8Lane(stems, rows, k);
        var bufs: [3][160]u8 = undefined;
        var names: [3][]const u8 = undefined;
        for (stems, 0..) |stem, idx| {
            names[idx] = try std.fmt.bufPrint(&bufs[idx], "{s}{s}.weight", .{ l.prefix, stem });
        }
        return l.bf16Lane(names[0..stems.len], rows, k);
    }

    fn settle(l: *const Loader) void {
        l.shared().settle();
    }
};

/// Load Qwen3-VL text decoder weights (BF16 or FineGrainedFP8) into CUDA device buffers.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8) !Weights {
    const c = try cfg.Config.read(gpa, io, dir);
    var ck = try core.Checkpoint.openModelPrefixes(gpa, io, dir, &text_prefixes);
    defer core.checkpoint.cache.close(&ck);
    var pack = try cuda.modelopt.Packer.load(d);
    defer pack.unload();

    const prefix = if (ck.has("model.language_model.embed_tokens.weight")) "model.language_model." else "model.";
    var w: Weights = .{ .gpa = gpa, .config = c };
    errdefer w.deinit();
    w.layers = try gpa.alloc(Layer, c.layers);

    const h = c.hidden;
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const m = c.intermediate;
    const stage_bytes = @max(c.vocab * h * 2, @max(2 * m * h, (qw + 2 * kvw) * h) * 2);
    var stage = try DeviceBuffer.alloc(d, stage_bytes);
    defer stage.free();

    const max_scale_elems = (@max(2 * m, qw + 2 * kvw) / cuda.fp8.block) * (@max(h, @max(m, qw)) / cuda.fp8.block);
    const scales_host = try gpa.alloc(f32, @max(max_scale_elems, 1));
    defer gpa.free(scales_host);

    var l: Loader = .{ .w = &w, .ck = &ck, .s = s, .pack = &pack, .stage = stage, .prefix = prefix, .scales_host = scales_host };
    errdefer l.settle();

    w.embed = try l.raw("embed_tokens.weight", &.{ c.vocab, h });
    w.norm = try l.raw("norm.weight", &.{h});
    if (c.tie_word_embeddings and !ck.has("lm_head.weight")) {
        w.head = try l.relBf16Lane(&.{"embed_tokens.weight"}, &.{c.vocab}, h);
    } else {
        w.head = try l.bf16Lane(&.{"lm_head.weight"}, &.{c.vocab}, h);
    }

    var n_bufs: [11][96]u8 = undefined;
    for (w.layers, 0..) |*y, i| {
        const ln1 = try std.fmt.bufPrint(&n_bufs[0], "layers.{d}.input_layernorm.weight", .{i});
        const ln2 = try std.fmt.bufPrint(&n_bufs[1], "layers.{d}.post_attention_layernorm.weight", .{i});
        const qn = try std.fmt.bufPrint(&n_bufs[2], "layers.{d}.self_attn.q_norm.weight", .{i});
        const kn = try std.fmt.bufPrint(&n_bufs[3], "layers.{d}.self_attn.k_norm.weight", .{i});
        const qp = try std.fmt.bufPrint(&n_bufs[4], "layers.{d}.self_attn.q_proj", .{i});
        const kp = try std.fmt.bufPrint(&n_bufs[5], "layers.{d}.self_attn.k_proj", .{i});
        const vp = try std.fmt.bufPrint(&n_bufs[6], "layers.{d}.self_attn.v_proj", .{i});
        const op = try std.fmt.bufPrint(&n_bufs[7], "layers.{d}.self_attn.o_proj", .{i});
        const gp = try std.fmt.bufPrint(&n_bufs[8], "layers.{d}.mlp.gate_proj", .{i});
        const up = try std.fmt.bufPrint(&n_bufs[9], "layers.{d}.mlp.up_proj", .{i});
        const dp = try std.fmt.bufPrint(&n_bufs[10], "layers.{d}.mlp.down_proj", .{i});
        y.* = .{
            .ln1 = try l.raw(ln1, &.{h}),
            .ln2 = try l.raw(ln2, &.{h}),
            .q_norm = try l.raw(qn, &.{c.head_dim}),
            .k_norm = try l.raw(kn, &.{c.head_dim}),
            .qkv = blk: {
                const wt = try l.linear(&.{ qp, kp, vp }, &.{ qw, kvw, kvw }, h);
                break :blk if (c.quant == .fp8_block128) (cuda.qmmf.pinned(wt, 4) catch wt) else wt;
            },
            .o = blk: {
                const wt = try l.linear(&.{op}, &.{h}, qw);
                break :blk if (c.quant == .fp8_block128) (cuda.qmmf.pinned(wt, 8) catch wt) else wt;
            },
            .gate_up = blk: {
                const wt = try l.linear(&.{ gp, up }, &.{ m, m }, h);
                break :blk if (c.quant == .fp8_block128) (cuda.qmmf.pinned(wt, 2) catch wt) else wt;
            },
            .down = try l.linear(&.{dp}, &.{h}, m),
        };
    }
    if (ck.unused() != 0) return error.Qwen3VLUnusedTensor;
    try s.synchronize();
    return w;
}
