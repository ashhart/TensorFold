//! Inkling 2's image tower on the card for the lane backend: the weights once, then a picture's text rows.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const config = @import("config.zig");
const images = @import("xpu_inkling2_images");
const dev = @import("xpu_dev.zig");
const xv = @import("xpu_vision.zig");
const host = @import("xpu_vision_host.zig");

const V = xv.Vision(dev);
const Buf = xpu.DeviceBuffer;
const Ptr = xv.Ptr;

const Layer = struct { ln1_w: Ptr, ln1_b: Ptr, ln2_w: Ptr, ln2_b: Ptr, ls1: Ptr, ls2: Ptr, w: [4]Ptr, b: [4]Ptr, fc1_w: Ptr, fc1_b: Ptr, fc2_w: Ptr, fc2_b: Ptr };

/// A picture's rows on the card: [tokens, text_hidden] BF16, the caller's to `free`.
pub const Rows = struct {
    buf: Buf,
    tokens: u32,

    pub fn free(r: *Rows) void {
        r.buf.free();
    }
};

pub const Tower = struct {
    gpa: std.mem.Allocator,
    ctx: *const xpu.Context,
    stream: xpu.Stream,
    g: xv.Geometry,
    grid: u32,
    k: V.Kernels,
    kept: std.ArrayList(Buf) = .empty,
    patch_w: Ptr,
    table: Ptr,
    cls: Ptr,
    cls_pos: Ptr,
    pre_w: Ptr,
    pre_b: Ptr,
    proj_in: Ptr,
    proj_out: Ptr,
    layers: []Layer,

    fn up(t: *Tower, bytes: []const u8) !Ptr {
        var b = try Buf.alloc(t.ctx, @max(bytes.len, 256));
        {
            errdefer b.free();
            try t.kept.append(t.gpa, b);
        }
        try b.upload(t.stream, 0, bytes);
        return b.ptr;
    }

    fn get(t: *Tower, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dims: []const usize) !Ptr {
        var nb: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&nb, fmt, args);
        return t.up((try ck.expect(name, .bf16, dims)).bytes);
    }

    /// Loads the tower's tensors from `ck` (opened with `Options.vision`); prepare's max_tokens bounds a picture.
    pub fn load(gpa: std.mem.Allocator, ctx: *const xpu.Context, stream: xpu.Stream, ck: *core.Checkpoint, v: config.Vision) !*Tower {
        const g = try xv.Geometry.fromConfig(v, 3 * v.patch * v.patch);
        const t = try gpa.create(Tower);
        // t.deinit frees t, so no errdefer for it once it is set up
        const k = V.Kernels.load(ctx, &images.inkling2_vision) catch |e| {
            gpa.destroy(t);
            return e;
        };
        t.* = .{ .gpa = gpa, .ctx = ctx, .stream = stream, .g = g, .grid = v.grid, .k = k, .patch_w = null, .table = null, .cls = null, .cls_pos = null, .pre_w = null, .pre_b = null, .proj_in = null, .proj_out = null, .layers = &.{} };
        errdefer t.deinit();
        const h: usize = g.hidden;
        const pre = "model.visual.backbone.";
        t.patch_w = try t.get(ck, pre ++ "embeddings.patch_embedding.weight", .{}, &.{ h, g.patch_width });
        t.table = try t.get(ck, pre ++ "embeddings.position_embedding", .{}, &.{ v.grid * v.grid, h });
        t.cls = try t.get(ck, pre ++ "embeddings.class_embedding", .{}, &.{h});
        t.cls_pos = try t.get(ck, pre ++ "embeddings.cls_position_embedding", .{}, &.{h});
        t.pre_w = try t.get(ck, pre ++ "ln_pre.weight", .{}, &.{h});
        t.pre_b = try t.get(ck, pre ++ "ln_pre.bias", .{}, &.{h});
        const mm: usize = g.merge * g.merge;
        t.proj_in = try t.get(ck, "model.visual.proj_in.weight", .{}, &.{ g.proj_hidden, mm * h });
        t.proj_out = try t.get(ck, "model.visual.proj_out.weight", .{}, &.{ g.text_hidden, g.proj_hidden });
        t.layers = try gpa.alloc(Layer, g.layers);
        for (t.layers, 0..) |*l, i| {
            l.ln1_w = try t.get(ck, pre ++ "layers.{d}.ln_1.weight", .{i}, &.{h});
            l.ln1_b = try t.get(ck, pre ++ "layers.{d}.ln_1.bias", .{i}, &.{h});
            l.ln2_w = try t.get(ck, pre ++ "layers.{d}.ln_2.weight", .{i}, &.{h});
            l.ln2_b = try t.get(ck, pre ++ "layers.{d}.ln_2.bias", .{i}, &.{h});
            l.ls1 = try t.get(ck, pre ++ "layers.{d}.ls_1.gamma", .{i}, &.{h});
            l.ls2 = try t.get(ck, pre ++ "layers.{d}.ls_2.gamma", .{i}, &.{h});
            inline for (.{ "q", "k", "v", "out" }, 0..) |w, j| {
                l.w[j] = try t.get(ck, pre ++ "layers.{d}.self_attn." ++ w ++ "_proj.weight", .{i}, &.{ h, h });
                l.b[j] = try t.get(ck, pre ++ "layers.{d}.self_attn." ++ w ++ "_proj.bias", .{i}, &.{h});
            }
            l.fc1_w = try t.get(ck, pre ++ "layers.{d}.mlp.c_fc.weight", .{i}, &.{ g.ff, h });
            l.fc1_b = try t.get(ck, pre ++ "layers.{d}.mlp.c_fc.bias", .{i}, &.{g.ff});
            l.fc2_w = try t.get(ck, pre ++ "layers.{d}.mlp.c_proj.weight", .{i}, &.{ h, g.ff });
            l.fc2_b = try t.get(ck, pre ++ "layers.{d}.mlp.c_proj.bias", .{i}, &.{h});
        }
        try stream.synchronize();
        return t;
    }

    /// A stream that does not drain keeps the weights and kernels: queued work may still read them.
    pub fn deinit(t: *Tower) void {
        if (!t.stream.drained()) return;
        for (t.kept.items) |*b| b.free();
        t.kept.deinit(t.gpa);
        t.gpa.free(t.layers);
        V.Kernels.unload(&t.k);
        t.gpa.destroy(t);
    }

    /// One picture's rows from its tower input (`pixels`: tokens x 4 patches x patch_width f32, from `prepare`).
    pub fn encode(t: *Tower, pixels: []const f32, gh: u32, gw: u32) !Rows {
        try dev.replay.healthy(); // its uploads go to the list straight, not through dev
        const g = t.g;
        const s = t.stream;
        const k = &t.k;
        const h: u32 = g.hidden;
        const hd = g.headDim();
        const tokens: u32 = std.math.mul(u32, gh, gw) catch return error.Inkling2ImageRows;
        const mm = g.merge * g.merge;
        const pn: u32 = std.math.mul(u32, tokens, mm) catch return error.Inkling2ImageRows;
        const sn = std.math.add(u32, pn, 1) catch return error.Inkling2ImageRows;
        if (pixels.len != @as(usize, pn) * g.patch_width) return error.Inkling2ImageRows;
        var scratch: std.ArrayList(Buf) = .empty;
        defer {
            if (s.drained()) for (scratch.items) |*b| b.free(); // else kept: queued work may still use them
            scratch.deinit(t.gpa);
        }
        const a = t.gpa;
        const taps = try a.alloc(u32, pn * 4);
        defer a.free(taps);
        const wts = try a.alloc(f32, pn * 4);
        defer a.free(wts);
        const cs = try a.alloc(f32, sn * hd);
        defer a.free(cs);
        const sin = try a.alloc(f32, sn * hd);
        defer a.free(sin);
        host.vision_tables.fill(gh, gw, hd, taps, wts, cs, sin);
        const tmp = struct {
            fn up(sc: *std.ArrayList(Buf), tw: *Tower, data: []const u8) !Buf {
                var b = try Buf.alloc(tw.ctx, @max(data.len, 256));
                {
                    errdefer b.free();
                    try sc.append(tw.gpa, b);
                }
                try b.upload(tw.stream, 0, data);
                return b;
            }
            fn alloc(sc: *std.ArrayList(Buf), tw: *Tower, n: usize) !Buf {
                var b = try Buf.alloc(tw.ctx, @max(n, 256));
                errdefer b.free();
                try sc.append(tw.gpa, b);
                return b;
            }
        };
        const px_f = try tmp.up(&scratch, t, std.mem.sliceAsBytes(pixels));
        const px_b = try tmp.alloc(&scratch, t, @as(usize, pn) * g.patch_width * 2);
        const pe = try tmp.alloc(&scratch, t, @as(usize, pn) * h * 2);
        var res = try tmp.alloc(&scratch, t, @as(usize, sn) * h * 2);
        var nrm = try tmp.alloc(&scratch, t, @as(usize, sn) * h * 2);
        const acc = try tmp.alloc(&scratch, t, @as(usize, sn) * @max(3 * h, g.ff) * 4);
        const q = try tmp.alloc(&scratch, t, @as(usize, g.heads) * sn * hd * 2);
        const kk = try tmp.alloc(&scratch, t, @as(usize, g.heads) * sn * hd * 2);
        const v = try tmp.alloc(&scratch, t, @as(usize, g.heads) * sn * hd * 2);
        const att = try tmp.alloc(&scratch, t, @as(usize, sn) * h * 2);
        const mid = try tmp.alloc(&scratch, t, @as(usize, sn) * g.ff * 2);
        const qc = try g.queryChunk(sn);
        const scores = try tmp.alloc(&scratch, t, @as(usize, g.heads) * qc * sn * 2);
        const p1 = try tmp.alloc(&scratch, t, @as(usize, tokens) * g.proj_hidden * 2);
        const d_taps = try tmp.up(&scratch, t, std.mem.sliceAsBytes(taps));
        const d_wts = try tmp.up(&scratch, t, std.mem.sliceAsBytes(wts));
        const d_cs = try tmp.up(&scratch, t, std.mem.sliceAsBytes(cs));
        const d_sn = try tmp.up(&scratch, t, std.mem.sliceAsBytes(sin));
        var out = try Buf.alloc(t.ctx, @max(@as(usize, tokens) * g.text_hidden * 2, 256));
        errdefer if (s.drained()) out.free();
        try V.pack(k, s, px_f.ptr, px_b.ptr, pn * g.patch_width);
        try V.gemm(k, s, px_b.ptr, t.patch_w, pe.ptr, pn, h, g.patch_width, g.patch_width, h, true);
        try V.embed(k, s, pe.ptr, t.table, d_taps.ptr, d_wts.ptr, t.cls, t.cls_pos, res.ptr, pn, h);
        try V.layerNorm(k, s, res.ptr, t.pre_w, t.pre_b, nrm.ptr, sn, h, g.eps);
        std.mem.swap(Buf, &res, &nrm);
        for (t.layers) |l| {
            try V.layerNorm(k, s, res.ptr, l.ln1_w, l.ln1_b, nrm.ptr, sn, h, g.eps);
            for (0..3) |wi| try V.gemm(k, s, nrm.ptr, l.w[wi], xv.at(acc.ptr, wi * h * 4), sn, h, h, h, 3 * h, false);
            try V.qkv(k, s, acc.ptr, .{ l.b[0], l.b[1], l.b[2] }, d_cs.ptr, d_sn.ptr, .{ q.ptr, kk.ptr, v.ptr }, sn, sn, 0, g);
            var q0: u32 = 0;
            while (q0 < sn) : (q0 += qc) try V.attend(k, s, q.ptr, kk.ptr, v.ptr, scores.ptr, att.ptr, sn, @min(qc, sn - q0), q0, g);
            try V.gemm(k, s, att.ptr, l.w[3], acc.ptr, sn, h, h, h, h, false);
            try V.residual(k, s, acc.ptr, l.b[3], l.ls1, res.ptr, sn, h);
            try V.layerNorm(k, s, res.ptr, l.ln2_w, l.ln2_b, nrm.ptr, sn, h, g.eps);
            try V.gemm(k, s, nrm.ptr, l.fc1_w, acc.ptr, sn, g.ff, h, h, g.ff, false);
            try V.biasGelu(k, s, acc.ptr, l.fc1_b, mid.ptr, sn, g.ff);
            try V.gemm(k, s, mid.ptr, l.fc2_w, acc.ptr, sn, h, g.ff, g.ff, h, false);
            try V.residual(k, s, acc.ptr, l.fc2_b, l.ls2, res.ptr, sn, h);
        }
        const merged: u32 = mm * h;
        try V.gemm(k, s, xv.at(res.ptr, h * 2), t.proj_in, p1.ptr, tokens, g.proj_hidden, merged, merged, g.proj_hidden, true);
        try V.geluRows(k, s, p1.ptr, tokens * g.proj_hidden);
        try V.gemm(k, s, p1.ptr, t.proj_out, out.ptr, tokens, g.text_hidden, g.proj_hidden, g.proj_hidden, g.text_hidden, true);
        try s.synchronize();
        return .{ .buf = out, .tokens = tokens };
    }
};
