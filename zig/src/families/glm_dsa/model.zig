//! GLM-5.3 on a pair of Macs: each layer's share of the weights, the vocabulary, a window's forward and the MTP head's.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const dg = @import("../../core/exlr8_dense_gpu.zig");
const pr = @import("../../core/pair.zig");
const cfg = @import("config.zig");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const ly = @import("layer.zig");
const wt = @import("weights.zig");
const w_exl3 = @import("weights_exl3.zig");
const df2 = @import("dflash2.zig");
const st = ex.safetensors;
const pack = ex.pack;
const Ref = kn.Ref;

pub const Vocab = struct {
    k: gpu.Packed,
    embed_fp8: u64 = 0,
    embed_scale: u64 = 0,
    embed_bf16: ?mtl.Buffer = null,
    groups: [1]gpu.Groups,
    norm: u64,
    /// This Mac's head rows [lo, hi).
    part: [2]u32,
};

/// The MTP head's input (enorm(embedding) | hnorm(hidden)) and the hidden rows it carries to the next draft.
pub const Head = struct {
    cat: mtl.Buffer,
    prev: mtl.Buffer,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    c: cfg.Config,
    K: ly.Kernels,
    layers: []ly.Layer,
    mtp: ?ly.Layer,
    vocab: Vocab,
    pair: ?*pr.Pair,
    is_exl3: bool = false,
    kv_fp8: bool = false,
    dflash: ?*df2.Drafter = null,
    /// This Mac's logits for a window, and the MTP head's buffers.
    logits: mtl.Buffer,
    head: Head,
    /// Bytes this Mac holds on the GPU (weights and caches), and the most it may.
    bytes: u64 = 0,
    limit: u64,
    device: mtl.Device,

    /// This rank's share of `dir`'s first `layers` layers (and the MTP layer), refused before passing `limit` bytes.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, c: cfg.Config, layers: u32, mtp: bool, context: u32, slots: u32, pair: ?*pr.Pair, limit: u64) !Model {
        if (layers == 0 or layers > c.layers) return error.BadGlmLayers;
        const is_exl3 = w_exl3.isExl3Checkpoint(gpa, io, dir);
        const kv_fp8 = is_exl3 and @import("sys").c.getenv("GLM_KV_BF16") == null;
        var m: Model = .{ .gpa = gpa, .c = c, .K = try ly.Kernels.load(gpa, device, &c), .layers = try gpa.alloc(ly.Layer, layers), .mtp = null, .vocab = undefined, .pair = pair, .is_exl3 = is_exl3, .kv_fp8 = kv_fp8, .logits = undefined, .head = undefined, .limit = limit, .device = device };
        var loaded_layers: usize = 0;
        errdefer {
            for (m.layers[0..loaded_layers]) |*l| l.deinit(gpa);
            gpa.free(m.layers);
            m.K.deinit();
        }
        if (is_exl3) {
            var ck = try w_exl3.ShardReader.open(gpa, io, dir);
            defer ck.deinit();
            for (m.layers, 0..) |*l, n| {
                l.* = try m.loadLayerExl3(device, &ck, @intCast(n), context, slots);
                loaded_layers += 1;
                ck.evictTouched();
                if ((n + 1) % 5 == 0 or n + 1 == layers) {
                    std.log.info("glm_dsa (EXL3): loaded {d}/{d} layers ({d:.1} GiB tracked, {d:.1} GiB Metal allocated)", .{ n + 1, layers, @as(f64, @floatFromInt(m.bytes)) / (1 << 30), @as(f64, @floatFromInt(device.allocated())) / (1 << 30) });
                }
            }
            const vl = try w_exl3.loadVocab(gpa, device, &ck, &m.c);
            ck.evictTouched();
            m.vocab = .{ .k = vl.k, .embed_bf16 = vl.embed_bf16, .groups = vl.groups, .norm = vl.norm, .part = vl.part };
            m.bytes += vl.embed_bf16.length();
        } else {
            const manifest_path = try std.fmt.allocPrint(gpa, "{s}/manifests/exlr8-manifest-home.json", .{dir});
            defer gpa.free(manifest_path);
            var manifest = try ex.manifest.Manifest.load(gpa, io, manifest_path);
            defer manifest.deinit();
            for (m.layers, 0..) |*l, n| {
                l.* = try m.loadLayer(io, device, dir, &manifest, @intCast(n), context, slots);
                loaded_layers += 1;
            }
            if (mtp and c.mtp > 0) m.mtp = try m.loadLayer(io, device, dir, &manifest, c.layers, context, slots);
            m.vocab = try loadVocab(gpa, io, device, dir, &m.c);
        }
        const R = gpu.max_rows;
        const n = m.vocab.part[1] - m.vocab.part[0];
        m.logits = try device.buffer(R * @as(usize, n) * 4, mtl.ResourceOptions.shared);
        const P = gpu.prompt_rows;
        m.head = .{ .cat = try device.buffer(P * 2 * @as(usize, c.hidden) * 4, mtl.ResourceOptions.shared), .prev = try device.buffer(P * @as(usize, c.hidden) * 4, mtl.ResourceOptions.shared) };
        m.bytes += m.vocab.k.bytes.length() + m.logits.length();
        return m;
    }

    fn loadLayerExl3(m: *Model, device: mtl.Device, ck: *w_exl3.ShardReader, n: u32, context: u32, slots: u32) !ly.Layer {
        var p = pack.Pack.init(m.gpa);
        defer p.deinit();
        var loaded = try w_exl3.loadLayer(device, ck, &m.c, n, &p);
        errdefer if (loaded.experts) |*x| x.deinit();
        const kv_row: u64 = if (m.kv_fp8) ly.Layer.kv_row_fp8 else ly.Layer.kv_row_bf16;
        const idx_row: u64 = if (m.kv_fp8) ly.Layer.idx_row_fp8 else ly.Layer.idx_row_bf16;
        const caches = @as(u64, slots) * context * (kv_row + if (loaded.w.full) idx_row else 0);
        const ex_bytes: u64 = if (loaded.experts) |*x| x.bytes() else 0;
        if (m.bytes + p.bytes.items.len + ex_bytes + caches > m.limit) {
            std.log.err("glm_dsa (EXL3): layer {d} would take this Mac past its load limit ({d:.1} of {d:.1} GiB)", .{ n, @as(f64, @floatFromInt(m.bytes + p.bytes.items.len + ex_bytes + caches)) / (1 << 30), @as(f64, @floatFromInt(m.limit)) / (1 << 30) });
            return error.OverLoadLimit;
        }
        const l = try ly.Layer.initWithExl3(m.gpa, device, loaded.w, loaded.experts, &p, slots, context, mtl.ResourceOptions.private, m.kv_fp8);
        m.bytes += l.k.bytes.length() + ex_bytes + l.cache.length() + if (l.index_cache) |b| b.length() else 0;
        return l;
    }

    fn loadLayer(m: *Model, io: std.Io, device: mtl.Device, dir: []const u8, manifest: *const ex.manifest.Manifest, n: u32, context: u32, slots: u32) !ly.Layer {
        var p = pack.Pack.init(m.gpa);
        defer p.deinit();
        var xl: ?ex.experts.Layer = if (m.c.isMoe(n)) try ex.experts.Layer.open(m.gpa, io, dir, @intCast(n)) else null;
        defer if (xl) |*x| x.closeCopied(io);
        const w = try wt.load(m.gpa, io, dir, &m.c, manifest, n, &p, if (xl) |*x| x else null);
        const caches = @as(u64, slots) * context * (576 + if (w.full) @as(u64, 128) else 0) * 2;
        if (m.device.allocated() + p.bytes.items.len + caches > m.limit) {
            std.log.err("glm_dsa: layer {d} would take this Mac past its load limit ({d:.1} of {d:.1} GB){s}", .{ n, @as(f64, @floatFromInt(m.device.allocated() + p.bytes.items.len + caches)) / 1e9, @as(f64, @floatFromInt(m.limit)) / 1e9, if (m.c.ranks == 1) "; set GLM_LOAD_LIMIT_GB to raise it" else "" });
            return error.OverLoadLimit;
        }
        const l = try ly.Layer.init(m.gpa, device, w, &p, slots, context, mtl.ResourceOptions.private);
        m.bytes += l.k.bytes.length() + l.cache.length() + if (l.index_cache) |b| b.length() else 0;
        return l;
    }

    fn loadVocab(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, c: *const cfg.Config) !Vocab {
        var f = try st.File.open(gpa, io, try std.fmt.allocPrint(gpa, "{s}/dense/exlr8-vocab.safetensors", .{dir}));
        defer f.closeCopied(io);
        var p = pack.Pack.init(gpa);
        defer p.deinit();
        const emb = try ex.dense.Matrix.get(&f, "embed_tokens");
        if (emb.record.format != .fp8_row or emb.record.in != c.hidden or emb.record.out != c.vocab) return error.UnsupportedGlmEmbedding;
        const part = c.vocabPart();
        var v: Vocab = .{ .k = undefined, .embed_fp8 = try p.vector(emb.data[0].bytes), .embed_scale = try p.vector(emb.data[1].bytes), .groups = undefined, .norm = try p.vector((f.get("norm.weight") orelse return error.MissingGlmTensor).bytes), .part = part };
        const head = try p.linear(try ex.dense.Matrix.get(&f, "lm_head"), .{ part[0], part[1] }, .{ 0, c.hidden });
        if (head != .rows) return error.UnsupportedGlmHead;
        v.k = try gpu.Packed.init(gpa, device, &p, &.{.{ .lo = head.rows.job, .hi = head.rows.job + 1 }}, &v.groups);
        return v;
    }

    pub fn glue(m: *const Model, x_stride: u32, y_stride: u32) kn.GlueArgs {
        return .{ .width = m.c.hidden, .x_stride = x_stride, .y_stride = y_stride, .eps = m.c.eps };
    }

    pub fn addRms(m: *const Model, e: mtl.ComputeEncoder, h: Ref, add: Ref, norm: Ref, y: Ref, rows: u32, part_stride: u32) void {
        const hid = m.c.hidden;
        if (m.pair) |p| {
            p.addRms(e, h, norm, y, rows, hid, m.c.eps);
        } else {
            kn.addRms(&m.K.k, e, h, add, norm, .{ .width = hid, .x_stride = hid, .y_stride = hid, .parts = 1, .part_stride = part_stride, .eps = m.c.eps }, y, rows);
        }
    }

    pub fn embedTokens(m: *const Model, e: mtl.ComputeEncoder, ids: Ref, h: Ref, rows: u32) void {
        const hid = m.c.hidden;
        const v = &m.vocab;
        if (v.embed_bf16) |bf| {
            kn.embedBf16(&m.K.k, e, ids, .{ .buf = bf }, m.glue(hid, hid), h, rows);
        } else {
            kn.embed(&m.K.k, e, ids, v.k.at(v.embed_fp8), v.k.at(v.embed_scale), m.glue(hid, hid), h, rows);
        }
    }

    /// One decoder layer: attention, the exchange (or local add), the MLP or the experts, into `next`'s norm.
    fn layer(m: *Model, L: *const ly.Layer, s: *const gpu.Scratch, e: mtl.ComputeEncoder, rows: u32, last_pos: u32, next: Ref) !void {
        const hid = m.c.hidden;
        const o_attn: Ref = if (m.pair) |p| p.part() else .{ .buf = s.y };
        try ly.attention(&m.K, L, s, e, &m.c, rows, last_pos, null, .{ .buf = s.x }, o_attn);
        e.barrier();
        m.addRms(e, .{ .buf = s.h }, .{ .buf = s.y }, L.k.at(L.w.post_norm), .{ .buf = s.x }, rows, gpu.max_rows * hid);
        e.barrier();
        const o: Ref = if (m.pair) |p| p.part() else .{ .buf = s.y };
        switch (L.w.mlp) {
            .moe => {
                try ly.route(&m.K, L, s, e, &m.c, rows, .{ .buf = s.x }, null, null);
                try ly.expertsGpu(&m.K, L, s, e, &m.c, rows, o);
            },
            .exl3_moe => {
                try ly.routeAndExpertsExl3(&m.K, L, s, e, &m.c, rows, .{ .buf = s.x }, o);
            },
            .dense => try ly.denseMlp(&m.K, L, s, e, &m.c, rows, .{ .buf = s.x }, o),
        }
        e.barrier();
        m.addRms(e, .{ .buf = s.h }, .{ .buf = s.y }, next, .{ .buf = s.x }, rows, gpu.max_rows * hid);
        e.barrier();
    }

    /// The window's rows through every backbone layer: s.h the last hidden state, s.x it after the final norm.
    pub fn backbone(m: *Model, s: *const gpu.Scratch, e: mtl.ComputeEncoder, rows: u32, last_pos: u32, ids: Ref) !void {
        const hid = m.c.hidden;
        const v = &m.vocab;
        m.embedTokens(e, ids, .{ .buf = s.h }, rows);
        e.barrier();
        const L0 = &m.layers[0];
        kn.addRms(&m.K.k, e, .{ .buf = s.h }, .{ .buf = s.y }, L0.k.at(L0.w.in_norm), m.glue(hid, hid), .{ .buf = s.x }, rows);
        e.barrier();
        for (m.layers, 0..) |*L, i| {
            const next = if (i + 1 < m.layers.len) m.layers[i + 1].k.at(m.layers[i + 1].w.in_norm) else v.k.at(v.norm);
            try m.layer(L, s, e, rows, last_pos, next);
            if (m.dflash) |df| {
                df.captureTap(e, i, .{ .buf = s.h }, df.win_taps, rows);
            }
        }
    }

    /// Each row's next token over the vocabulary from normed rows `x` (1-16; pair halves or one Mac) into `picks`.
    pub fn pick(m: *Model, e: mtl.ComputeEncoder, x: Ref, rows: u32, picks: Ref) !void {
        const v = &m.vocab;
        const n = v.part[1] - v.part[0];
        try ly.projectDense(&m.K, e, x, &v.k, v.groups[0], .{ .buf = m.logits }, rows, m.c.hidden, n, true);
        e.barrier();
        if (m.pair) |p| {
            p.argmax(e, .{ .buf = m.logits }, n, v.part[0], n, rows, picks);
        } else {
            kn.argmax1(&m.K.k, e, .{ .buf = m.logits }, n, rows, picks);
        }
        e.barrier();
    }

    /// The MTP layer on token ids[r] and row r of `hidden`: s.h its output (the next draft's), s.x that normed.
    pub fn draft(m: *Model, s: *const gpu.Scratch, e: mtl.ComputeEncoder, rows: u32, last_pos: u32, ids: Ref, hidden: Ref) !void {
        const L = &(m.mtp orelse return error.NoMtpHead);
        const t = L.w.mtp.?;
        const hid = m.c.hidden;
        m.embedTokens(e, ids, .{ .buf = s.h }, rows);
        e.barrier();
        kn.addRms(&m.K.k, e, .{ .buf = s.h }, .{ .buf = s.y }, L.k.at(t.enorm), m.glue(hid, 2 * hid), .{ .buf = m.head.cat }, rows);
        kn.addRms(&m.K.k, e, hidden, .{ .buf = s.y }, L.k.at(t.hnorm), m.glue(hid, 2 * hid), .{ .buf = m.head.cat, .off = hid * 4 }, rows);
        e.barrier();
        try ly.linear(&m.K, L, e, t.eh, L.groups[ly.Layer.eh_g], .{ .buf = m.head.cat }, 2 * hid, .{ .buf = s.rot }, .{ .buf = s.h }, hid, rows);
        e.barrier();
        kn.addRms(&m.K.k, e, .{ .buf = s.h }, .{ .buf = s.y }, L.k.at(L.w.in_norm), m.glue(hid, hid), .{ .buf = s.x }, rows);
        e.barrier();
        try m.layer(L, s, e, rows, last_pos, L.k.at(t.head_norm));
    }

    pub fn deinit(m: *Model) void {
        for (m.layers) |*l| l.deinit(m.gpa);
        m.gpa.free(m.layers);
        if (m.mtp) |*l| l.deinit(m.gpa);
        if (m.vocab.embed_bf16) |bf| bf.deinit();
        m.vocab.k.deinit(m.gpa);
        m.logits.deinit();
        m.head.cat.deinit();
        m.head.prev.deinit();
        m.K.deinit();
    }
};
