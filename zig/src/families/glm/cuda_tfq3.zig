//! GLM TFQ3/TFQ4 (2..5-bit 2D-FWHT) CUDA loader supporting TP=1/2/4/8: dense, MoE, BF16/FP8 residuals, MTP.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");
const shard = @import("cuda_shard.zig");
const weights = @import("cuda_weights.zig");
const kda_block = @import("cuda_kda_block.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const sparse = @import("cuda_sparse.zig");
const mlp = @import("cuda_mlp.zig");
const moe = @import("cuda_moe.zig");
const q4 = @import("cuda_q4.zig");
const b16 = @import("cuda_b16.zig");
const projection = @import("cuda_proj.zig");
const glue = @import("cuda_glue.zig");
const deq = @import("cuda_tfq3_dequant.zig");
const tfq5_mod = @import("cuda_tfq5.zig");

const tp = cuda.tfq3_format.tfq_tp;
const bf16f = deq.bf16f;
const uploadBuf = deq.uploadBuf;
const uploadF32 = deq.uploadF32;
const uploadF32Slice = deq.uploadF32Slice;
const uploadNorm = deq.uploadNorm;
const dequantToBf16 = deq.dequantToBf16;
const stackDequant = deq.stackDequant;
const stackDequantSliced = deq.stackDequantSliced;
const tryLoadFp8gSlice = deq.tryLoadFp8gSlice;

/// Draft vocabulary projection shared by MTP and DFlash2: Q4 (NVFP4/EXL3), TFQ3, TFQ5, or BF16 lm_head.
pub const DraftHead = union(enum) {
    q4: q4.Q4,
    tfq3: cuda.tfq3.DenseWeight,
    tfq5: cuda.tfq5.DenseWeight,
    bf16: struct { w: u64, n: usize, k: usize },

    pub fn outputs(h: DraftHead) usize {
        return switch (h) {
            .q4 => |q| q.n,
            .tfq3 => |w| w.n,
            .tfq5 => |w| w.n,
            .bf16 => |b| b.n,
        };
    }

    pub fn project(h: DraftHead, set: glue.Set, q4k: *const q4.Kernels, tfq3k: ?*const cuda.tfq3.Kernels, stream: cuda.Stream, x: u64, xs: u64, out: u64, rows: usize) !void {
        switch (h) {
            .q4 => |q| {
                var r0: usize = 0;
                while (r0 < rows) : (r0 += 16) {
                    const take = @min(16, rows - r0);
                    try q4.matmul(q4k, stream, x + r0 * q.k * 2, q.k, xs + r0 * (q.k / 64) * 4, q, out + r0 * q.n * 2, take);
                }
            },
            .tfq3 => |w| {
                const tk = tfq3k orelse return error.FormatNotLoaded;
                try tk.dense(stream, w, x, w.k, out, w.n, rows, false);
            },
            .tfq5 => |w| {
                const tk = set.tfq5 orelse return error.FormatNotLoaded;
                try tk.dense(stream, w, x, w.k, out, w.n, rows, false, false, set.tfq5_prefill);
            },
            .bf16 => |b| {
                try b16.matmul(set, stream, x, b.k, b.w, out, 0, rows, b.n, b.k, false);
            },
        }
    }
};

/// Returns true if `dir` has `pw_v3_tables.bin` and a valid `nonmoe.tffpw` (`TFPN` v3) shard with records.
pub fn hasNonMoe(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    return cuda.tfq3_format.hasTables(gpa, io, dir) and
        cuda.tfq3_format.hasRecords(gpa, io, dir, "nonmoe.tffpw", cuda.tfq3_format.magic_tfpn);
}

/// Returns true if `dir` is a GLM TFQ3/TFQ4/TFQ5 checkpoint (`pw_v*_tables.bin` plus `.tffpw`/`.tffp5` shards).
pub fn isTfq3(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    if (tfq5_mod.isTfq5(gpa, io, dir)) return true;
    const has_tbl = cuda.tfq3_format.hasTables(gpa, io, dir) or cuda.tfq3_format.hasTfq4Tables(gpa, io, dir);
    return has_tbl and
        (cuda.tfq3_format.hasRecords(gpa, io, dir, "nonmoe.tffpw", cuda.tfq3_format.magic_tfpn) or
            cuda.tfq3_format.hasAnyTfpw(gpa, io, dir));
}

/// Validates that a GLM TP share satisfies 128-block alignment on all TFQ axes and even expert sharding.
pub fn validateTfqShare(c: cfg.Config, share: shard.Share) !void {
    if (share.world == 1) return;
    const w32: u32 = std.math.cast(u32, share.world) orelse return error.UnalignedTpShard;
    const r32: u32 = std.math.cast(u32, share.rank) orelse return error.UnalignedTpShard;
    _ = try tp.computeExpertRange(c.experts, w32, r32);
    if (c.kda_heads > 0) {
        _ = try tp.validateAlignedSlice(c.kda_heads * c.kda_dim, @intCast(share.kda.lo * c.kda_dim), @intCast(share.kda.len() * c.kda_dim));
    }
    const qh = c.nope + c.rope;
    _ = try tp.validateAlignedSlice(c.mla_heads * qh, @intCast(share.mla.lo * qh), @intCast(share.mla.len() * qh));
    _ = try tp.validateAlignedSlice(c.mla_heads * c.v_dim, @intCast(share.mla.lo * c.v_dim), @intCast(share.mla.len() * c.v_dim));
    _ = try tp.validateAlignedSlice(c.dense_inter, @intCast(share.dense.lo), @intCast(share.dense.len()));
    _ = try tp.validateAlignedSlice(c.shared_inter, @intCast(share.shared.lo), @intCast(share.shared.len()));
    _ = try tp.validateAlignedSlice(c.vocab, @intCast(share.vocab.lo), @intCast(share.vocab.len()));
}

/// Device buffers owning optional TFQ3/TFQ4/TFQ5 tables, dense stores, and rank-sliced MoE layers.
pub const Store = struct {
    tables: cuda.DeviceBuffer,
    tables4: ?cuda.tfq4.UploadedTables = null,
    nonmoe: ?cuda.tfq3.TfpnStore = null,
    nonmoe_path: ?[]u8 = null,
    row_tp_bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    layers: std.ArrayList(cuda.tfq3.OwnedMoeLayer) = .empty,
    tfq5: ?tfq5_mod.Store5 = null,
    residual_group_size: usize = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8) !*Store {
        try cuda.tfq3_format.row_signs.glmNonMoeDirectory(io, dir);
        const s = try gpa.create(Store);
        errdefer gpa.destroy(s);
        var tables: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        if (cuda.tfq3_format.hasTables(gpa, io, dir)) {
            tables = try cuda.tfq3.uploadTables(gpa, io, d, dir);
        }
        errdefer tables.free();
        var tables4 = try cuda.tfq4.uploadTablesOptional(gpa, io, d, dir);
        errdefer if (tables4) |*t4| t4.free();
        var st5: ?tfq5_mod.Store5 = if (tfq5_mod.isTfq5(gpa, io, dir)) try tfq5_mod.Store5.open(gpa, io, d, dir) else null;
        errdefer if (st5) |*x| x.deinit(gpa);
        if (tables.ptr == 0 and tables4 == null and st5 == null) return error.MissingTfq3Tables;
        var nonmoe: ?cuda.tfq3.TfpnStore = null;
        var nonmoe_path: ?[]u8 = null;
        errdefer if (nonmoe_path) |p| gpa.free(p);
        if (tables.ptr != 0 and hasNonMoe(gpa, io, dir)) {
            nonmoe = try cuda.tfq3.TfpnStore.loadFileWithTables(gpa, io, d, dir, "nonmoe.tffpw", tables.ptr);
            nonmoe_path = try std.fs.path.join(gpa, &.{ dir, "nonmoe.tffpw" });
        }
        s.* = .{ .tables = tables, .tables4 = tables4, .nonmoe = nonmoe, .nonmoe_path = nonmoe_path, .tfq5 = st5 };
        return s;
    }

    pub fn openRouted(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8) !*Store {
        const s = try gpa.create(Store);
        errdefer gpa.destroy(s);
        const tables = try cuda.tfq3.uploadTables(gpa, io, d, dir);
        s.* = .{ .tables = tables };
        return s;
    }

    pub fn loadMoePart(s: *Store, gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, i: u32, experts: u32, cut: cuda.tfq3_partition.Cut) !cuda.tfq3.MoeLayer {
        var buf: [32]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "layer_{d:0>2}.tffpw", .{i});
        const path = try std.fs.path.join(gpa, &.{ dir, name });
        defer gpa.free(path);
        var owned = try cuda.tfq3_partition_upload.load(gpa, io, d, path, s.tables.ptr, cut, experts, i);
        errdefer owned.deinit();
        try s.layers.append(gpa, owned);
        return owned.layer;
    }

    pub fn findOptional(s: *const Store, name: []const u8, n: usize, k: usize) !?cuda.tfq3.DenseWeight {
        const nm = if (s.nonmoe) |*store| store else return null;
        const w = nm.find(name) orelse return null;
        if (w.n != n or w.k != k) return error.Tfq3Shape;
        return w;
    }

    /// Zero-copy 128-aligned Col-TP slice `[r_lo, r_hi)` of a `nonmoe.tffpw` tensor.
    pub fn findRowSlice(s: *const Store, name: []const u8, full_n: usize, k: usize, r_lo: usize, r_hi: usize) !?cuda.tfq3.DenseWeight {
        const w = (try s.findOptional(name, full_n, k)) orelse return null;
        if (r_lo == 0 and r_hi == full_n) return w;
        return try w.sliceRows(@intCast(r_lo), @intCast(r_hi - r_lo));
    }

    /// Native 128-aligned Row-TP slice `[0..n, c_lo..c_hi)` of a `nonmoe.tffpw` tensor.
    pub fn findColSlice(
        s: *Store,
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        name: []const u8,
        n: usize,
        full_k: usize,
        c_lo: usize,
        c_hi: usize,
    ) !?cuda.tfq3.DenseWeight {
        const w = (try s.findOptional(name, n, full_k)) orelse return null;
        if (c_lo == 0 and c_hi == full_k) return w;
        const path = s.nonmoe_path orelse return null;
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const stat = try f.stat(io);
        const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq3Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        defer map.destroy(io);
        const parsed = try cuda.tfq3_format.validateTfpn(map.memory);
        const want = cuda.tfq3_format.canonicalName(name);
        for (parsed.metas) |*m| {
            if (!std.mem.eql(u8, cuda.tfq3_format.canonicalName(m.nameSlice()), want)) continue;
            var res = try cuda.tfq3_tp.uploadTfpnTensorRowSlice(gpa, d, map.memory, parsed, m, s.tables.ptr, @intCast(c_lo), @intCast(c_hi - c_lo));
            errdefer {
                res.w_buf.free();
                res.s_buf.free();
            }
            try s.row_tp_bufs.append(gpa, res.w_buf);
            try s.row_tp_bufs.append(gpa, res.s_buf);
            return res.weight;
        }
        return null;
    }

    pub fn loadMoeLayer(s: *Store, gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, i: u32, experts: u32, hidden: u32, inter: u32, world: u32, rank: u32) !cuda.tfq3.MoeLayer {
        var name_buf: [32]u8 = undefined;
        const fname = try std.fmt.bufPrint(&name_buf, "layer_{d:0>2}.tffpw", .{i});
        const path = try std.fs.path.join(gpa, &.{ dir, fname });
        defer gpa.free(path);
        const t4_ptr: u64 = if (s.tables4) |t4| t4.lutPtr() else 0;
        const t4_kind: u32 = if (s.tables4) |t4| t4.table_kind else 0;
        var owned = try cuda.tfq3_tp.uploadTfpwLayerExpertSlice(gpa, io, d, path, s.tables.ptr, t4_ptr, t4_kind, experts, hidden, inter, i, world, rank);
        errdefer owned.deinit();
        try s.layers.append(gpa, owned);
        return owned.layer;
    }

    pub fn deinit(s: *Store, gpa: std.mem.Allocator) void {
        if (s.tfq5) |*x| x.deinit(gpa);
        for (s.layers.items) |*l| l.deinit();
        s.layers.deinit(gpa);
        for (s.row_tp_bufs.items) |*b| b.free();
        s.row_tp_bufs.deinit(gpa);
        if (s.nonmoe_path) |p| gpa.free(p);
        if (s.nonmoe) |*nm| nm.deinit();
        if (s.tables4) |*t4| t4.free();
        s.tables.free();
        gpa.destroy(s);
    }
};

pub fn checkedRouterWeight(t: core.checkpoint.Tensor, experts: usize, hidden: usize) !core.checkpoint.Tensor {
    if (!t.is(.bf16, &.{ experts, hidden })) return error.UnexpectedTensor;
    return t;
}

pub fn checkedRouterBias(t: core.checkpoint.Tensor, experts: usize) !core.checkpoint.Tensor {
    if ((t.dtype != .f32 and t.dtype != .bf16) or t.numel() != experts) return error.UnexpectedTensor;
    return t;
}

/// Loads sliced `[r_lo..r_hi, c_lo..c_hi)` projection: TFQ3 from `nonmoe.tffpw`, else FP8G, else BF16.
fn loadProjSlice(
    w: *weights.Weights,
    io: std.Io,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    st: *Store,
    tools: weights.Tools,
    tfq3_name: ?[]const u8,
    ck_mod: []const u8,
    full_rows: usize,
    full_cols: usize,
    r_lo: usize,
    r_hi: usize,
    c_lo: usize,
    c_hi: usize,
) !projection.Proj {
    if (tfq3_name) |name| {
        if (c_lo == 0 and c_hi == full_cols) {
            if (st.tfq5) |*s5| if (try s5.findRowSlice(name, full_rows, full_cols, r_lo, r_hi)) |dw| return .{ .tfq5 = dw };
            if (try st.findRowSlice(name, full_rows, full_cols, r_lo, r_hi)) |dw| return .{ .tfq3 = dw };
        } else if (r_lo == 0 and r_hi == full_rows) {
            if (st.tfq5) |*s5| if (try s5.findColSlice(w.gpa, io, d, name, full_rows, full_cols, c_lo, c_hi)) |dw| return .{ .tfq5 = dw };
            if (try st.findColSlice(w.gpa, io, d, name, full_rows, full_cols, c_lo, c_hi)) |dw| return .{ .tfq3 = dw };
        }
    }
    if (try tryLoadFp8gSlice(w, d, ck, tools, ck_mod, full_rows, full_cols, r_lo, r_hi, c_lo, c_hi)) |fp8_w| {
        return .{ .fp8g = fp8_w };
    }
    const parts = [_]deq.SlicePart{.{ .mod = ck_mod, .full_rows = full_rows, .r_lo = r_lo, .r_hi = r_hi }};
    return .{ .bf16 = try stackDequantSliced(w, d, ck, &parts, 0, full_cols, c_lo, c_hi) };
}

fn ropeInv(w: *weights.Weights, d: *const cuda.Driver) !u64 {
    const c = &w.config;
    if (c.rope == 0) return 0;
    if (w.rope_inv != 0) return w.rope_inv;
    if (c.rope != cuda.mla.rope_width) return error.UnexpectedTensor;
    const f = cuda.mla.ropeFreqs(c.rope_theta);
    w.rope_inv = try uploadBuf(w, d, std.mem.sliceAsBytes(&f));
    return w.rope_inv;
}

fn loadHc(w: *weights.Weights, d: *const cuda.Driver, ck: *core.Checkpoint, pfx: []const u8, i: u32, comptime site: []const u8) !weights.Hc {
    var b: [192]u8 = undefined;
    const f = try uploadBuf(w, d, (try ck.get(try std.fmt.bufPrint(&b, "{s}layers.{d}.hc_" ++ site ++ "_fn", .{ pfx, i }))).bytes);
    const base = try uploadF32(w, d, try ck.get(try std.fmt.bufPrint(&b, "{s}layers.{d}.hc_" ++ site ++ "_base", .{ pfx, i })));
    const scale = try uploadF32(w, d, try ck.get(try std.fmt.bufPrint(&b, "{s}layers.{d}.hc_" ++ site ++ "_scale", .{ pfx, i })));
    return .{ .fn_w = f, .base = base, .scale = scale };
}

fn loadKda(w: *weights.Weights, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, st: *Store, tools: weights.Tools, pfx: []const u8, i: u32) !kda_block.Layer {
    const c = &w.config;
    const hs = w.share.kda;
    const dk: usize = c.kda_dim;
    const all: usize = c.kda_heads * dk;
    const r_lo = hs.lo * dk;
    const r_hi = hs.hi * dk;
    const r_len = r_hi - r_lo;
    var b: [6][192]u8 = undefined;
    const q5 = if (st.tfq5) |*s5| try s5.findRowSlice(try std.fmt.bufPrint(&b[0], "layers.{d}.self_attn.q_proj", .{i}), all, c.hidden, r_lo, r_hi) else null;
    const k5 = if (st.tfq5) |*s5| try s5.findRowSlice(try std.fmt.bufPrint(&b[1], "layers.{d}.self_attn.k_proj", .{i}), all, c.hidden, r_lo, r_hi) else null;
    const v5 = if (st.tfq5) |*s5| try s5.findRowSlice(try std.fmt.bufPrint(&b[2], "layers.{d}.self_attn.v_proj", .{i}), all, c.hidden, r_lo, r_hi) else null;
    const tq = try st.findRowSlice(try std.fmt.bufPrint(&b[0], "layers.{d}.self_attn.q_proj", .{i}), all, c.hidden, r_lo, r_hi);
    const tk = try st.findRowSlice(try std.fmt.bufPrint(&b[1], "layers.{d}.self_attn.k_proj", .{i}), all, c.hidden, r_lo, r_hi);
    const tv = try st.findRowSlice(try std.fmt.bufPrint(&b[2], "layers.{d}.self_attn.v_proj", .{i}), all, c.hidden, r_lo, r_hi);
    const proj: kda_block.In = if (q5 != null and k5 != null and v5 != null) blk: {
        const parts = [_]deq.SlicePart{
            .{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.f_a_proj", .{ pfx, i }), .full_rows = dk, .r_lo = 0, .r_hi = dk },
            .{ .mod = try std.fmt.bufPrint(&b[1], "{s}layers.{d}.self_attn.g_a_proj", .{ pfx, i }), .full_rows = dk, .r_lo = 0, .r_hi = dk },
            .{ .mod = try std.fmt.bufPrint(&b[2], "{s}layers.{d}.self_attn.b_proj", .{ pfx, i }), .full_rows = c.kda_heads, .r_lo = hs.lo, .r_hi = hs.hi },
        };
        break :blk .{ .tfq5_split = .{ .q = q5.?, .k = k5.?, .v = v5.?, .rest = try stackDequantSliced(w, d, ck, &parts, 0, c.hidden, 0, c.hidden) } };
    } else if (tq != null and tk != null and tv != null) blk: {
        const parts = [_]deq.SlicePart{
            .{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.f_a_proj", .{ pfx, i }), .full_rows = dk, .r_lo = 0, .r_hi = dk },
            .{ .mod = try std.fmt.bufPrint(&b[1], "{s}layers.{d}.self_attn.g_a_proj", .{ pfx, i }), .full_rows = dk, .r_lo = 0, .r_hi = dk },
            .{ .mod = try std.fmt.bufPrint(&b[2], "{s}layers.{d}.self_attn.b_proj", .{ pfx, i }), .full_rows = c.kda_heads, .r_lo = hs.lo, .r_hi = hs.hi },
        };
        const rest = try stackDequantSliced(w, d, ck, &parts, 0, c.hidden, 0, c.hidden);
        break :blk .{ .tfq3_split = .{ .q = tq.?, .k = tk.?, .v = tv.?, .rest = rest } };
    } else blk: {
        const parts = [_]deq.SlicePart{
            .{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.q_proj", .{ pfx, i }), .full_rows = all, .r_lo = r_lo, .r_hi = r_hi },
            .{ .mod = try std.fmt.bufPrint(&b[1], "{s}layers.{d}.self_attn.k_proj", .{ pfx, i }), .full_rows = all, .r_lo = r_lo, .r_hi = r_hi },
            .{ .mod = try std.fmt.bufPrint(&b[2], "{s}layers.{d}.self_attn.v_proj", .{ pfx, i }), .full_rows = all, .r_lo = r_lo, .r_hi = r_hi },
            .{ .mod = try std.fmt.bufPrint(&b[3], "{s}layers.{d}.self_attn.f_a_proj", .{ pfx, i }), .full_rows = dk, .r_lo = 0, .r_hi = dk },
            .{ .mod = try std.fmt.bufPrint(&b[4], "{s}layers.{d}.self_attn.g_a_proj", .{ pfx, i }), .full_rows = dk, .r_lo = 0, .r_hi = dk },
            .{ .mod = try std.fmt.bufPrint(&b[5], "{s}layers.{d}.self_attn.b_proj", .{ pfx, i }), .full_rows = c.kda_heads, .r_lo = hs.lo, .r_hi = hs.hi },
        };
        break :blk .{ .bf16 = try stackDequantSliced(w, d, ck, &parts, kda_block.rowWidth(hs.len()), c.hidden, 0, c.hidden) };
    };
    const o = try loadProjSlice(w, io, d, ck, st, tools, try std.fmt.bufPrint(&b[0], "layers.{d}.self_attn.o_proj", .{i}), try std.fmt.bufPrint(&b[1], "{s}layers.{d}.self_attn.o_proj", .{ pfx, i }), c.hidden, all, 0, c.hidden, r_lo, r_hi);
    const fb_p = [_]deq.SlicePart{.{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.f_b_proj", .{ pfx, i }), .full_rows = all, .r_lo = r_lo, .r_hi = r_hi }};
    const fb = try stackDequantSliced(w, d, ck, &fb_p, 0, dk, 0, dk);
    const gb_p = [_]deq.SlicePart{.{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.g_b_proj", .{ pfx, i }), .full_rows = all, .r_lo = r_lo, .r_hi = r_hi }};
    const gb = try stackDequantSliced(w, d, ck, &gb_p, 0, dk, 0, dk);
    var conv_host = try w.gpa.alloc(f32, 3 * r_len * c.conv);
    defer w.gpa.free(conv_host);
    inline for (.{ "q", "k", "v" }, 0..) |ch, ci| {
        const t = try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn." ++ ch ++ "_conv1d.weight", .{ pfx, i }));
        if (t.numel() != all * c.conv) return error.UnexpectedTensor;
        const dst = conv_host[ci * r_len * c.conv ..][0 .. r_len * c.conv];
        const elem_lo = r_lo * c.conv;
        if (t.dtype == .f32) {
            @memcpy(std.mem.sliceAsBytes(dst), t.bytes[elem_lo * 4 ..][0 .. dst.len * 4]);
        } else if (t.dtype == .bf16) {
            for (dst, 0..) |*o_, idx| o_.* = bf16f(std.mem.readInt(u16, t.bytes[2 * (elem_lo + idx) ..][0..2], .little));
        } else return error.UnexpectedTensor;
    }
    const conv_w = try uploadBuf(w, d, std.mem.sliceAsBytes(conv_host));
    const a_log = try uploadF32Slice(w, d, try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.A_log", .{ pfx, i })), hs.lo, hs.hi);
    const dt_bias = try uploadF32Slice(w, d, try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.dt_bias", .{ pfx, i })), r_lo, r_hi);
    const o_norm = try uploadBuf(w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.o_norm.weight", .{ pfx, i }))).bytes);
    return .{ .proj = proj, .fb = fb, .gb = gb, .o = o, .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .norm_w = o_norm, .eps = c.eps, .lower = c.lower_bound, .heads = hs.len(), .dims = c.hidden };
}

fn loadDsa(w: *weights.Weights, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, st: *Store, tools: weights.Tools, pfx: []const u8, i: u32, use_tfq3: bool) !dsa_block.Layer {
    const c = &w.config;
    const hs = w.share.mla;
    const h: usize = hs.len();
    const full_h: usize = c.mla_heads;
    const qk: usize = c.nope;
    const qh: usize = qk + c.rope;
    const lw: usize = c.kv_lora;
    const dv: usize = c.v_dim;
    var b: [2][192]u8 = undefined;
    const m_qa = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.q_a_proj", .{ pfx, i });
    const m_kva = try std.fmt.bufPrint(&b[1], "{s}layers.{d}.self_attn.kv_a_proj_with_mqa", .{ pfx, i });
    const proj_ptr = try stackDequant(w, d, ck, &.{ m_qa, m_kva }, &.{ c.q_lora, c.latentRow() }, c.hidden);
    const q_norm = try uploadBuf(w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.q_a_layernorm.weight", .{ pfx, i }))).bytes);
    const kv_norm = try uploadBuf(w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.kv_a_layernorm.weight", .{ pfx, i }))).bytes);
    const q_b = try loadProjSlice(w, io, d, ck, st, tools, if (use_tfq3) try std.fmt.bufPrint(&b[0], "layers.{d}.self_attn.q_b_proj", .{i}) else null, try std.fmt.bufPrint(&b[1], "{s}layers.{d}.self_attn.q_b_proj", .{ pfx, i }), full_h * qh, c.q_lora, hs.lo * qh, hs.hi * qh, 0, c.q_lora);
    const o = try loadProjSlice(w, io, d, ck, st, tools, if (use_tfq3) try std.fmt.bufPrint(&b[0], "layers.{d}.self_attn.o_proj", .{i}) else null, try std.fmt.bufPrint(&b[1], "{s}layers.{d}.self_attn.o_proj", .{ pfx, i }), c.hidden, full_h * dv, 0, c.hidden, hs.lo * dv, hs.hi * dv);
    var wk: u64 = 0;
    var wv: u64 = 0;
    if (ck.has(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.embed_q.weight", .{ pfx, i }))) {
        const eq = try dequantToBf16(w.gpa, ck, try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.embed_q", .{ pfx, i }), full_h * lw, qk);
        defer w.gpa.free(eq);
        const wk_h = try w.gpa.alloc(u16, h * qk * lw);
        defer w.gpa.free(wk_h);
        for (0..h) |hi| for (0..qk) |r| for (0..lw) |col| {
            wk_h[(hi * qk + r) * lw + col] = eq[((hs.lo + hi) * lw + col) * qk + r];
        };
        wk = try uploadBuf(w, d, std.mem.sliceAsBytes(wk_h));
        const uo = try dequantToBf16(w.gpa, ck, try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.unembed_out", .{ pfx, i }), full_h * dv, lw);
        defer w.gpa.free(uo);
        wv = try uploadBuf(w, d, std.mem.sliceAsBytes(uo[hs.lo * dv * lw ..][0 .. h * dv * lw]));
    } else {
        const kvb = try dequantToBf16(w.gpa, ck, try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.kv_b_proj", .{ pfx, i }), full_h * (qk + dv), lw);
        defer w.gpa.free(kvb);
        const wk_h = try w.gpa.alloc(u16, h * qk * lw);
        defer w.gpa.free(wk_h);
        const wv_h = try w.gpa.alloc(u16, h * dv * lw);
        defer w.gpa.free(wv_h);
        for (0..h) |hi| {
            const gh = hs.lo + hi;
            @memcpy(wk_h[hi * qk * lw ..][0 .. qk * lw], kvb[gh * (qk + dv) * lw ..][0 .. qk * lw]);
            @memcpy(wv_h[hi * dv * lw ..][0 .. dv * lw], kvb[(gh * (qk + dv) + qk) * lw ..][0 .. dv * lw]);
        }
        wk = try uploadBuf(w, d, std.mem.sliceAsBytes(wk_h));
        wv = try uploadBuf(w, d, std.mem.sliceAsBytes(wv_h));
    }
    const inv = try ropeInv(w, d);
    const index: dsa_block.Index = if (c.shared.isSet(i)) blk: {
        const g: sparse.Geometry = .{ .pool = c.kpool, .topk = c.i_topk / c.kpool };
        break :blk .{ .kw = .{ .bf16 = 0 }, .gate = 0, .ln_w = 0, .ln_b = 0, .ape = 0, .qb = .{ .bf16 = 0 }, .heads = c.i_heads, .d = c.i_dim, .geom = g, .own = false, .apart = true };
    } else blk: {
        const m_wk = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.indexer.wk", .{ pfx, i });
        const m_wp = try std.fmt.bufPrint(&b[1], "{s}layers.{d}.self_attn.indexer.weights_proj", .{ pfx, i });
        const kw = try stackDequant(w, d, ck, &.{ m_wk, m_wp }, &.{ c.i_dim, c.i_heads }, c.hidden);
        const qb = try loadProjSlice(w, io, d, ck, st, tools, if (use_tfq3) try std.fmt.bufPrint(&b[0], "layers.{d}.self_attn.indexer.wq_b", .{i}) else null, try std.fmt.bufPrint(&b[1], "{s}layers.{d}.self_attn.indexer.wq_b", .{ pfx, i }), c.i_heads * c.i_dim, c.q_lora, 0, c.i_heads * c.i_dim, 0, c.q_lora);
        const ln_w = try uploadBuf(w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.indexer.k_norm.weight", .{ pfx, i }))).bytes);
        const ln_b = try uploadBuf(w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.indexer.k_norm.bias", .{ pfx, i }))).bytes);
        var gate: u64 = 0;
        var ape: u64 = 0;
        if (c.kpool != 1) {
            gate = try uploadBuf(w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.indexer.index_kpool_compress_gate", .{ pfx, i }))).bytes);
            ape = try uploadBuf(w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.self_attn.indexer.index_kpool_compress_ape", .{ pfx, i }))).bytes);
        }
        const g: sparse.Geometry = .{ .pool = c.kpool, .topk = c.i_topk / c.kpool, .rope = if (c.dsa) c.rope else 0, .inv = if (c.dsa) inv else 0 };
        break :blk .{ .kw = .{ .bf16 = kw }, .gate = gate, .ln_w = ln_w, .ln_b = ln_b, .ape = ape, .qb = qb, .heads = c.i_heads, .d = c.i_dim, .geom = g, .apart = c.dsa };
    };
    return .{ .proj = .{ .bf16 = proj_ptr }, .q_norm = q_norm, .kv_norm = kv_norm, .q_b = q_b, .wk = wk, .wv = wv, .o = o, .index = index, .heads = h, .qk = qk, .dv = dv, .lw = lw, .rope = c.rope, .rope_inv = inv, .q_lora = c.q_lora, .dims = c.hidden, .eps = c.eps, .dense_limit = c.keyWidth() };
}

/// Loads GLM TFQ3/TFQ4 on CUDA for TP=1/2/4/8: full (`nonmoe.tffpw`) or `--keep-nonmoe-bf16` (BF16/FP8 non-MoE).
pub fn loadWeights(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, tools: weights.Tools, dir: []const u8, c: cfg.Config, share: shard.Share, layer_ids: []const u32, with_mtp: bool) !weights.Weights {
    validateTfqShare(c, share) catch |err| {
        std.log.err("glm tfq3: invalid TP share for world={d} rank={d}: {t} (TFQ requires 128-aligned shards and divisible experts)", .{ share.world, share.rank, err });
        return err;
    };
    var w: weights.Weights = .{ .gpa = gpa, .config = c, .share = share };
    errdefer w.deinit();
    const st = try Store.open(gpa, io, d, dir);
    w.tfq3 = st;
    var ck = try core.Checkpoint.openModelPrefixes(gpa, io, dir, &.{
        "model.language_model.", "model.layers.", "model.embed_tokens.", "model.norm.", "model.lm_head.", "lm_head.",
    });
    defer core.checkpoint.cache.close(&ck);
    const pfx: []const u8 = if (ck.has("model.language_model.layers.0.input_layernorm.weight"))
        "model.language_model."
    else if (ck.has("model.layers.0.input_layernorm.weight"))
        "model."
    else
        "model.language_model.";
    const use_nonmoe = st.nonmoe != null or (st.tfq5 != null and st.tfq5.?.dense != null);
    w.layers = try gpa.alloc(weights.Layer, layer_ids.len);
    var b: [2][192]u8 = undefined;
    for (layer_ids, w.layers) |i, *out_l| {
        const in_norm = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&b[0], "{s}layers.{d}.input_layernorm.weight", .{ pfx, i }), c.hidden);
        const post_norm = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&b[0], "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, i }), c.hidden);
        const mixer: weights.Mixer = switch (c.kind(i)) {
            .kda => .{ .kda = try loadKda(&w, io, d, &ck, st, tools, pfx, i) },
            .mla => .{ .mla = try loadDsa(&w, io, d, &ck, st, tools, pfx, i, use_nonmoe) },
        };
        const ffn: weights.Ffn = if (!c.isMoe(i)) blk: {
            const ds = share.dense;
            const g5 = if (st.tfq5) |*s5| try s5.findRowSlice(try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.gate_proj", .{i}), c.dense_inter, c.hidden, ds.lo, ds.hi) else null;
            const up5 = if (st.tfq5) |*s5| try s5.findRowSlice(try std.fmt.bufPrint(&b[1], "layers.{d}.mlp.up_proj", .{i}), c.dense_inter, c.hidden, ds.lo, ds.hi) else null;
            const d5 = if (st.tfq5) |*s5| try s5.findColSlice(gpa, io, d, try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.down_proj", .{i}), c.hidden, c.dense_inter, ds.lo, ds.hi) else null;
            const tg = try st.findRowSlice(try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.gate_proj", .{i}), c.dense_inter, c.hidden, ds.lo, ds.hi);
            const tu = try st.findRowSlice(try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.up_proj", .{i}), c.dense_inter, c.hidden, ds.lo, ds.hi);
            const td = try st.findColSlice(gpa, io, d, try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.down_proj", .{i}), c.hidden, c.dense_inter, ds.lo, ds.hi);
            const mw: mlp.Weights = if (g5 != null and up5 != null and d5 != null) .{ .tfq5 = .{ .gate = g5.?, .up = up5.?, .down = d5.? } } else if (tg != null and tu != null and td != null) .{ .tfq3 = .{ .gate = tg.?, .up = tu.?, .down = td.? } } else .{ .bf16 = .{
                .gu = try stackDequantSliced(&w, d, &ck, &.{
                    .{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.gate_proj", .{ pfx, i }), .full_rows = c.dense_inter, .r_lo = ds.lo, .r_hi = ds.hi },
                    .{ .mod = try std.fmt.bufPrint(&b[1], "{s}layers.{d}.mlp.up_proj", .{ pfx, i }), .full_rows = c.dense_inter, .r_lo = ds.lo, .r_hi = ds.hi },
                }, 0, c.hidden, 0, c.hidden),
                .down = try stackDequantSliced(&w, d, &ck, &.{
                    .{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.down_proj", .{ pfx, i }), .full_rows = c.hidden, .r_lo = 0, .r_hi = c.hidden },
                }, 0, c.dense_inter, ds.lo, ds.hi),
            } };
            break :blk .{ .dense = .{ .w = mw, .width = ds.len(), .dims = c.hidden, .limit = c.swiglu_limit } };
        } else blk: {
            const ss = share.shared;
            const sg5 = if (st.tfq5) |*s5| try s5.findRowSlice(try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.shared_experts.gate_proj", .{i}), c.shared_inter, c.hidden, ss.lo, ss.hi) else null;
            const su5 = if (st.tfq5) |*s5| try s5.findRowSlice(try std.fmt.bufPrint(&b[1], "layers.{d}.mlp.shared_experts.up_proj", .{i}), c.shared_inter, c.hidden, ss.lo, ss.hi) else null;
            const sg = try st.findRowSlice(try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.shared_experts.gate_proj", .{i}), c.shared_inter, c.hidden, ss.lo, ss.hi);
            const su = try st.findRowSlice(try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.shared_experts.up_proj", .{i}), c.shared_inter, c.hidden, ss.lo, ss.hi);
            const shared_gu: projection.Proj = if (sg5 != null and su5 != null) .{ .tfq5_pair = .{ sg5.?, su5.? } } else if (sg != null and su != null) .{ .tfq3_pair = .{ sg.?, su.? } } else .{
                .bf16 = try stackDequantSliced(&w, d, &ck, &.{
                    .{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.shared_experts.gate_proj", .{ pfx, i }), .full_rows = c.shared_inter, .r_lo = ss.lo, .r_hi = ss.hi },
                    .{ .mod = try std.fmt.bufPrint(&b[1], "{s}layers.{d}.mlp.shared_experts.up_proj", .{ pfx, i }), .full_rows = c.shared_inter, .r_lo = ss.lo, .r_hi = ss.hi },
                }, 0, c.hidden, 0, c.hidden),
            };
            const shared_down = try loadProjSlice(&w, io, d, &ck, st, tools, try std.fmt.bufPrint(&b[0], "layers.{d}.mlp.shared_experts.down_proj", .{i}), try std.fmt.bufPrint(&b[1], "{s}layers.{d}.mlp.shared_experts.down_proj", .{ pfx, i }), c.hidden, c.shared_inter, 0, c.hidden, ss.lo, ss.hi);
            const moe5 = if (st.tfq5) |*s5| try s5.loadMoeLayer(gpa, io, d, dir, i, c.experts, c.hidden, c.moe_inter, @intCast(share.world), @intCast(share.rank)) else null;
            const moe3 = if (moe5 == null) try st.loadMoeLayer(gpa, io, d, dir, i, c.experts, c.hidden, c.moe_inter, @intCast(share.world), @intCast(share.rank)) else null;
            break :blk .{ .moe = .{
                .router = try uploadBuf(&w, d, (try checkedRouterWeight(try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.gate.weight", .{ pfx, i })), c.experts, c.hidden)).bytes),
                .bias = try uploadF32(&w, d, try checkedRouterBias(try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.gate.e_score_correction_bias", .{ pfx, i })), c.experts)),
                .routed = .{ .format = .nvfp4, .up = 0, .down = 0, .width = c.moe_inter, .dims = c.hidden, .experts = c.experts, .limit = c.swiglu_limit },
                .tfq3 = moe3,
                .tfq5 = moe5,
                .count = c.experts,
                .shared_gu = shared_gu,
                .shared_down = shared_down,
                .shared = ss.len(),
                .top_k = c.topk,
                .scale = c.routed_scale,
                .norm = c.norm_topk,
            } };
        };
        out_l.* = .{
            .index = i,
            .attn_hc = if (c.dsa) weights.none else try loadHc(&w, d, &ck, pfx, i, "attn"),
            .ffn_hc = if (c.dsa) weights.none else try loadHc(&w, d, &ck, pfx, i, "ffn"),
            .in_norm = in_norm,
            .post_norm = post_norm,
            .mixer = mixer,
            .ffn = ffn,
        };
        ck.release();
    }
    w.embed = try stackDequant(&w, d, &ck, &.{try std.fmt.bufPrint(&b[0], "{s}embed_tokens", .{pfx})}, &.{c.vocab}, c.hidden);
    w.norm = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&b[0], "{s}norm.weight", .{pfx}), c.hidden);
    const vs = share.vocab;
    var draft_head: DraftHead = undefined;
    const lm5 = if (st.tfq5) |*s5| try s5.findRowSlice("lm_head", c.vocab, c.hidden, vs.lo, vs.hi) else null;
    if (lm5) |lm_head| {
        w.head = .{ .tfq5 = lm_head };
        draft_head = .{ .tfq5 = lm_head };
    } else if (try st.findRowSlice("lm_head", c.vocab, c.hidden, vs.lo, vs.hi)) |lm_head| {
        w.head = .{ .tfq3 = lm_head };
        draft_head = .{ .tfq3 = lm_head };
    } else {
        const lm_mod = if (ck.has("lm_head.weight")) "lm_head" else try std.fmt.bufPrint(&b[0], "{s}lm_head", .{pfx});
        const head_ptr = try stackDequantSliced(&w, d, &ck, &.{.{ .mod = lm_mod, .full_rows = c.vocab, .r_lo = vs.lo, .r_hi = vs.hi }}, 0, c.hidden, 0, c.hidden);
        w.head = .{ .bf16 = head_ptr };
        draft_head = .{ .bf16 = .{ .w = head_ptr, .n = vs.len(), .k = c.hidden } };
    }
    if (with_mtp and c.mtp > 0) {
        const mi = c.layers;
        const ss = share.shared;
        const m_in = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&b[0], "{s}layers.{d}.input_layernorm.weight", .{ pfx, mi }), c.hidden);
        const m_post = try uploadNorm(&w, d, &ck, try std.fmt.bufPrint(&b[0], "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, mi }), c.hidden);
        const m_sgu = try stackDequantSliced(&w, d, &ck, &.{
            .{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.shared_experts.gate_proj", .{ pfx, mi }), .full_rows = c.shared_inter, .r_lo = ss.lo, .r_hi = ss.hi },
            .{ .mod = try std.fmt.bufPrint(&b[1], "{s}layers.{d}.mlp.shared_experts.up_proj", .{ pfx, mi }), .full_rows = c.shared_inter, .r_lo = ss.lo, .r_hi = ss.hi },
        }, 0, c.hidden, 0, c.hidden);
        const m_sdn = try stackDequantSliced(&w, d, &ck, &.{
            .{ .mod = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.shared_experts.down_proj", .{ pfx, mi }), .full_rows = c.hidden, .r_lo = 0, .r_hi = c.hidden },
        }, 0, c.shared_inter, ss.lo, ss.hi);
        const m_moe: moe.Layer = .{
            .router = try uploadBuf(&w, d, (try checkedRouterWeight(try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.gate.weight", .{ pfx, mi })), c.experts, c.hidden)).bytes),
            .bias = try uploadF32(&w, d, try checkedRouterBias(try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.gate.e_score_correction_bias", .{ pfx, mi })), c.experts)),
            .routed = try deq.loadMtpExperts(&w, d, stream, tools, &ck, pfx, mi),
            .count = c.experts,
            .shared_gu = .{ .bf16 = m_sgu },
            .shared_down = .{ .bf16 = m_sdn },
            .shared = ss.len(),
            .top_k = c.topk,
            .scale = c.routed_scale,
            .norm = c.norm_topk,
        };
        const m_layer: weights.Layer = .{ .index = mi, .attn_hc = weights.none, .ffn_hc = weights.none, .in_norm = m_in, .post_norm = m_post, .mixer = .{ .mla = try loadDsa(&w, io, d, &ck, st, tools, pfx, mi, false) }, .ffn = .{ .moe = m_moe } };
        const enorm = try uploadBuf(&w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.enorm.weight", .{ pfx, mi }))).bytes);
        const hnorm = try uploadBuf(&w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.hnorm.weight", .{ pfx, mi }))).bytes);
        const eh = try stackDequant(&w, d, &ck, &.{try std.fmt.bufPrint(&b[0], "{s}layers.{d}.eh_proj", .{ pfx, mi })}, &.{c.hidden}, 2 * c.hidden);
        const mnorm = try uploadBuf(&w, d, (try ck.get(try std.fmt.bufPrint(&b[0], "{s}layers.{d}.shared_head.norm.weight", .{ pfx, mi }))).bytes);
        w.mtp = .{ .enorm = enorm, .hnorm = hnorm, .eh = eh, .norm = mnorm, .layer = m_layer, .draft = draft_head };
    }
    try stream.synchronize();
    return w;
}

test {
    _ = @import("cuda_tfq3_test.zig");
}
