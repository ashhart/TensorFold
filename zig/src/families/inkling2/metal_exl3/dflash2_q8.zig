//! Load-time MLX affine 4/8-bit (group 64) linear weights and draft head for Inkling 2 Mini DFlash2.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../../../core/lane_projection.zig");
const row_proj = @import("../../../core/row_projection.zig");
const ck = @import("../../../core/checkpoint_metal.zig");
const q8 = @import("../q8_pack.zig");
const fp8d = @import("../fp8_dense.zig");
const state = @import("state.zig");
const plan = @import("../dflash2_plan.zig");
const nvfp4d = @import("../nvfp4_dense.zig");

pub const LayerKind = enum(u8) { qkv, o, gu, down };
pub const max_layers = 8;
pub const max_slots = 3 + max_layers * 4;
const max_shapes = 16;

pub const Slot = struct {
    pub const fc: usize = 0;
    pub const ctx_kv: usize = 1;
    pub const hproj: usize = 2;

    pub fn layer(i: usize, kind: LayerKind) usize {
        return 3 + i * 4 + @backingInt(kind);
    }
};

pub const Entry = struct {
    n: usize,
    k: usize,
    shape: usize,
    w: mtl.Buffer,
    sb: mtl.Buffer,
    biases: ?mtl.Buffer = null,
};

pub const Q4Mat = struct {
    w: mtl.Buffer,
    sb: mtl.Buffer,
    n: u32,
    k: u32,
    sk: u32,
};

pub fn rowWords(k: usize, bits: u8) usize {
    return k * bits / 32;
}

pub fn linearLayout(n: usize, k: usize, bits: u8) lane.Layout {
    const p = plan.q8LinearPlan(n, k);
    return .{
        .n = p.n_pad,
        .k = p.k,
        .sk = p.sk,
        .format = .{ .bits = bits, .group = q8.group },
        .reg = true,
        .precompute_sums = true,
        .inline_sums = p.inline_sums,
        .rows = p.rows,
    };
}

pub fn headLayout(vocab: usize, k: usize, bits: u8) lane.Layout {
    const p = plan.q8HeadPlan(vocab, k, true);
    return .{
        .n = p.n_pad,
        .k = p.k,
        .sk = p.sk,
        .format = .{ .bits = bits, .group = q8.group },
        .reg = true,
        .precompute_sums = true,
        .inline_sums = p.inline_sums,
        .rows = p.rows,
    };
}

fn loadPortablePipe(device: mtl.Device, bits: u8) !mtl.Pipeline {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const lib = try mtl.Library.fromSource(device, row_proj.source(false), mtl.CompileOptions.mlx());
    defer lib.deinit();
    const name: [:0]const u8 = switch (bits) {
        4 => "tf_row_projection_q4_f32",
        8 => "tf_row_projection_q8_f32",
        else => return error.UnsupportedBits,
    };
    return mtl.Pipeline.init(device, lib, name, false);
}

fn encodePortable(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, w: mtl.Buffer, scales: mtl.Buffer, biases: mtl.Buffer, n: usize, k: usize, x: state.Ref, y: state.Ref, rows: usize) void {
    const dims = [6]i32{ @intCast(k), @intCast(n), @intCast(q8.group), @intCast(rows), 1, 1 };
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w, 0, 1);
    e.setBuffer(scales, 0, 2);
    e.setBuffer(biases, 0, 3);
    e.setValue(dims, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.dispatchGroups(mtl.Size.of(n / (row_proj.columns * row_proj.groups), 1, 1), mtl.Size.of(32 * row_proj.groups, 1, 1));
}

/// Quantized DFlash2 linear weights: tensor-unit lane projections on M5+, row projections on earlier Apple Silicon.
pub const Store = struct {
    gpa: std.mem.Allocator,
    tensor_units: bool,
    bits: u8 = 8,
    slots: [max_slots]?Entry = @splat(null),
    dims: [max_shapes][2]usize = undefined,
    projections: [max_shapes]lane.Projection = undefined,
    shape_count: usize = 0,
    portable_pipe: ?mtl.Pipeline = null,
    buffers: std.ArrayList(mtl.Buffer) = .empty,

    /// Quantizes every eligible [n, k] tensor in `tensors` to MLX affine-8 group 64 across worker threads.
    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, tensors: *const [max_slots]?ck.Tensor) !Store {
        return loadBits(gpa, device, tensors, 8);
    }

    /// Allocates 4- or 8-bit Metal weight/metadata buffers and pipelines for eligible slot shapes.
    pub fn initAllocated(gpa: std.mem.Allocator, device: mtl.Device, dims_by_slot: *const [max_slots]?[2]usize, bits: u8) !Store {
        if (bits != 4 and bits != 8) return error.UnsupportedBits;
        const units = device.tensorUnits();
        var s: Store = .{ .gpa = gpa, .tensor_units = units, .bits = bits };
        errdefer s.deinit();
        if (!units) s.portable_pipe = try loadPortablePipe(device, bits);
        for (dims_by_slot, 0..) |maybe_d, si| {
            const d = maybe_d orelse continue;
            const n = d[0];
            const k = d[1];
            if (!plan.q8Eligible(n, k)) continue;
            if (units) {
                const l = linearLayout(n, k, bits);
                try l.validate();
                var pi: usize = 0;
                while (pi < s.shape_count and !(s.dims[pi][0] == n and s.dims[pi][1] == k)) pi += 1;
                if (pi == s.shape_count) {
                    if (pi == max_shapes) return error.TooManyQ8Shapes;
                    s.projections[pi] = try lane.Projection.init(gpa, device, l);
                    s.dims[pi] = .{ n, k };
                    s.shape_count += 1;
                }
                const wb = try device.buffer(l.weightWords() * 4, mtl.ResourceOptions.shared);
                try s.buffers.append(gpa, wb);
                const sb = try device.buffer(l.metadataElements() * 2, mtl.ResourceOptions.shared);
                try s.buffers.append(gpa, sb);
                s.slots[si] = .{ .n = n, .k = k, .shape = pi, .w = wb, .sb = sb };
            } else {
                const wb = try device.buffer(n * rowWords(k, bits) * 4, mtl.ResourceOptions.shared);
                try s.buffers.append(gpa, wb);
                const scales = try device.buffer(n * (k / q8.group) * 2, mtl.ResourceOptions.shared);
                try s.buffers.append(gpa, scales);
                const biases = try device.buffer(n * (k / q8.group) * 2, mtl.ResourceOptions.shared);
                try s.buffers.append(gpa, biases);
                s.slots[si] = .{ .n = n, .k = k, .shape = 0, .w = wb, .sb = scales, .biases = biases };
            }
        }
        return s;
    }

    /// Quantizes every eligible [n, k] tensor in `tensors` to MLX affine 4- or 8-bit group 64 across worker threads.
    pub fn loadBits(gpa: std.mem.Allocator, device: mtl.Device, tensors: *const [max_slots]?ck.Tensor, bits: u8) !Store {
        var dims_by_slot: [max_slots]?[2]usize = @splat(null);
        for (tensors, 0..) |maybe_t, si| {
            const t = maybe_t orelse continue;
            if (t.dtype != .bf16) return error.UnsupportedQ8Shape;
            dims_by_slot[si] = .{ t.shape[0], t.shape[1] };
        }
        var s = try initAllocated(gpa, device, &dims_by_slot, bits);
        errdefer s.deinit();
        const workers = @min(8, @max(1, std.Thread.getCpuCount() catch 1));
        var threads: [8]?std.Thread = @splat(null);
        var work: [8]StoreWork = undefined;
        var failed = std.atomic.Value(bool).init(false);
        for (0..workers) |wi| {
            work[wi] = .{ .gpa = gpa, .store = &s, .tensors = tensors, .first = wi, .step = workers, .failed = &failed };
            threads[wi] = std.Thread.spawn(.{}, StoreWork.run, .{&work[wi]}) catch null;
            if (threads[wi] == null) work[wi].run();
        }
        for (threads) |th| if (th) |x| x.join();
        if (failed.load(.acquire)) return error.Q8PackFailed;
        return s;
    }

    pub fn deinit(s: *Store) void {
        for (s.projections[0..s.shape_count]) |p| p.deinit();
        if (s.portable_pipe) |p| p.deinit();
        for (s.buffers.items) |b| b.deinit();
        s.buffers.deinit(s.gpa);
    }

    pub fn hasSlot(s: *const Store, slot: usize) bool {
        return s.slots[slot] != null;
    }

    pub fn q4Slot(s: *const Store, slot: usize) ?Q4Mat {
        if (!s.tensor_units or s.bits != 4) return null;
        const ent = s.slots[slot] orelse return null;
        const p = plan.q8LinearPlan(ent.n, ent.k);
        return .{ .w = ent.w, .sb = ent.sb, .n = @intCast(ent.n), .k = @intCast(ent.k), .sk = @intCast(p.sk) };
    }

    pub fn ownedBytes(s: *const Store) u64 {
        var total: u64 = 0;
        for (s.buffers.items) |b| total += b.length();
        return total;
    }

    /// Projects `rows` BF16 rows through slot `slot` when quantized; returns false so the caller keeps BF16.
    pub fn project(s: *const Store, e: mtl.ComputeEncoder, slot: usize, x: state.Ref, y: state.Ref, rows: usize) bool {
        const ent = s.slots[slot] orelse return false;
        if (s.tensor_units) {
            const proj = s.projections[ent.shape];
            var done: usize = 0;
            while (done < rows) {
                const chunk = @min(rows - done, proj.max_rows);
                proj.encode(
                    e,
                    .{ .buf = x.buf, .off = x.off + done * ent.k * 2 },
                    .{ .buf = ent.w },
                    .{ .buf = ent.sb },
                    .{ .buf = y.buf, .off = y.off + done * ent.n * 2 },
                    @intCast(chunk),
                ) catch unreachable;
                done += chunk;
            }
            return true;
        }
        encodePortable(s.portable_pipe.?, e, ent.w, ent.sb, ent.biases.?, ent.n, ent.k, x, y, rows);
        return true;
    }
};

const StoreWork = struct {
    gpa: std.mem.Allocator,
    store: *const Store,
    tensors: *const [max_slots]?ck.Tensor,
    first: usize,
    step: usize,
    failed: *std.atomic.Value(bool),

    fn run(w: *const StoreWork) void {
        w.runAll() catch w.failed.store(true, .release);
    }

    fn runAll(w: *const StoreWork) !void {
        var si = w.first;
        while (si < max_slots) : (si += w.step) {
            const ent = w.store.slots[si] orelse continue;
            const src = w.tensors[si].?.host(u16);
            const bits = w.store.bits;
            const ng = ent.k / q8.group;
            if (w.store.tensor_units) {
                const l = linearLayout(ent.n, ent.k, bits);
                const tile_src = try w.gpa.alloc(u16, 32 * ent.k);
                defer w.gpa.free(tile_src);
                const tile_words = try w.gpa.alloc(u32, 32 * rowWords(ent.k, bits));
                defer w.gpa.free(tile_words);
                const tile_scales = try w.gpa.alloc(u16, 32 * ng);
                defer w.gpa.free(tile_scales);
                const tile_biases = try w.gpa.alloc(u16, 32 * ng);
                defer w.gpa.free(tile_biases);
                const out_w = ent.w.slice(u32, l.weightWords());
                const out_sb = ent.sb.slice(u16, l.metadataElements());
                for (0..l.tileCount()) |tile| {
                    if (bits == 4) {
                        try packTileReg4(src, ent.n, ent.n, ent.k, tile, tile_src, tile_words, tile_scales, tile_biases, out_w, out_sb);
                    } else {
                        try q8.packTileReg8(src, ent.n, ent.n, ent.k, tile, tile_src, tile_words, tile_scales, tile_biases, out_w, out_sb);
                    }
                }
            } else {
                const out_w = ent.w.slice(u32, ent.n * rowWords(ent.k, bits));
                const out_s = ent.sb.slice(u16, ent.n * ng);
                const out_b = ent.biases.?.slice(u16, ent.n * ng);
                if (bits == 4) plan.quantize4(src, ent.n, ent.k, out_w, out_s, out_b) else q8.quantize(src, ent.n, ent.k, out_w, out_s, out_b);
            }
        }
    }
};

/// Quantized DFlash2 draft head: quantizes the shortlist or target unembed (BF16 or Block-FP8) for drafting only.
pub const Head = union(enum) {
    tensor: struct { proj: lane.Projection, w: mtl.Buffer, sb: mtl.Buffer, n_pad: u32, k: u32, bits: u8 },
    portable: struct { pipe: mtl.Pipeline, w: mtl.Buffer, scales: mtl.Buffer, biases: mtl.Buffer, n_pad: u32, k: usize },

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, t: ck.Tensor, scale: ?ck.Tensor, vocab: usize) !Head {
        return loadBits(gpa, device, t, scale, vocab, 8);
    }

    pub fn loadBits(gpa: std.mem.Allocator, device: mtl.Device, t: ck.Tensor, scale: ?ck.Tensor, vocab: usize, bits: u8) !Head {
        if (bits != 4 and bits != 8) return error.UnsupportedBits;
        const units = device.tensorUnits();
        const k = t.shape[1];
        if (vocab == 0 or vocab > t.shape[0] or k % q8.group != 0) return error.UnsupportedQ8Shape;
        const src_kind: HeadSrc = switch (t.dtype) {
            .bf16 => .{ .bf16 = t.host(u16) },
            .f8_e4m3 => blk: {
                const sc = scale orelse return error.UnsupportedQ8Shape;
                const meta = fp8d.validateScaleMeta(sc.dtype, sc.shape[0..sc.rank], sc.bytes, t.shape[0], k) catch return error.UnsupportedQ8Shape;
                break :blk .{ .fp8 = .{ .data = t.host(u8), .scale_dtype = sc.dtype, .scale_bytes = sc.host(u8), .meta = meta } };
            },
            else => return error.UnsupportedQ8Shape,
        };
        const workers = @min(8, @max(1, std.Thread.getCpuCount() catch 1));
        if (units) {
            const l = headLayout(vocab, k, bits);
            try l.validate();
            const proj = try lane.Projection.init(gpa, device, l);
            errdefer proj.deinit();
            const w = try device.buffer(l.weightWords() * 4, mtl.ResourceOptions.shared);
            errdefer w.deinit();
            const sb = try device.buffer(l.metadataElements() * 2, mtl.ResourceOptions.shared);
            errdefer sb.deinit();
            const tiles = l.tileCount();
            var threads: [8]?std.Thread = @splat(null);
            var parts: [8]HeadTileWork = undefined;
            var failed = std.atomic.Value(bool).init(false);
            const out_w = w.slice(u32, l.weightWords());
            const out_sb = sb.slice(u16, l.metadataElements());
            for (0..workers) |i| {
                parts[i] = .{ .gpa = gpa, .bits = bits, .src = src_kind, .vocab = vocab, .n_pad = l.n, .k = k, .first = tiles * i / workers, .end = tiles * (i + 1) / workers, .out_w = out_w, .out_sb = out_sb, .failed = &failed };
                threads[i] = std.Thread.spawn(.{}, HeadTileWork.run, .{&parts[i]}) catch null;
                if (threads[i] == null) parts[i].run();
            }
            for (threads) |th| if (th) |x| x.join();
            if (failed.load(.acquire)) return error.Q8PackFailed;
            return .{ .tensor = .{ .proj = proj, .w = w, .sb = sb, .n_pad = @intCast(l.n), .k = @intCast(k), .bits = bits } };
        }
        const p = plan.q8HeadPlan(vocab, k, false);
        const pipe = try loadPortablePipe(device, bits);
        errdefer pipe.deinit();
        const rw = rowWords(k, bits);
        const w = try device.buffer(p.n_pad * rw * 4, mtl.ResourceOptions.shared);
        errdefer w.deinit();
        const scales = try device.buffer(p.n_pad * (k / q8.group) * 2, mtl.ResourceOptions.shared);
        errdefer scales.deinit();
        const biases = try device.buffer(p.n_pad * (k / q8.group) * 2, mtl.ResourceOptions.shared);
        errdefer biases.deinit();
        var threads: [8]?std.Thread = @splat(null);
        var parts: [8]HeadRowWork = undefined;
        var failed = std.atomic.Value(bool).init(false);
        const out_w = w.slice(u32, p.n_pad * rw);
        const out_s = scales.slice(u16, p.n_pad * (k / q8.group));
        const out_b = biases.slice(u16, p.n_pad * (k / q8.group));
        for (0..workers) |i| {
            parts[i] = .{ .gpa = gpa, .bits = bits, .src = src_kind, .vocab = vocab, .k = k, .first = p.n_pad * i / workers, .end = p.n_pad * (i + 1) / workers, .out_w = out_w, .out_s = out_s, .out_b = out_b, .failed = &failed };
            threads[i] = std.Thread.spawn(.{}, HeadRowWork.run, .{&parts[i]}) catch null;
            if (threads[i] == null) parts[i].run();
        }
        for (threads) |th| if (th) |x| x.join();
        if (failed.load(.acquire)) return error.Q8PackFailed;
        return .{ .portable = .{ .pipe = pipe, .w = w, .scales = scales, .biases = biases, .n_pad = @intCast(p.n_pad), .k = k } };
    }

    pub fn deinit(h: *Head) void {
        switch (h.*) {
            .tensor => |t| {
                t.proj.deinit();
                t.w.deinit();
                t.sb.deinit();
            },
            .portable => |p| {
                p.pipe.deinit();
                p.w.deinit();
                p.scales.deinit();
                p.biases.deinit();
            },
        }
    }

    pub fn q4Tensor(h: *const Head) ?Q4Mat {
        return switch (h.*) {
            .tensor => |ht| if (ht.bits == 4) .{ .w = ht.w, .sb = ht.sb, .n = ht.n_pad, .k = ht.k, .sk = 1 } else null,
            else => null,
        };
    }

    pub fn stride(h: *const Head) u32 {
        return switch (h.*) {
            .tensor => |t| t.n_pad,
            .portable => |p| p.n_pad,
        };
    }

    pub fn ownedBytes(h: *const Head) u64 {
        return switch (h.*) {
            .tensor => |t| t.w.length() + t.sb.length(),
            .portable => |p| p.w.length() + p.scales.length() + p.biases.length(),
        };
    }

    pub fn project(h: *const Head, e: mtl.ComputeEncoder, x: state.Ref, out: state.Ref, rows: usize) void {
        switch (h.*) {
            .tensor => |t| t.proj.encode(e, .{ .buf = x.buf, .off = x.off }, .{ .buf = t.w }, .{ .buf = t.sb }, .{ .buf = out.buf, .off = out.off }, @intCast(rows)) catch unreachable,
            .portable => |p| encodePortable(p.pipe, e, p.w, p.scales, p.biases, p.n_pad, p.k, x, out, rows),
        }
    }
};

const HeadSrc = union(enum) {
    bf16: []const u16,
    fp8: struct { data: []const u8, scale_dtype: @import("core").safetensors.DType, scale_bytes: []const u8, meta: fp8d.ScaleShape },

    fn decodeRows(s: HeadSrc, r0: usize, live: usize, k: usize, dst: []u16) []const u16 {
        return switch (s) {
            .bf16 => |b| b[r0 * k ..][0 .. live * k],
            .fp8 => |f| blk: {
                fp8d.decodeStripBf16(f.data[r0 * k ..][0 .. live * k], r0, live, k, f.scale_dtype, f.scale_bytes, f.meta, dst[0 .. live * k]);
                break :blk dst[0 .. live * k];
            },
        };
    }
};

/// Quantizes and packs `live` (<= 32) BF16 rows into 4-bit reg_layout words and interleaved scale/bias metadata.
pub fn packTileReg4Rows(
    live_rows: []const u16,
    live: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: []u16,
    tile_words: []u32,
    tile_scales: []u16,
    tile_biases: []u16,
    out_w: []u32,
    out_sb: []u16,
) void {
    const ng = k / q8.group;
    const dst = out_w[tile * ng * 256 ..][0 .. ng * 256];
    nvfp4d.packTile4Rows(live_rows, live, n_pad, k, tile, tile_src, tile_words, tile_scales, tile_biases, dst, out_sb);
    var reg_out: [256]u32 = undefined;
    for (0..ng) |g| {
        const blk = dst[g * 256 ..][0..256];
        lane.regBlock(blk, &reg_out);
        @memcpy(blk, &reg_out);
    }
}

/// Quantizes and packs one 32-row tile directly into 4-bit reg_layout words and interleaved scale/bias metadata.
pub fn packTileReg4(
    src: []const u16,
    vocab: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: []u16,
    tile_words: []u32,
    tile_scales: []u16,
    tile_biases: []u16,
    out_w: []u32,
    out_sb: []u16,
) !void {
    const n0 = tile * 32;
    const live = @min(32, vocab -| n0);
    packTileReg4Rows(src[n0 * k ..][0 .. live * k], live, n_pad, k, tile, tile_src, tile_words, tile_scales, tile_biases, out_w, out_sb);
}

const HeadTileWork = struct {
    gpa: std.mem.Allocator,
    bits: u8,
    src: HeadSrc,
    vocab: usize,
    n_pad: usize,
    k: usize,
    first: usize,
    end: usize,
    out_w: []u32,
    out_sb: []u16,
    failed: *std.atomic.Value(bool),

    fn run(w: *const HeadTileWork) void {
        w.runAll() catch w.failed.store(true, .release);
    }

    fn runAll(w: *const HeadTileWork) !void {
        const ng = w.k / q8.group;
        const tile_src = try w.gpa.alloc(u16, 32 * w.k);
        defer w.gpa.free(tile_src);
        const dec_buf: []u16 = if (w.src == .fp8) try w.gpa.alloc(u16, 32 * w.k) else &.{};
        defer if (w.src == .fp8) w.gpa.free(dec_buf);
        const tile_words = try w.gpa.alloc(u32, 32 * rowWords(w.k, w.bits));
        defer w.gpa.free(tile_words);
        const tile_scales = try w.gpa.alloc(u16, 32 * ng);
        defer w.gpa.free(tile_scales);
        const tile_biases = try w.gpa.alloc(u16, 32 * ng);
        defer w.gpa.free(tile_biases);
        for (w.first..w.end) |tile| {
            const n0 = tile * 32;
            const live = @min(32, w.vocab -| n0);
            const slice = if (live > 0) w.src.decodeRows(n0, live, w.k, dec_buf) else &.{};
            if (w.bits == 4) {
                packTileReg4Rows(slice, live, w.n_pad, w.k, tile, tile_src, tile_words, tile_scales, tile_biases, w.out_w, w.out_sb);
            } else {
                try q8.packTileReg8Rows(slice, live, w.n_pad, w.k, tile, tile_src, tile_words, tile_scales, tile_biases, w.out_w, w.out_sb);
            }
        }
    }
};

const HeadRowWork = struct {
    gpa: std.mem.Allocator,
    bits: u8,
    src: HeadSrc,
    vocab: usize,
    k: usize,
    first: usize,
    end: usize,
    out_w: []u32,
    out_s: []u16,
    out_b: []u16,
    failed: *std.atomic.Value(bool),

    fn run(w: *const HeadRowWork) void {
        w.runAll() catch w.failed.store(true, .release);
    }

    fn runAll(w: *const HeadRowWork) !void {
        const ng = w.k / q8.group;
        const rw = rowWords(w.k, w.bits);
        const zero_row = try w.gpa.alloc(u16, w.k);
        defer w.gpa.free(zero_row);
        @memset(zero_row, 0);
        const dec_row: []u16 = if (w.src == .fp8) try w.gpa.alloc(u16, w.k) else &.{};
        defer if (w.src == .fp8) w.gpa.free(dec_row);
        for (w.first..w.end) |r| {
            const row_in = if (r < w.vocab) w.src.decodeRows(r, 1, w.k, dec_row) else zero_row;
            if (w.bits == 4) {
                plan.quantize4(row_in, 1, w.k, w.out_w[r * rw ..][0..rw], w.out_s[r * ng ..][0..ng], w.out_b[r * ng ..][0..ng]);
            } else {
                q8.quantize(row_in, 1, w.k, w.out_w[r * rw ..][0..rw], w.out_s[r * ng ..][0..ng], w.out_b[r * ng ..][0..ng]);
            }
        }
    }
};
