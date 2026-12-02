//! Streaming BF16, Block-FP8, and ModelOpt NVFP4 DFlash2 linear reader and direct Q4/Q8 NAX store loader.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const fp8d = @import("../fp8_dense.zig");
const nvfp4d = @import("../nvfp4_dense.zig");
const plan = @import("../dflash2_plan.zig");
const q8 = @import("../q8_pack.zig");
const df2_q8 = @import("dflash2_q8.zig");

/// Strip height in rows (4 NAX tiles of 32 rows) for bounded-memory streaming decode.
pub const strip_rows: usize = 128;

pub const Part = struct { name: []const u8, n: usize };

pub const LinearKind = enum { bf16, fp8, nvfp4 };
pub const LinearMeta = struct { kind: LinearKind, tensor: ?ck.Tensor };

/// Checks a DFlash2 linear tensor's resident or deferred metadata against logical shape [n, k].
pub fn linearMeta(ckp: *const ck.Checkpoint, name: []const u8, n: usize, k: usize) !LinearMeta {
    if (ckp.tensors.get(name)) |x| {
        const kind = try classifyMeta(x.dtype, x.shape[0..x.rank], x.bytes, n, k);
        return .{ .kind = kind, .tensor = x };
    }
    if (ckp.deferred.get(name)) |d| {
        const kind = try classifyMeta(d.dtype, d.shape[0..d.rank], d.bytes, n, k);
        return .{ .kind = kind, .tensor = null };
    }
    std.log.err("DFlash2 checkpoint is missing {s}", .{name});
    return error.DFlash2MissingTensor;
}

fn classifyMeta(dtype: ck.DType, shape: []const usize, bytes: usize, n: usize, k: usize) !LinearKind {
    if (shape.len != 2) return error.UnexpectedDFlash2Tensor;
    return switch (dtype) {
        .bf16 => if (shape[0] == n and shape[1] == k and bytes == n * k * 2) .bf16 else error.UnexpectedDFlash2Tensor,
        .f8_e4m3 => if (shape[0] == n and shape[1] == k and bytes == n * k) .fp8 else error.UnexpectedDFlash2Tensor,
        .u8 => if (k % nvfp4d.group == 0 and shape[0] == n and shape[1] == k / 2 and bytes == n * (k / 2))
            .nvfp4
        else
            error.UnexpectedDFlash2Tensor,
        else => error.UnexpectedDFlash2Tensor,
    };
}

/// Decodes rows `[r0, r0 + rows)` of a BF16, Block-FP8, or ModelOpt NVFP4 DFlash2 linear into `dst_bf16`.
pub fn readRowsBf16(
    ckp: *const ck.Checkpoint,
    name: []const u8,
    n: usize,
    k: usize,
    r0: usize,
    rows: usize,
    dst_bf16: []u16,
    scratch: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
) !void {
    const m = try linearMeta(ckp, name, n, k);
    switch (m.kind) {
        .bf16 => {
            if (m.tensor) |x| {
                @memcpy(dst_bf16, x.host(u16)[r0 * k ..][0 .. rows * k]);
            } else {
                try ckp.read(name, r0 * k * 2, std.mem.sliceAsBytes(dst_bf16));
            }
        },
        .fp8 => {
            if (!std.mem.endsWith(u8, name, ".weight")) return error.UnexpectedDFlash2Tensor;
            var sbuf: [256]u8 = undefined;
            const sname = try std.fmt.bufPrint(&sbuf, "{s}weight_scale_inv", .{name[0 .. name.len - 6]});
            const sc = ckp.get(sname) catch {
                std.log.err("DFlash2 checkpoint is missing {s}", .{sname});
                return error.DFlash2MissingTensor;
            };
            const meta = fp8d.validateScaleMeta(sc.dtype, sc.shape[0..sc.rank], sc.bytes, n, k) catch
                return error.UnexpectedDFlash2Tensor;
            const need = rows * k;
            if (m.tensor == null and scratch.items.len < need) try scratch.resize(gpa, need);
            const src_fp8: []const u8 = if (m.tensor) |x| x.host(u8)[r0 * k ..][0..need] else blk: {
                try ckp.read(name, r0 * k, scratch.items[0..need]);
                break :blk scratch.items[0..need];
            };
            fp8d.decodeStripBf16(src_fp8, r0, rows, k, sc.dtype, sc.host(u8), meta, dst_bf16);
        },
        .nvfp4 => try readNvfp4RowsBf16(ckp, name, m.tensor, n, k, r0, rows, dst_bf16, scratch, gpa),
    }
}

fn readNvfp4RowsBf16(
    ckp: *const ck.Checkpoint,
    name: []const u8,
    w_tensor: ?ck.Tensor,
    n: usize,
    k: usize,
    r0: usize,
    rows: usize,
    dst_bf16: []u16,
    scratch: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
) !void {
    if (!std.mem.endsWith(u8, name, ".weight")) return error.UnexpectedDFlash2Tensor;
    const prefix = name[0 .. name.len - ".weight".len];
    var sbuf: [256]u8 = undefined;
    var gbuf: [256]u8 = undefined;
    const sname = try std.fmt.bufPrint(&sbuf, "{s}.weight_scale", .{prefix});
    const gname = try std.fmt.bufPrint(&gbuf, "{s}.weight_scale_2", .{prefix});
    const w_dtype, const w_rank, const w_shape, const w_bytes = if (w_tensor) |x|
        .{ x.dtype, x.rank, x.shape, x.bytes }
    else blk: {
        const d = ckp.deferred.get(name) orelse return error.DFlash2MissingTensor;
        break :blk .{ d.dtype, d.rank, d.shape, d.bytes };
    };
    const s_tensor = ckp.tensors.get(sname);
    const s_dtype, const s_rank, const s_shape, const s_bytes = if (s_tensor) |x|
        .{ x.dtype, x.rank, x.shape, x.bytes }
    else blk: {
        const d = ckp.deferred.get(sname) orelse {
            std.log.err("DFlash2 checkpoint is missing {s}", .{sname});
            return error.DFlash2MissingTensor;
        };
        break :blk .{ d.dtype, d.rank, d.shape, d.bytes };
    };
    var g_raw: [4]u8 = undefined;
    const g_dtype, const g_rank, const g_shape, const g_slice = if (ckp.tensors.get(gname)) |x|
        .{ x.dtype, x.rank, x.shape, x.host(u8) }
    else blk: {
        const d = ckp.deferred.get(gname) orelse {
            std.log.err("DFlash2 checkpoint is missing {s}", .{gname});
            return error.DFlash2MissingTensor;
        };
        if (d.bytes != 4) return error.UnexpectedDFlash2Tensor;
        try ckp.read(gname, 0, &g_raw);
        break :blk .{ d.dtype, d.rank, d.shape, g_raw[0..4] };
    };
    const global = nvfp4d.validateMeta(
        w_dtype,
        w_shape[0..w_rank],
        w_bytes,
        s_dtype,
        s_shape[0..s_rank],
        s_bytes,
        g_dtype,
        g_shape[0..g_rank],
        g_slice,
        n,
        k,
    ) catch return error.UnexpectedDFlash2Tensor;
    const code_len = rows * (k / 2);
    const scale_len = rows * (k / nvfp4d.group);
    const need = (if (w_tensor == null) code_len else 0) + (if (s_tensor == null) scale_len else 0);
    if (scratch.items.len < need) try scratch.resize(gpa, need);
    var off: usize = 0;
    const src_codes: []const u8 = if (w_tensor) |x| x.host(u8)[r0 * (k / 2) ..][0..code_len] else blk: {
        const dst = scratch.items[off..][0..code_len];
        off += code_len;
        try ckp.read(name, r0 * (k / 2), dst);
        break :blk dst;
    };
    const src_scales: []const u8 = if (s_tensor) |x| x.host(u8)[r0 * (k / nvfp4d.group) ..][0..scale_len] else blk: {
        const dst = scratch.items[off..][0..scale_len];
        try ckp.read(sname, r0 * (k / nvfp4d.group), dst);
        break :blk dst;
    };
    nvfp4d.decodeStripBf16(src_codes, src_scales, rows, k, global, dst_bf16);
}

/// Streams a whole BF16, Block-FP8, or ModelOpt NVFP4 DFlash2 linear into `dst_bf16` in 128-row strips.
pub fn writeLinearBf16(
    ckp: *const ck.Checkpoint,
    name: []const u8,
    n: usize,
    k: usize,
    dst_bf16: []u16,
    scratch: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
) !void {
    var r0: usize = 0;
    while (r0 < n) {
        const rows = @min(strip_rows, n - r0);
        try readRowsBf16(ckp, name, n, k, r0, rows, dst_bf16[r0 * k ..][0 .. rows * k], scratch, gpa);
        r0 += rows;
    }
}

/// Loads one DFlash2 linear weight into a shared BF16 Metal buffer (borrowing resident BF16 unchanged).
pub fn loadLinear(
    device: mtl.Device,
    ckp: *const ck.Checkpoint,
    name: []const u8,
    n: usize,
    k: usize,
    owned: *std.ArrayList(mtl.Buffer),
    scratch: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
) !ck.Tensor {
    const m = try linearMeta(ckp, name, n, k);
    if (m.kind == .bf16 and m.tensor != null) return m.tensor.?;
    const buf = try device.buffer(n * k * 2, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const dst = @as([*]u16, @ptrCast(@alignCast(buf.contents())))[0 .. n * k];
    try writeLinearBf16(ckp, name, n, k, dst, scratch, gpa);
    try owned.append(gpa, buf);
    var t_out = ck.Tensor{ .buffer = buf, .offset = 0, .bytes = n * k * 2, .dtype = .bf16, .rank = 2 };
    t_out.shape[0] = n;
    t_out.shape[1] = k;
    return t_out;
}

/// Stacks `parts` into one shared BF16 buffer as a fused [sum(n), k] weight, streaming FP8 or NVFP4 strips.
pub fn fusedParts(
    device: mtl.Device,
    ckp: *const ck.Checkpoint,
    parts: []const Part,
    k: usize,
    owned: *std.ArrayList(mtl.Buffer),
    scratch: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
) !ck.Tensor {
    var n: usize = 0;
    for (parts) |p| n += p.n;
    const buf = try device.buffer(n * k * 2, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const dst = @as([*]u16, @ptrCast(@alignCast(buf.contents())))[0 .. n * k];
    var at: usize = 0;
    for (parts) |p| {
        try writeLinearBf16(ckp, p.name, p.n, k, dst[at..][0 .. p.n * k], scratch, gpa);
        at += p.n * k;
    }
    try owned.append(gpa, buf);
    var t_out = ck.Tensor{ .buffer = buf, .offset = 0, .bytes = n * k * 2, .dtype = .bf16, .rank = 2 };
    t_out.shape[0] = n;
    t_out.shape[1] = k;
    return t_out;
}

const SlotSpec = struct {
    count: usize = 0,
    parts: [16]Part = undefined,
    n: usize = 0,
    k: usize = 0,
};

const NameBank = struct {
    q: [df2_q8.max_layers][64]u8 = undefined,
    k: [df2_q8.max_layers][64]u8 = undefined,
    v: [df2_q8.max_layers][64]u8 = undefined,
    o: [df2_q8.max_layers][64]u8 = undefined,
    g: [df2_q8.max_layers][64]u8 = undefined,
    u: [df2_q8.max_layers][64]u8 = undefined,
    d: [df2_q8.max_layers][64]u8 = undefined,
};

fn buildSpecs(
    bank: *NameBank,
    layers: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    ffn: usize,
    rank: usize,
    taps: usize,
) [df2_q8.max_slots]SlotSpec {
    var specs: [df2_q8.max_slots]SlotSpec = @splat(.{});
    const qw = heads * 128;
    const kvw = kv_heads * 128;
    specs[df2_q8.Slot.fc] = .{ .count = 1, .n = hidden, .k = hidden * taps };
    specs[df2_q8.Slot.fc].parts[0] = .{ .name = "fc.weight", .n = hidden };
    specs[df2_q8.Slot.hproj] = .{ .count = 1, .n = rank, .k = hidden };
    specs[df2_q8.Slot.hproj].parts[0] = .{ .name = "candidate_selector.hidden_projection.weight", .n = rank };
    specs[df2_q8.Slot.ctx_kv] = .{ .count = 2 * layers, .n = 2 * layers * kvw, .k = hidden };
    for (0..layers) |i| {
        const qn = std.fmt.bufPrint(&bank.q[i], "layers.{d}.self_attn.q_proj.weight", .{i}) catch unreachable;
        const kn = std.fmt.bufPrint(&bank.k[i], "layers.{d}.self_attn.k_proj.weight", .{i}) catch unreachable;
        const vn = std.fmt.bufPrint(&bank.v[i], "layers.{d}.self_attn.v_proj.weight", .{i}) catch unreachable;
        const on = std.fmt.bufPrint(&bank.o[i], "layers.{d}.self_attn.o_proj.weight", .{i}) catch unreachable;
        const gn = std.fmt.bufPrint(&bank.g[i], "layers.{d}.mlp.gate_proj.weight", .{i}) catch unreachable;
        const un = std.fmt.bufPrint(&bank.u[i], "layers.{d}.mlp.up_proj.weight", .{i}) catch unreachable;
        const dn = std.fmt.bufPrint(&bank.d[i], "layers.{d}.mlp.down_proj.weight", .{i}) catch unreachable;
        specs[df2_q8.Slot.ctx_kv].parts[2 * i] = .{ .name = kn, .n = kvw };
        specs[df2_q8.Slot.ctx_kv].parts[2 * i + 1] = .{ .name = vn, .n = kvw };
        var sq = SlotSpec{ .count = 3, .n = qw + 2 * kvw, .k = hidden };
        sq.parts[0] = .{ .name = qn, .n = qw };
        sq.parts[1] = .{ .name = kn, .n = kvw };
        sq.parts[2] = .{ .name = vn, .n = kvw };
        specs[df2_q8.Slot.layer(i, .qkv)] = sq;
        var so = SlotSpec{ .count = 1, .n = hidden, .k = qw };
        so.parts[0] = .{ .name = on, .n = hidden };
        specs[df2_q8.Slot.layer(i, .o)] = so;
        var sgu = SlotSpec{ .count = 2, .n = 2 * ffn, .k = hidden };
        sgu.parts[0] = .{ .name = gn, .n = ffn };
        sgu.parts[1] = .{ .name = un, .n = ffn };
        specs[df2_q8.Slot.layer(i, .gu)] = sgu;
        var sdn = SlotSpec{ .count = 1, .n = hidden, .k = ffn };
        sdn.parts[0] = .{ .name = dn, .n = hidden };
        specs[df2_q8.Slot.layer(i, .down)] = sdn;
    }
    return specs;
}

/// Streams NVFP4, Block-FP8, or BF16 DFlash2 linears directly into 4/8-bit NAX buffers with zero full-BF16 staging.
pub fn loadStore(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    ckp: *const ck.Checkpoint,
    layers: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    ffn: usize,
    rank: usize,
    taps: usize,
    bits: u8,
) !df2_q8.Store {
    var bank: NameBank = .{};
    const specs = buildSpecs(&bank, layers, hidden, heads, kv_heads, ffn, rank, taps);
    var dims_by_slot: [df2_q8.max_slots]?[2]usize = @splat(null);
    for (specs, 0..) |sp, si| {
        if (sp.count == 0) continue;
        for (sp.parts[0..sp.count]) |part| _ = try linearMeta(ckp, part.name, part.n, sp.k);
        if (plan.q8Eligible(sp.n, sp.k)) dims_by_slot[si] = .{ sp.n, sp.k };
    }
    var store = try df2_q8.Store.initAllocated(gpa, device, &dims_by_slot, bits);
    errdefer store.deinit();
    const workers = @min(8, @max(1, std.Thread.getCpuCount() catch 1));
    var threads: [8]?std.Thread = @splat(null);
    var work: [8]StreamWork = undefined;
    var failed = std.atomic.Value(bool).init(false);
    for (0..workers) |wi| {
        work[wi] = .{ .gpa = gpa, .ckp = ckp, .store = &store, .specs = &specs, .first = wi, .step = workers, .failed = &failed };
        threads[wi] = std.Thread.spawn(.{}, StreamWork.run, .{&work[wi]}) catch null;
        if (threads[wi] == null) work[wi].run();
    }
    for (threads) |th| if (th) |x| x.join();
    if (failed.load(.acquire)) return error.Q8PackFailed;
    return store;
}

const StreamWork = struct {
    gpa: std.mem.Allocator,
    ckp: *const ck.Checkpoint,
    store: *const df2_q8.Store,
    specs: *const [df2_q8.max_slots]SlotSpec,
    first: usize,
    step: usize,
    failed: *std.atomic.Value(bool),

    fn run(w: *const StreamWork) void {
        w.runAll() catch w.failed.store(true, .release);
    }

    fn runAll(w: *const StreamWork) !void {
        var scratch: std.ArrayList(u8) = .empty;
        defer scratch.deinit(w.gpa);
        var si = w.first;
        while (si < df2_q8.max_slots) : (si += w.step) {
            const ent = w.store.slots[si] orelse continue;
            const spec = &w.specs[si];
            const bits = w.store.bits;
            const ng = ent.k / q8.group;
            const rw = df2_q8.rowWords(ent.k, bits);
            const strip_bf16 = try w.gpa.alloc(u16, @min(strip_rows, ent.n) * ent.k);
            defer w.gpa.free(strip_bf16);
            if (w.store.tensor_units) {
                const l = df2_q8.linearLayout(ent.n, ent.k, bits);
                const tile_src = try w.gpa.alloc(u16, 32 * ent.k);
                defer w.gpa.free(tile_src);
                const tile_words = try w.gpa.alloc(u32, 32 * rw);
                defer w.gpa.free(tile_words);
                const tile_scales = try w.gpa.alloc(u16, 32 * ng);
                defer w.gpa.free(tile_scales);
                const tile_biases = try w.gpa.alloc(u16, 32 * ng);
                defer w.gpa.free(tile_biases);
                const out_w = ent.w.slice(u32, l.weightWords());
                const out_sb = ent.sb.slice(u16, l.metadataElements());
                var r0: usize = 0;
                while (r0 < ent.n) {
                    const rows = @min(strip_rows, ent.n - r0);
                    try readSlotStrip(w.ckp, spec, r0, rows, strip_bf16[0 .. rows * ent.k], &scratch, w.gpa);
                    var dr: usize = 0;
                    while (dr < rows) : (dr += 32) {
                        const live = @min(32, rows - dr);
                        const tile = (r0 + dr) / 32;
                        const slice = strip_bf16[dr * ent.k ..][0 .. live * ent.k];
                        if (bits == 4) {
                            df2_q8.packTileReg4Rows(slice, live, ent.n, ent.k, tile, tile_src, tile_words, tile_scales, tile_biases, out_w, out_sb);
                        } else {
                            try q8.packTileReg8Rows(slice, live, ent.n, ent.k, tile, tile_src, tile_words, tile_scales, tile_biases, out_w, out_sb);
                        }
                    }
                    r0 += rows;
                }
            } else {
                const out_w = ent.w.slice(u32, ent.n * rw);
                const out_s = ent.sb.slice(u16, ent.n * ng);
                const out_b = ent.biases.?.slice(u16, ent.n * ng);
                var r0: usize = 0;
                while (r0 < ent.n) {
                    const rows = @min(strip_rows, ent.n - r0);
                    try readSlotStrip(w.ckp, spec, r0, rows, strip_bf16[0 .. rows * ent.k], &scratch, w.gpa);
                    const dst_w = out_w[r0 * rw ..][0 .. rows * rw];
                    const dst_s = out_s[r0 * ng ..][0 .. rows * ng];
                    const dst_b = out_b[r0 * ng ..][0 .. rows * ng];
                    if (bits == 4) {
                        plan.quantize4(strip_bf16[0 .. rows * ent.k], rows, ent.k, dst_w, dst_s, dst_b);
                    } else {
                        q8.quantize(strip_bf16[0 .. rows * ent.k], rows, ent.k, dst_w, dst_s, dst_b);
                    }
                    r0 += rows;
                }
            }
        }
    }
};

fn readSlotStrip(
    ckp: *const ck.Checkpoint,
    spec: *const SlotSpec,
    r0: usize,
    rows: usize,
    dst_bf16: []u16,
    scratch: *std.ArrayList(u8),
    gpa: std.mem.Allocator,
) !void {
    var p_start: usize = 0;
    for (spec.parts[0..spec.count]) |part| {
        const p_end = p_start + part.n;
        const lo = @max(r0, p_start);
        const hi = @min(r0 + rows, p_end);
        if (lo < hi) {
            const take = hi - lo;
            try readRowsBf16(ckp, part.name, part.n, spec.k, lo - p_start, take, dst_bf16[(lo - r0) * spec.k ..][0 .. take * spec.k], scratch, gpa);
        }
        p_start = p_end;
    }
}
