//! Core lane NT32 packing and fixed member K split, independent of active rows.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const checkpoint = core.checkpoint_metal;
const row = core.row_projection;
const lane = core.lane_projection;

pub const Ref = struct { buffer: mtl.Buffer, offset: usize = 0 };
/// Zero-copy TFQ3 (3/4/5-bit 2D-AffineCoset/half4) matrix references; `sr_split != 0` fuses two contiguous tensors.
pub const Tfq3 = struct { words: Ref, scales: Ref, tables: Ref, sr_split: u32 = 0 };
pub const SnMat = if (@hasDecl(core, "sensenova_loop")) union(enum) {
    bf16: core.sensenova_loop.linear_gpu.Bf16Matrix,
    awq: core.sensenova_loop.linear_gpu.AwqMatrix,
} else void;
pub const SnRun = if (@hasDecl(core, "sensenova_loop")) struct { mat: SnMat, first: u32 } else void;
pub const SnLinear = if (@hasDecl(core, "sensenova_loop")) struct { runs: []const SnRun, n: u32, k: u32 } else void;
pub const Exlr8Rows = if (@hasDecl(core, "exlr8_dense_gpu")) struct { tables: core.exlr8_dense_gpu.Tables, n: u32, k: u32 } else void;
pub const Exlr8Weight = if (@hasDecl(core, "exlr8") and @hasDecl(core, "exlr8_projection") and @hasDecl(core, "sensenova_loop")) union(enum) {
    trellis: struct { layout: core.exlr8.pack.Trellis, tables: core.exlr8_projection.Tables },
    bf16: core.sensenova_loop.linear_gpu.Bf16Matrix,
    rows: Exlr8Rows,
} else void;
pub const Exl3Bf16Mat = struct { weight: mtl.Buffer, offset: usize = 0, n: u32, k: u32 };
pub const Exl3NaxRepack = if (@hasDecl(core, "exl3_nax")) struct { kind: core.exl3_nax.FastKind, buf: mtl.Buffer, offset: usize } else void;
pub const Exl3Entry = if (@hasDecl(core, "exl3_projection")) struct { mat: core.exl3_projection.Matrix, nax: ?Exl3NaxRepack = null } else void;
pub const Exl3Mat = if (@hasDecl(core, "exl3_projection")) union(enum) { exl3: Exl3Entry, bf16: Exl3Bf16Mat } else void;
pub const Exl3Run = if (@hasDecl(core, "exl3_projection")) struct { mat: Exl3Mat, first: u32 } else void;
pub const Exl3Linear = if (@hasDecl(core, "exl3_projection")) struct { runs: []const Exl3Run, n: u32, k: u32 } else void;

/// A device matrix; `runs` non-empty means fused members of different widths. `gn`: the checkpoint's rows (0 = `n`).
pub const Linear = struct {
    words: Ref,
    pairs: Ref,
    n: u32,
    k: u32,
    tile: u32,
    slices: u32,
    raw: ?row.Weights = null,
    bits: u8 = 4,
    group: u32 = 64,
    runs: []const Run = &.{},
    gn: usize = 0,
    sn: ?SnLinear = null,
    exlr8: ?Exlr8Weight = null,
    exl3: ?Exl3Linear = null,
    tfq3: ?Tfq3 = null,
    bf16: ?Ref = null,
    plain: bool = false, // 4-bit g64 words left in lane_projection.weight_layout for qk, not reordered for tf_lane_reg
    reg_copy: ?Ref = null, // the same words in reg_layout beside them, which only the A/B tools make
    bytes: bool = false, // widened low-bit codes, one byte each; pairs retain the existing lane metadata
};
/// One product inside a mixed fused matrix, writing output columns [first, first + linear.n).
pub const Run = struct { linear: Linear, first: u32 };
/// Staged tensors: `gn` the part's rows when `weight.shape[0]` is a slice, `whole` its tensor's rows as a block.
pub const Triple = struct { weight: checkpoint.Tensor, scales: checkpoint.Tensor, biases: checkpoint.Tensor, bits: u8 = 4, group: u32 = 64, gn: usize = 0, whole: usize = 0 };

pub fn split(n: usize, k: usize) !u32 {
    if (n == 0 or k == 0 or n % 4 != 0 or k % 64 != 0) return error.BadProjectionShape;
    var slices: u32 = 1;
    while (slices < 8 and (n + 31) / 32 * slices < 1024 and k / 64 / (2 * slices) >= 8) slices *= 2;
    return slices;
}

/// K splits fastest on an M5 Ultra, each shape streamed over every layer's matrix (tf-qwen27-bench QWEN27_DISTINCT).
fn m5Split(n: usize, k: usize) ?u32 {
    const table = [_]struct { n: usize, k: usize, sk: u32 }{ .{ .n = 10240, .k = 5120, .sk = 2 }, .{ .n = 6240, .k = 5120, .sk = 4 }, .{ .n = 5120, .k = 6144, .sk = 4 }, .{ .n = 12288, .k = 5120, .sk = 2 }, .{ .n = 2048, .k = 5120, .sk = 8 }, .{ .n = 5120, .k = 17408, .sk = 4 } };
    for (table) |t| if (t.n == n and t.k == k) return t.sk;
    return null;
}

/// Prompt-row K splits fastest at 128 rows on an M5; prompt rows may differ in bits from decoded rows.
pub fn promptSplit(n: usize, k: usize) ?u32 {
    const table = [_]struct { n: usize, k: usize, sk: u32 }{ .{ .n = 34816, .k = 5120, .sk = 1 }, .{ .n = 10240, .k = 5120, .sk = 1 }, .{ .n = 5120, .k = 17408, .sk = 2 }, .{ .n = 5120, .k = 6144, .sk = 2 }, .{ .n = 12288, .k = 5120, .sk = 2 } };
    for (table) |t| if (t.n == n and t.k == k) return t.sk;
    return null;
}

/// A tensor-unit lane matrix's split: 4-bit g64 its M5 table; 5/6-bit g64 keep v1.3.4's `split` (its fp32 K order).
pub fn laneSplit(bits: u8, group: u32, key: Split) u32 {
    return if (bits == 4 and group == 64) key.m5 orelse key.slices else key.slices;
}

/// A prompt pass's split: 5/6/8-bit g64 keep the decode split (their plain kernel's fp32 K order); 4-bit its table.
pub fn promptSlices(bits: u8, group: u32, gn: usize, k: usize, slices: u32) u32 {
    if (group == 64 and (bits == 5 or bits == 6 or bits == 8)) return slices;
    return promptSplit(gn, k) orelse slices;
}

/// A part's rows in the checkpoint, which are the staged rows on one Mac.
fn globalRows(p: Triple) usize {
    return if (p.gn != 0) p.gn else p.weight.shape[0];
}

/// The checkpoint tensor's rows, which the split keys on: a block of one tensor keys the whole tensor.
fn tensorRows(p: Triple) usize {
    return if (p.whole != 0) p.whole else globalRows(p);
}

/// The fused matrix's rows in the checkpoint: what the M5 and prompt tables key on.
fn splitRows(parts: []const Triple) usize {
    var rows: usize = 0;
    for (parts) |p| rows += globalRows(p);
    return rows;
}

/// The K split a staged matrix takes: the tensor's rows key the fp32 order, the fused checkpoint rows the M5 table.
pub const Split = struct { slices: u32, m5: ?u32 };

fn splitFor(parts: []const Triple, k: usize) !Split {
    return .{ .slices = try split(tensorRows(parts[0]), k), .m5 = m5Split(splitRows(parts), k) };
}

pub fn prepare(device: mtl.Device, allocator: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), parts: []const Triple, tile: u32) !Linear {
    return prepareWithBytes(device, allocator, owned, parts, tile, false);
}

/// The same validated packing, with an explicitly permitted byte-code representation.
pub fn prepareWithBytes(device: mtl.Device, allocator: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), parts: []const Triple, tile: u32, allow_bytes: bool) !Linear {
    if (tile != 32 or parts.len == 0) return error.BadProjectionShape;
    const bits = parts[0].bits;
    const group = parts[0].group;
    if (bits == 0 or bits > 8 or group == 0) return error.BadAffineMetadata;
    // the checkpoint's packed width, whole on every rank's member
    const k = parts[0].weight.shape[1] * 32 / bits;
    if (k == 0 or k % group != 0) return error.BadAffineMetadata;
    // The split keys on the leading part's tensor; the fused checkpoint rows key the M5 table.
    const gn = splitRows(parts);
    const key = try splitFor(parts, k);
    var slices = key.slices;
    var n: usize = 0;
    for (parts) |p| {
        const rows = p.weight.shape[0];
        if (p.bits != bits or p.group != group) return error.BadAffineMetadata;
        if (p.weight.rank != 2 or p.weight.dtype != .u32 or p.weight.shape[1] * 32 != k * bits or rows % 4 != 0) return error.BadProjectionShape;
        if (p.scales.dtype != .bf16 or p.biases.dtype != .bf16 or p.scales.rank != 2 or p.biases.rank != 2 or p.scales.shape[0] != rows or p.biases.shape[0] != rows or p.scales.shape[1] != k / group or p.biases.shape[1] != k / group) return error.BadAffineMetadata;
        n = try std.math.add(usize, n, rows);
    }
    if (allow_bytes) {
        if (bits != 5 or group != 64 or n % 32 != 0 or !device.tensorUnits()) return error.BadProjectionByteFormat;
        return prepareBytes(device, allocator, owned, parts, k, tile);
    }
    if (!device.tensorUnits() or n % tile != 0) return prepareRows(device, allocator, owned, parts, n, k, tile, slices, gn);
    slices = laneSplit(bits, group, key);
    if (bits != 4 or group != 64) return prepareLanes(device, allocator, owned, parts, n, k, tile, slices, gn);
    const w = try device.buffer(n * k / 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    owned.append(allocator, w) catch |err| {
        w.deinit();
        return err;
    };
    const sb = try device.buffer(n * (k / 64) * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    owned.append(allocator, sb) catch |err| {
        sb.deinit();
        return err;
    };
    const dst = w.slice(u32, n * k / 8);
    const pair = sb.slice(u16, n * (k / 64) * 2);
    var base: usize = 0;
    const groups = k / 64;
    for (parts) |p| {
        const rows = p.weight.shape[0];
        const words = p.weight.host(u32);
        const scales = p.scales.host(u16);
        const biases = p.biases.host(u16);
        for (0..rows) |r| for (0..groups) |g| {
            const src = r * (k / 8) + g * 8;
            const to = (((base + r) / tile) * groups + g) * tile * 8 + ((base + r) % tile) * 8;
            @memcpy(dst[to..][0..8], words[src..][0..8]);
            pair[(g * n + base + r) * 2] = scales[r * groups + g];
            pair[(g * n + base + r) * 2 + 1] = biases[r * groups + g];
        };
        base += rows;
    }
    return .{ .words = .{ .buffer = w }, .pairs = .{ .buffer = sb }, .n = @intCast(n), .k = @intCast(k), .tile = tile, .slices = slices, .gn = gn };
}

test "stacked gate-up keeps the member K split rather than recomputing it from stacked width" {
    try std.testing.expectEqual(@as(u32, 2), try split(17408, 5120));
    try std.testing.expectEqual(@as(u32, 1), try split(34816, 5120));
    try std.testing.expectEqual(@as(u32, 8), try split(48, 5120));
    try std.testing.expectEqual(@as(u32, 8), try split(6144, 5120));
    try std.testing.expectEqual(@as(u32, 8), try split(5120, 17408));
}

/// A staged matrix of `rows` rows whose checkpoint matrix has `gn` (0: the rows are the whole matrix).
fn tri(rows: usize, gn: usize, blank: checkpoint.Tensor) Triple {
    var t = blank;
    t.shape[0] = rows;
    return .{ .weight = t, .scales = t, .biases = t, .gn = gn };
}

test "a rank's row slice keeps the checkpoint matrix's K split" {
    const blank: checkpoint.Tensor = .{ .buffer = undefined, .offset = 0, .bytes = 0, .dtype = .u32 };
    // gate | up: a rank stages 8,704 rows a member of the checkpoint's 17,408, so the leading member keys 2, not 4.
    const gate = [2]Triple{ tri(8704, 17408, blank), tri(8704, 17408, blank) };
    try std.testing.expectEqual(@as(usize, 17408), globalRows(gate[0]));
    try std.testing.expectEqual(@as(u32, 2), try split(globalRows(gate[0]), 5120));
    try std.testing.expectEqual(@as(u32, 4), try split(gate[0].weight.shape[0], 5120));
    // The fused matrix's checkpoint rows double, as the single Mac's stack: 34,816, the tables' key.
    try std.testing.expectEqual(@as(usize, 34816), splitRows(&gate));
    // q: 12,288 checkpoint rows, 6,144 a rank's, 4 and 8 slices.
    const q = tri(6144, 12288, blank);
    try std.testing.expectEqual(@as(u32, 4), try split(globalRows(q), 5120));
    try std.testing.expectEqual(@as(u32, 8), try split(q.weight.shape[0], 5120));
    // down_proj: the M5 and prompt tables hold the checkpoint's 5,120 rows over 17,408, which a rank's 2,560 miss.
    const down = tri(2560, 5120, blank);
    try std.testing.expectEqual(@as(?u32, 4), m5Split(splitRows(&.{down}), 17408));
    try std.testing.expectEqual(@as(?u32, null), m5Split(down.weight.shape[0], 17408));
    try std.testing.expectEqual(@as(?u32, 2), promptSplit(splitRows(&.{down}), 17408));
    try std.testing.expectEqual(@as(?u32, null), promptSplit(down.weight.shape[0], 17408));
    // q | k | v: three blocks of one 10,240-row tensor, so the blocks' checkpoint rows sum to its width.
    var qkv = [3]Triple{ tri(1024, 2048, blank), tri(1024, 2048, blank), tri(3072, 6144, blank) };
    for (&qkv) |*part| part.whole = 10240;
    try std.testing.expectEqual(@as(usize, 10240), splitRows(&qkv));
    try std.testing.expectEqual(@as(?u32, 2), m5Split(splitRows(&qkv), 5120));
    try std.testing.expectEqual(@as(?u32, 1), promptSplit(splitRows(&qkv), 5120));
    // The tensor's 10,240 rows key 4, as main's single tensor did; keyed on the block's 2,048 it would take 8.
    try std.testing.expectEqual(@as(u32, 4), try split(tensorRows(qkv[0]), 5120));
    try std.testing.expectEqual(@as(u32, 8), try split(globalRows(qkv[0]), 5120));
    // A rank's three local blocks are 5,120 rows and key neither table, so the fallback split would stand.
    var local: usize = 0;
    for (qkv) |part| local += part.weight.shape[0];
    try std.testing.expectEqual(@as(usize, 5120), local);
    try std.testing.expectEqual(@as(?u32, null), m5Split(local, 5120));
    try std.testing.expectEqual(@as(?u32, null), promptSplit(local, 5120));
}

test "every one-Mac stack keeps main's K split" {
    const blank: checkpoint.Tensor = .{ .buffer = undefined, .offset = 0, .bytes = 0, .dtype = .u32 };
    // One Mac stages every block whole: `gn` the checkpoint's rows, `whole` the tensor's when the parts block one.
    const Table = struct { rows: [3]usize, len: usize, whole: usize, k: usize, slices: u32, m5: ?u32 };
    const table = [_]Table{
        .{ .rows = .{ 2048, 2048, 6144 }, .len = 3, .whole = 10240, .k = 5120, .slices = 4, .m5 = 2 },
        .{ .rows = .{ 12288, 0, 0 }, .len = 1, .whole = 0, .k = 5120, .slices = 4, .m5 = 2 },
        .{ .rows = .{ 1024, 1024, 0 }, .len = 2, .whole = 0, .k = 5120, .slices = 8, .m5 = 8 },
        .{ .rows = .{ 5120, 0, 0 }, .len = 1, .whole = 0, .k = 6144, .slices = 8, .m5 = 4 },
        .{ .rows = .{ 17408, 17408, 0 }, .len = 2, .whole = 0, .k = 5120, .slices = 2, .m5 = null },
        .{ .rows = .{ 5120, 0, 0 }, .len = 1, .whole = 0, .k = 17408, .slices = 8, .m5 = 4 },
        .{ .rows = .{ 6144, 48, 48 }, .len = 3, .whole = 0, .k = 5120, .slices = 8, .m5 = 4 },
        .{ .rows = .{ 248320, 0, 0 }, .len = 1, .whole = 0, .k = 5120, .slices = 1, .m5 = null },
    };
    for (table) |t| {
        var parts: [3]Triple = undefined;
        for (t.rows[0..t.len], parts[0..t.len]) |rows, *p| {
            p.* = .{ .weight = blank, .scales = blank, .biases = blank, .gn = rows, .whole = t.whole };
        }
        const key = try splitFor(parts[0..t.len], t.k);
        try std.testing.expectEqual(t.slices, key.slices);
        try std.testing.expectEqual(t.m5, key.m5);
    }
}

fn prepareRows(device: mtl.Device, allocator: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), parts: []const Triple, n: usize, k: usize, tile: u32, slices: u32, gn: usize) !Linear {
    const options = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const bits: usize = parts[0].bits;
    const ng = k / parts[0].group;
    const row_bytes = k * bits / 8;
    const srow_words = k * bits / 32;
    const w = try own(device, allocator, owned, n * row_bytes, options);
    const scale = try own(device, allocator, owned, n * ng * 2, options);
    const bias = try own(device, allocator, owned, n * ng * 2, options);
    var base: usize = 0;
    for (parts) |p| {
        const rows = p.weight.shape[0];
        const words = p.weight.host(u32);
        const scales = p.scales.host(u16);
        const biases = p.biases.host(u16);
        for (0..rows) |r| {
            @memcpy(w.contents()[(base + r) * row_bytes ..][0..row_bytes], std.mem.sliceAsBytes(words[r * srow_words ..][0..srow_words]));
            @memcpy(scale.contents()[(base + r) * ng * 2 ..][0 .. ng * 2], std.mem.sliceAsBytes(scales[r * ng ..][0..ng]));
            @memcpy(bias.contents()[(base + r) * ng * 2 ..][0 .. ng * 2], std.mem.sliceAsBytes(biases[r * ng ..][0..ng]));
        }
        base += rows;
    }
    const raw = row.Weights{ .w = w, .scales = scale, .biases = bias, .n = n, .k = k, .group = parts[0].group, .bits = parts[0].bits, .sum = .f32 };
    try raw.validate();
    return .{ .words = .{ .buffer = w }, .pairs = .{ .buffer = scale }, .n = @intCast(n), .k = @intCast(k), .tile = tile, .slices = slices, .raw = raw, .bits = parts[0].bits, .group = parts[0].group, .gn = gn };
}

/// Widths other than 4/64 on tensor units: lane_projection.weight_layout byte copies; 8-bit g64 then takes reg order.
pub fn prepareLanes(device: mtl.Device, allocator: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), parts: []const Triple, n: usize, k: usize, tile: u32, slices: u32, gn: usize) !Linear {
    const options = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const layout = lane.Layout{ .n = n, .k = k, .format = .{ .bits = parts[0].bits, .group = parts[0].group }, .sk = slices };
    try layout.validate();
    const w = try own(device, allocator, owned, layout.weightWords() * 4, options);
    const sb = try own(device, allocator, owned, layout.metadataElements() * 2, options);
    var base: usize = 0;
    for (parts) |p| {
        packTiles(.{ .words = p.weight.host(u32), .scales = p.scales.host(u16), .biases = p.biases.host(u16), .rows = p.weight.shape[0] }, base, n, k, parts[0].bits, parts[0].group, w.slice(u32, layout.weightWords()), sb.slice(u16, layout.metadataElements()));
        base += p.weight.shape[0];
    }
    if (parts[0].bits == 8 and parts[0].group == 64) try lane.regOrder8(w.slice(u32, layout.weightWords()), n, k);
    return .{ .words = .{ .buffer = w }, .pairs = .{ .buffer = sb }, .n = @intCast(n), .k = @intCast(k), .tile = tile, .slices = slices, .bits = parts[0].bits, .group = parts[0].group, .gn = gn };
}

/// One member as stored: words [rows][k*bits/32], scales and biases [rows][k/group].
pub const Member = struct { words: []const u32, scales: []const u16, biases: []const u16, rows: usize };

/// A member's codes one byte each, [rows][k], from the low-bit-first stream.
pub fn widenCodes(p: Member, k: usize, bits: usize, out: []u8) void {
    const row_words = k * bits / 32;
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    for (0..p.rows) |r| {
        const src = p.words[r * row_words ..][0..row_words];
        for (0..k) |i| {
            const at = i * bits;
            const shift: u5 = @intCast(at % 32);
            var code: u32 = src[at / 32] >> shift;
            if (@as(usize, shift) + bits > 32) code |= src[at / 32 + 1] << @intCast(32 - @as(u32, shift));
            out[r * k + i] = @intCast(code & mask);
        }
    }
}

test "widenCodes reads the 5-bit stream across word edges" {
    const k = 64;
    var w5: [k * 5 / 32]u32 = @splat(0);
    for (0..k) |i| {
        const c: u32 = @intCast((i * 7) % 32);
        const at = i * 5;
        w5[at / 32] |= c << @intCast(at % 32);
        if (at % 32 > 27) w5[at / 32 + 1] |= c >> @intCast(32 - at % 32);
    }
    var out: [k]u8 = undefined;
    widenCodes(.{ .words = &w5, .scales = &.{0}, .biases = &.{0}, .rows = 1 }, k, 5, &out);
    try std.testing.expectEqual(@as(u8, 0), out[0]);
    try std.testing.expectEqual(@as(u8, 7), out[1]);
    try std.testing.expectEqual(@as(u8, 14), out[2]);
    try std.testing.expectEqual(@as(u8, 21), out[3]);
    try std.testing.expectEqual(@as(u8, 28), out[4]);
    try std.testing.expectEqual(@as(u8, 3), out[5]); // bits 25..29
    try std.testing.expectEqual(@as(u8, 10), out[6]); // bits 30..34: across a word edge
    try std.testing.expectEqual(@as(u8, 17), out[7]);
}

/// `parts` as byte codes [n][k] and lane metadata [k/group][n][scale, bias]: a `bytes` matrix.
pub fn prepareBytes(device: mtl.Device, allocator: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), parts: []const Triple, k: usize, tile: u32) !Linear {
    var n: usize = 0;
    for (parts) |p| n += p.weight.shape[0];
    const options = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const group = parts[0].group;
    const ng = k / group;
    const w = try own(device, allocator, owned, n * k, options);
    const sb = try own(device, allocator, owned, ng * n * 4, options);
    const codes = w.slice(u8, n * k);
    const meta = sb.slice(u16, ng * n * 2);
    var base: usize = 0;
    for (parts) |p| {
        const rows = p.weight.shape[0];
        widenCodes(.{ .words = p.weight.host(u32), .scales = p.scales.host(u16), .biases = p.biases.host(u16), .rows = rows }, k, p.bits, codes[base * k ..][0 .. rows * k]);
        const scales = p.scales.host(u16);
        const biases = p.biases.host(u16);
        for (0..rows) |r| for (0..ng) |g| {
            meta[(g * n + base + r) * 2] = scales[r * ng + g];
            meta[(g * n + base + r) * 2 + 1] = biases[r * ng + g];
        };
        base += rows;
    }
    const key = try splitFor(parts, k);
    return .{ .words = .{ .buffer = w }, .pairs = .{ .buffer = sb }, .n = @intCast(n), .k = @intCast(k), .tile = tile, .slices = key.slices, .bits = parts[0].bits, .group = @intCast(group), .gn = splitRows(parts), .bytes = true };
}

/// Copies a member's rows into lane_projection.weight_layout rows [base, base + rows), bytes unchanged.
pub fn packTiles(p: Member, base: usize, n: usize, k: usize, bits: usize, group: usize, out_w: []u32, out_sb: []u16) void {
    const ng = k / group;
    const wp = group * bits / 32;
    for (0..p.rows) |r| for (0..ng) |g| {
        const at = base + r;
        @memcpy(out_w[((at / 32 * ng + g) * 32 + at % 32) * wp ..][0..wp], p.words[(r * ng + g) * wp ..][0..wp]);
        out_sb[(g * n + at) * 2] = p.scales[r * ng + g];
        out_sb[(g * n + at) * 2 + 1] = p.biases[r * ng + g];
    };
}

test "a stack packed member by member equals the core lane pack of the whole matrix" {
    const a = std.testing.allocator;
    const n = 64;
    const k = 256;
    var rng = std.Random.DefaultPrng.init(7);
    for ([_]u8{ 4, 6, 8 }) |bits| for ([_]usize{ 32, 64, 128 }) |group| {
        const l = lane.Layout{ .n = n, .k = k, .format = .{ .bits = bits, .group = group } };
        const w = try a.alloc(u32, l.weightWords());
        defer a.free(w);
        const sb = try a.alloc(u16, n * (k / group) * 2);
        defer a.free(sb);
        rng.random().bytes(std.mem.sliceAsBytes(w));
        rng.random().bytes(std.mem.sliceAsBytes(sb));
        const scales = sb[0 .. n * (k / group)];
        const biases = sb[n * (k / group) ..];
        const want_w = try a.alloc(u32, w.len);
        defer a.free(want_w);
        const want_sb = try a.alloc(u16, l.metadataElements());
        defer a.free(want_sb);
        try lane.pack(l, w, scales, biases, want_w, want_sb);
        const got_w = try a.alloc(u32, w.len);
        defer a.free(got_w);
        const got_sb = try a.alloc(u16, want_sb.len);
        defer a.free(got_sb);
        const row_words = w.len / n;
        const ng = k / group;
        for ([_][2]usize{ .{ 0, 32 }, .{ 32, 16 }, .{ 48, 16 } }) |part| packTiles(.{ .words = w[part[0] * row_words ..][0 .. part[1] * row_words], .scales = scales[part[0] * ng ..][0 .. part[1] * ng], .biases = biases[part[0] * ng ..][0 .. part[1] * ng], .rows = part[1] }, part[0], n, k, bits, group, got_w, got_sb);
        try std.testing.expectEqualSlices(u32, want_w, got_w);
        try std.testing.expectEqualSlices(u16, want_sb, got_sb);
    };
}

fn own(device: mtl.Device, allocator: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), bytes: usize, options: usize) !mtl.Buffer {
    const b = try device.buffer(bytes, options);
    owned.append(allocator, b) catch |err| {
        b.deinit();
        return err;
    };
    return b;
}
