//! Gemma 4 E2B/E4B fused per-layer gather (TF_CUDA_GEMMA4_FUSED_PLE_GATHER): layout, bounds and the exact row steps.
const std = @import("std");
const bf = @import("bf16_round");

pub const setting = "TF_CUDA_GEMMA4_FUSED_PLE_GATHER";
/// hidden_size_per_layer_input on every E-series checkpoint, and vocab_size_per_layer_input.
pub const width = 256;
pub const vocab = 262144;
/// rms_norm_eps of every admitted Gemma 4 config.
pub const eps: f32 = 1e-6;

pub const Variant = enum { e2b, e4b };
pub const Geometry = struct { hidden: u32, layers: u32 };

pub fn geometry(v: Variant) Geometry {
    return switch (v) {
        .e2b => .{ .hidden = 1536, .layers = 35 },
        .e4b => .{ .hidden = 2560, .layers = 42 },
    };
}

/// The stored table's element: either widens to fp32 exactly.
pub const Dtype = enum { bf16, f16 };

/// Table [vocab, stride], layer parts from column 0; a launch reads parts [first, first + count) to [rows, count, 256].
pub const Layout = struct { variant: Variant, dtype: Dtype, vocab: u32 = vocab, stride: u64, first: u32, count: u32 };

/// The kernel's scalars, each a bf16 value as MLX multiplies by it, and the norm's epsilon.
pub const Scalars = struct { scale: f32, token: f32, mix: f32, eps: f32 };

/// The scalars the CUDA forward passes for variant `v`.
pub fn scalars(v: Variant) Scalars {
    const hidden: f64 = @floatFromInt(geometry(v).hidden);
    return .{ .scale = round(@floatCast(1.0 / @sqrt(hidden))), .token = round(@sqrt(@as(f32, width))), .mix = round(@floatCast(@as(f64, std.math.sqrt1_2))), .eps = eps };
}

/// Device addresses of one launch, and the table's allocation in bytes.
pub const Device = struct { ids: u64, p: u64, table: u64, w: u64, out: u64, fault: u64, table_bytes: u64 };

pub const Error = error{
    PleGatherTokenOutOfRange,
    PleGatherVocab,
    PleGatherLayerSliceEmpty,
    PleGatherLayerSliceOutOfRange,
    PleGatherStrideTooShort,
    PleGatherStrideMisaligned,
    PleGatherTableMisaligned,
    PleGatherRowsMisaligned,
    PleGatherOutputMisaligned,
    PleGatherIdsMisaligned,
    PleGatherTableTruncated,
    PleGatherExtentOverflow,
    PleGatherGridTooLarge,
    PleGatherOutputAliases,
    PleGatherShape,
    PleGatherNonFiniteScalar,
    PleGatherEpsilon,
    PleGatherParity,
};

/// One line naming the setting and what was refused.
pub fn describe(e: Error) []const u8 {
    return switch (e) {
        error.PleGatherTokenOutOfRange => setting ++ ": a token id is past the per-layer table's rows",
        error.PleGatherVocab => setting ++ ": the per-layer table has no rows or more than 262144",
        error.PleGatherLayerSliceEmpty => setting ++ ": the layer slice is empty",
        error.PleGatherLayerSliceOutOfRange => setting ++ ": the layer slice runs past the model's layers",
        error.PleGatherStrideTooShort => setting ++ ": the table's row stride is shorter than every layer's parts",
        error.PleGatherStrideMisaligned => setting ++ ": the table's row stride is not a multiple of 16 bytes",
        error.PleGatherTableMisaligned => setting ++ ": the table's address is not 16-byte aligned",
        error.PleGatherRowsMisaligned => setting ++ ": the projected rows' address is not 16-byte aligned",
        error.PleGatherOutputMisaligned => setting ++ ": the output's address is not 16-byte aligned",
        error.PleGatherIdsMisaligned => setting ++ ": the token ids' or fault word's address is not 4-byte aligned",
        error.PleGatherTableTruncated => setting ++ ": the table holds fewer bytes than its rows and stride need",
        error.PleGatherExtentOverflow => setting ++ ": a byte extent overflows 64 bits",
        error.PleGatherGridTooLarge => setting ++ ": rows times parts times 256 is past a 32-bit index",
        error.PleGatherOutputAliases => setting ++ ": the output overlaps the table, projected rows, norm weight, ids or fault word",
        error.PleGatherShape => setting ++ ": a host buffer's length does not match the launch",
        error.PleGatherNonFiniteScalar => setting ++ ": a scalar is NaN or infinite",
        error.PleGatherEpsilon => setting ++ ": the norm's epsilon is not positive",
        error.PleGatherParity => setting ++ ": the fused rows differ from the unfused gather's",
    };
}

fn elem(l: Layout) u64 {
    return switch (l.dtype) {
        .bf16, .f16 => 2,
    };
}

/// The layout's own bounds, and the grid `rows` launches.
pub fn check(l: Layout, rows: usize) Error!void {
    const layers = geometry(l.variant).layers;
    if (l.vocab == 0 or l.vocab > vocab) return error.PleGatherVocab;
    if (l.count == 0) return error.PleGatherLayerSliceEmpty;
    if (l.first >= layers or l.count > layers - l.first) return error.PleGatherLayerSliceOutOfRange;
    if (l.stride < @as(u64, layers) * width) return error.PleGatherStrideTooShort;
    if (l.stride % (16 / elem(l)) != 0) return error.PleGatherStrideMisaligned;
    const bytes = std.math.mul(u64, std.math.mul(u64, l.vocab, l.stride) catch return error.PleGatherExtentOverflow, elem(l)) catch return error.PleGatherExtentOverflow;
    if (bytes > std.math.maxInt(i64)) return error.PleGatherExtentOverflow; // the kernel indexes in 64-bit signed
    const values = std.math.mul(u64, std.math.mul(u64, rows, l.count) catch return error.PleGatherGridTooLarge, width) catch return error.PleGatherGridTooLarge;
    if (values > std.math.maxInt(i32)) return error.PleGatherGridTooLarge;
}

pub fn checkIds(l: Layout, ids: []const u32) Error!void {
    for (ids) |id| if (id >= l.vocab) return error.PleGatherTokenOutOfRange;
}

pub fn checkScalars(c: Scalars) Error!void {
    for ([_]f32{ c.scale, c.token, c.mix, c.eps }) |v| if (!std.math.isFinite(v)) return error.PleGatherNonFiniteScalar;
    if (!(c.eps > 0)) return error.PleGatherEpsilon;
}

/// A launch's device addresses: alignment, the table's size, and an output overlapping nothing it reads.
pub fn checkDevice(l: Layout, rows: usize, d: Device) Error!void {
    try check(l, rows);
    if (d.table % 16 != 0) return error.PleGatherTableMisaligned;
    if (d.p % 16 != 0) return error.PleGatherRowsMisaligned;
    if (d.out % 16 != 0) return error.PleGatherOutputMisaligned;
    if (d.ids % 4 != 0 or d.fault % 4 != 0) return error.PleGatherIdsMisaligned;
    if (d.table_bytes < l.vocab * l.stride * elem(l)) return error.PleGatherTableTruncated;
    const part_bytes = @as(u64, rows) * l.count * width * 2;
    const spans = [_][2]u64{ .{ d.table, d.table_bytes }, .{ d.p, part_bytes }, .{ d.w, width * 2 }, .{ d.ids, @as(u64, rows) * 4 }, .{ d.fault, 4 } };
    const out_end = std.math.add(u64, d.out, part_bytes) catch return error.PleGatherExtentOverflow;
    for (spans) |s| {
        const end = std.math.add(u64, s[0], s[1]) catch return error.PleGatherExtentOverflow;
        if (part_bytes != 0 and d.out < end and s[0] < out_end) return error.PleGatherOutputAliases;
    }
}

/// Host buffers of one launch: lengths, the layout and every id.
pub fn checkHost(l: Layout, ids: []const u32, p: []const u16, table: []const u16, w: []const u16, out: []const u16) Error!void {
    try check(l, ids.len);
    const n = ids.len * l.count * width;
    if (p.len != n or out.len != n or w.len != width) return error.PleGatherShape;
    if (table.len < l.vocab * l.stride) return error.PleGatherTableTruncated;
    try checkIds(l, ids);
}

pub fn round(v: f32) f32 {
    return bf.round32(v);
}

/// The fp32 value of a stored element: exact for both dtypes.
pub fn widen(d: Dtype, bits: u16) f32 {
    return switch (d) {
        .bf16 => bf.value(bits),
        .f16 => @floatCast(@as(f16, @bitCast(bits))),
    };
}

/// gemma4_ple.cuh's steps for one (row, part): 64 threads of 4 values, a 32-lane butterfly, two warp sums.
fn part(p: *const [width]u16, t: *const [width]u16, d: Dtype, w: *const [width]u16, out: *[width]u16, c: Scalars) void {
    var x: [width]f32 = undefined;
    var acc: [64]f32 = undefined;
    for (&acc, 0..) |*a, th| {
        a.* = 0;
        for (0..4) |i| {
            const k = th * 4 + i;
            x[k] = round(bf.value(p[k]) * c.scale);
            a.* = a.* + x[k] * x[k];
        }
    }
    var s: usize = 1;
    while (s < 32) : (s <<= 1) {
        const prev = acc;
        for (&acc, 0..) |*a, th| a.* = prev[th] + prev[th ^ s];
    }
    const mean = (acc[0] + acc[32]) / 256.0 + c.eps;
    const inv: f32 = @floatCast(1.0 / @sqrt(@as(f64, mean)));
    for (out, 0..) |*o, k| {
        const y = round(bf.value(w[k]) * round(x[k] * inv));
        const tt = round(widen(d, t[k]) * c.token);
        o.* = bf.bits(round(y + tt) * c.mix);
    }
}

/// The unfused path: each id's parts copied out of the table first, then the rows kernel over the copies.
pub fn unfused(a: std.mem.Allocator, l: Layout, ids: []const u32, p: []const u16, table: []const u16, w: []const u16, out: []u16, c: Scalars) (Error || error{OutOfMemory})!void {
    try checkHost(l, ids, p, table, w, out);
    try checkScalars(c);
    const span = l.count * width;
    const rows = try a.alloc(u16, ids.len * span);
    defer a.free(rows);
    for (ids, 0..) |id, r| @memcpy(rows[r * span ..][0..span], table[@intCast(id * l.stride + l.first * width)..][0..span]);
    for (0..ids.len * l.count) |j| part(p[j * width ..][0..width], rows[j * width ..][0..width], l.dtype, w[0..width], out[j * width ..][0..width], c);
}

/// The fused path: each part's table values read in place at ids[row] * stride + (first + part) * 256.
pub fn fused(l: Layout, ids: []const u32, p: []const u16, table: []const u16, w: []const u16, out: []u16, c: Scalars) Error!void {
    try checkHost(l, ids, p, table, w, out);
    try checkScalars(c);
    for (ids, 0..) |id, r| for (0..l.count) |q| {
        const j = r * l.count + q;
        const from: usize = @intCast(id * l.stride + (l.first + q) * width);
        part(p[j * width ..][0..width], table[from..][0..width], l.dtype, w[0..width], out[j * width ..][0..width], c);
    };
}

/// Bit-for-bit equality of two outputs, NaN payloads included.
pub fn compare(want: []const u16, got: []const u16) Error!void {
    if (want.len != got.len) return error.PleGatherShape;
    if (!std.mem.eql(u16, want, got)) return error.PleGatherParity;
}
