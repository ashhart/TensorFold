//! The composed stage 1 closures: Q4 affine projection and Q4-table embedding over gathered, dequantized rows.
const std = @import("std");
const commands = @import("commands.zig");
const dispatch = @import("dispatch.zig");
const params = @import("stage1_params");
const tensor = @import("tensor.zig");
const arena_mod = @import("arena.zig");
const ops_mod = @import("ops.zig");
const tile = @import("tile.zig");
const Commands = commands.Commands;
const Arena = arena_mod.Arena;
const Ops = ops_mod.Ops;
const View = tensor.View;
const Error = dispatch.Error;

/// Stage 1 serves Q4, group 64, transposed weights only; wider coverage is later work, not a silent pass.
pub const group_size: u64 = 64;
pub const bits: u64 = 4;

/// The device numbers the chunk planner shapes itself around.
pub const Limits = struct { max_range: u64, alignment: u64 };

// n rows per qmm chunk (0 if w fits one binding); k%64==0; w/scale starts stay aligned and even for bf16 views.
pub fn chunkRows(l: Limits, k: u64, n: u64) Error!u64 {
    const row_w = k / 2; // k/8 u32 words per row
    const row_s = k / 32; // k/64 bf16 scales (or biases) per row
    if (n *| row_w <= l.max_range) return 0;
    const step_w = l.alignment / std.math.gcd(l.alignment, row_w);
    const step_s = l.alignment / std.math.gcd(l.alignment, row_s);
    const raw_step = std.math.mul(u64, step_w / std.math.gcd(step_w, step_s), step_s) catch return error.TooLarge;
    const step = if (raw_step % 2 == 1) (std.math.mul(u64, raw_step, 2) catch return error.TooLarge) else raw_step;
    const group_bytes = std.math.mul(u64, step, row_w) catch return error.TooLarge;
    if (group_bytes > l.max_range) return error.TooLarge;
    return (l.max_range / group_bytes) * step;
}

/// Rejects any byte-range intersection between output and projection inputs before single or chunked dispatch.
pub fn checkProjectAliasing(out: View, x: View, w: View, scales: View, biases: View) Error!void {
    if (out.overlaps(x) or out.overlaps(w) or out.overlaps(scales) or out.overlaps(biases)) return error.Aliased;
}

const Geometry = struct { m: u64, n: u64 };

/// How w, scales and biases are stored: one row a column, or tiles of 32 columns with the last tile padded.
const Storage = enum { rows, tiles };

/// The projection's m and n from the views and k, or the named reason it cannot run; x/out bf16 or f32; weights u32.
fn projectGeometry(out: View, x: View, w: View, scales: View, biases: View, k: u64, storage: Storage) Error!Geometry {
    if (out.kind != x.kind or (out.kind != .bf16 and out.kind != .f32)) return error.Invalid;
    if (w.kind != .u32 or scales.kind != .bf16 or biases.kind != .bf16) return error.Invalid;
    if (k < group_size or k % group_size != 0) return error.Invalid;
    if (x.elements == 0 or x.elements % k != 0) return error.Invalid;
    const m = x.elements / k;
    if (out.elements == 0 or out.elements % m != 0) return error.Invalid;
    const n = out.elements / m;
    const stored: u64 = if (storage == .tiles) tile.padded(@intCast(n)) else n;
    const per_row_w = k / 8;
    const per_row_p = k / 64;
    const want_w = std.math.mul(u64, stored, per_row_w) catch return error.Invalid;
    const want_p = std.math.mul(u64, stored, per_row_p) catch return error.Invalid;
    if (w.elements != want_w or scales.elements != want_p or biases.elements != want_p) return error.Invalid;
    // `out` is written under a separate bind than the inputs in the chunked path, so Pipeline.disjoint cannot see this.
    if (out.overlaps(x) or out.overlaps(w) or out.overlaps(scales) or out.overlaps(biases)) return error.Aliased;
    return .{ .m = m, .n = n };
}

fn q4Push(m: u64, n: u64, k: u64) Error!params.Params {
    const count = try ops_mod.cast32(m * n);
    return .{
        .count = count,
        .operation = @intCast(bits),
        .reduce_size = @intCast(group_size),
        .output_size = count,
        .matrix_m = try ops_mod.cast32(m),
        .matrix_n = try ops_mod.cast32(n),
        .matrix_k = try ops_mod.cast32(k),
        .shape = .{ 1, 0, 0, 0 }, // one x batch, shared w and per-row params
    };
}

/// Which qmm image a dispatch runs: `scalar` is qmm.comp, `vec4` is qmm_q4_vec4.comp.
pub const Qmm = enum { scalar, vec4 };

/// The vec4 image maps one 32-lane team to each output; 256 threads hold eight teams.
pub const vec4_team_lanes: u64 = 32;

// vec4 loads uvec4 activations and scalar weight words; both windows must start 16-byte aligned.
pub fn qmmVariant(x: View, w: View) Qmm {
    return if (x.byte_offset % 16 == 0 and w.byte_offset % 16 == 0) .vec4 else .scalar;
}

fn qmmPipeline(o: *Ops, force: ?Qmm, act_f32: bool, x: View, w: View) Error!*dispatch.Pipeline {
    if (act_f32) return &o.qmm_f32; // the wide layers 0-3 read f32 activations
    const fit = qmmVariant(x, w);
    const want = force orelse fit;
    if (want == .vec4 and fit == .scalar) return error.Misaligned;
    return if (want == .vec4) &o.qmm_q4_vec4 else &o.qmm_bf16;
}

// Split on whole input rows so an oversized grid keeps the same reduction for every output.
fn runQmm(o: *Ops, pipe: *dispatch.Pipeline, cmds: *Commands, m: u64, n: u64, k: u64, timeout_ns: u64) Error!void {
    const lanes: u64 = if (pipe == &o.qmm_q4_vec4) vec4_team_lanes else 1;
    const local = pipe.local[0];
    const max_threads = @as(u64, o.dev.properties.limits.maxComputeWorkGroupCount[0]) * local;
    const batch = @min(max_threads, std.math.maxInt(u32)) / lanes / n;
    if (batch == 0) return error.BadGroupCount;
    var first: u64 = 0;
    while (first < m) {
        const rows = @min(batch, m - first);
        var p = try q4Push(rows, n, k);
        p.lhs_offset = try ops_mod.cast32(first * k);
        p.output_offset = try ops_mod.cast32(first * n);
        const threads = try ops_mod.cast32(p.count * lanes);
        try pipe.run(cmds, std.mem.asBytes(&p), ops_mod.dispatchGroups(threads, local), timeout_ns);
        first += rows;
    }
}

// Q4 projection out[m,n] = x[m,k] . dequant(w,scales,biases)[n,k]; scratch + copy_general above maxStorageBufferRange.
pub fn project(o: *Ops, cmds: *Commands, out: View, x: View, w: View, scales: View, biases: View, k: u64, scratch: *Arena, timeout_ns: u64) Error!void {
    return projectAs(o, null, cmds, out, x, w, scales, biases, k, scratch, timeout_ns);
}

/// The tiled images take bf16, or f32 for both x and out; qmm_q4_tile_rows is bf16 only.
pub fn tiledActivation(out: View, x: View) Error!void {
    if (out.kind != x.kind or (x.kind != .bf16 and x.kind != .f32)) return error.Invalid;
}

/// Rows of x one thread of qmm_q4_tile_rows computes (it also takes two columns); a chunk this long takes that image.
pub const tile_rows: u64 = 4;

/// The tiled images: f32 activations take `tile_f32`, bf16 chunks of `tile_rows` or more `tile_rows`, else `tile`.
pub const TileImage = enum { tile_f32, tile_rows, tile };

pub fn tileImage(act_f32: bool, m: u64) TileImage {
    if (act_f32) return .tile_f32;
    return if (m >= tile_rows) .tile_rows else .tile;
}

/// Rows image X groups for an m x n grid; past max_x_groups, the previous tile image must serve.
pub fn rowsGroups(m: u64, n: u64, local: u64) u64 {
    const threads = (m + tile_rows - 1) / tile_rows * ((n + 31) / 32 * 16);
    return (threads + local - 1) / local;
}

/// `tileImage`, but the previous tile image serves any rows grid that would not fit the device's X group limit.
pub fn tileImageFits(act_f32: bool, m: u64, n: u64, local: u64, max_x_groups: u64) TileImage {
    const image = tileImage(act_f32, m);
    if (image == .tile_rows and rowsGroups(m, n, local) > max_x_groups) return .tile;
    return image;
}

/// `project` over weights repacked by `tile`: one dispatch, so w must fit one binding and start 16-byte aligned.
pub fn projectTiled(o: *Ops, cmds: *Commands, out: View, x: View, w: View, scales: View, biases: View, k: u64, timeout_ns: u64) Error!void {
    try tiledActivation(out, x);
    const g = try projectGeometry(out, x, w, scales, biases, k, .tiles);
    try checkProjectAliasing(out, x, w, scales, biases);
    if (!tile.fits(g.n, k)) return error.Invalid;
    const range = o.dev.properties.limits.maxStorageBufferRange;
    if (x.byteLen() > range or out.byteLen() > range or w.byteLen() > range) return error.TooLarge;
    if (qmmVariant(x, w) != .vec4) return error.Misaligned;
    const image = tileImageFits(out.kind == .f32, g.m, g.n, o.qmm_q4_tile_rows.local[0], o.dev.properties.limits.maxComputeWorkGroupCount[0]);
    const pipe = switch (image) {
        .tile_f32 => &o.qmm_q4_tile_f32,
        .tile_rows => &o.qmm_q4_tile_rows,
        .tile => &o.qmm_q4_tile,
    };
    try pipe.bind(&.{ x.bind(), w.bind(), scales.bind(), biases.bind(), out.bind() });
    const p = try q4Push(g.m, g.n, k);
    const threads = if (image == .tile_rows) try ops_mod.cast32((g.m + tile_rows - 1) / tile_rows * ((g.n + 31) / 32 * 16)) else p.count;
    try pipe.run(cmds, std.mem.asBytes(&p), ops_mod.dispatchGroups(threads, pipe.local[0]), timeout_ns);
}

/// `project` with the qmm image forced (null picks by alignment); a forced vec4 over unaligned windows is refused.
pub fn projectAs(o: *Ops, force: ?Qmm, cmds: *Commands, out: View, x: View, w: View, scales: View, biases: View, k: u64, scratch: *Arena, timeout_ns: u64) Error!void {
    const g = try projectGeometry(out, x, w, scales, biases, k, .rows);
    try checkProjectAliasing(out, x, w, scales, biases);
    const limits = o.dev.properties.limits;
    const lim = Limits{ .max_range = limits.maxStorageBufferRange, .alignment = limits.minStorageBufferOffsetAlignment };
    if (x.byteLen() > lim.max_range or out.byteLen() > lim.max_range) return error.TooLarge;
    const rows = try chunkRows(lim, k, g.n);
    const act_f32 = out.kind == .f32;
    if (rows == 0) {
        const pipe = try qmmPipeline(o, force, act_f32, x, w);
        try pipe.bind(&.{ x.bind(), w.bind(), scales.bind(), biases.bind(), out.bind() });
        return runQmm(o, pipe, cmds, g.m, g.n, k, timeout_ns);
    }
    const block = try scratch.alloc(out.kind, g.m * rows);
    try checkProjectAliasing(block, x, w, scales, biases);
    if (block.overlaps(out)) return error.Aliased;
    if (block.byteLen() > lim.max_range) return error.TooLarge;
    // bf16 scatters ride raw u16 columns, f32 scatters raw u32 words; both keep every RNE byte.
    const scatter = if (act_f32) &o.copy_u32 else &o.copy_u16;
    const row_words = k / 8;
    const row_groups = k / 64;
    // Replay the chunk schedule before the first dispatch: a mid-loop slice refusal must not tear output.
    {
        var at: u64 = 0;
        while (at < g.n) {
            const len = @min(rows, g.n - at);
            const wv = try w.slice(at * row_words, len * row_words);
            _ = try scales.slice(at * row_groups, len * row_groups);
            _ = try biases.slice(at * row_groups, len * row_groups);
            _ = try block.slice(0, g.m * len);
            _ = try qmmPipeline(o, force, act_f32, x, wv);
            at += len;
        }
    }
    var first: u64 = 0;
    while (first < g.n) {
        const chunk = @min(rows, g.n - first);
        // chunkRows made every chunk start an aligned byte of the w and scale streams.
        const w_chunk = try w.slice(first * row_words, chunk * row_words);
        const s_chunk = try scales.slice(first * row_groups, chunk * row_groups);
        const b_chunk = try biases.slice(first * row_groups, chunk * row_groups);
        const block_chunk = try block.slice(0, g.m * chunk);
        const pipe = try qmmPipeline(o, force, act_f32, x, w_chunk);
        try pipe.bind(&.{ x.bind(), w_chunk.bind(), s_chunk.bind(), b_chunk.bind(), block_chunk.bind() });
        try runQmm(o, pipe, cmds, g.m, chunk, k, timeout_ns);
        // Scatter the packed block into the full row-major output.
        try scatter.bind(&.{ block_chunk.bind(), o.dummyBinding(), out.bind(), o.dummyBinding() });
        var cp: params.Params = .{
            .count = try ops_mod.cast32(g.m * chunk),
            .dims = 2,
            .shape = .{ try ops_mod.cast32(g.m), try ops_mod.cast32(chunk), 0, 0 },
            .in_strides = .{ try ops_mod.cast32(chunk), 1, 0, 0 },
            .out_strides = .{ try ops_mod.cast32(g.n), 1, 0, 0 },
            .output_offset = try ops_mod.cast32(first),
        };
        try scatter.run(cmds, std.mem.asBytes(&cp), ops_mod.dispatchGroups(cp.count, scatter.local[0]), timeout_ns);
        first += chunk;
    }
}

// Host token validation: every id must index a table row, checked before upload; out-of-range ids gather to zero.
pub fn checkIds(ids: []const u32, rows: u64) Error!void {
    for (ids) |id| if (id >= rows) return error.OutOfRange;
}

// Embedding rows/tokens or why not; scales/biases ride the 32-bit transport, so tokens*(k/64) fills whole words.
fn embeddingGeometry(out: View, ids: View, table_w: View, table_s: View, table_b: View, k: u64) Error!struct { rows: u64, tokens: u64 } {
    if (out.kind != .bf16 or ids.kind != .u32 or table_w.kind != .u32 or table_s.kind != .bf16 or table_b.kind != .bf16) return error.Invalid;
    if (k < group_size or k % group_size != 0 or ids.elements == 0) return error.Invalid;
    const tokens = ids.elements;
    const want_out = std.math.mul(u64, tokens, k) catch return error.Invalid;
    if (out.elements != want_out) return error.Invalid;
    const row_words = k / 8;
    const row_groups = k / 64;
    if ((tokens * row_groups) % 2 != 0) return error.Invalid;
    if (table_w.elements == 0 or table_w.elements % row_words != 0) return error.Invalid;
    const rows = table_w.elements / row_words;
    const want_p = std.math.mul(u64, rows, row_groups) catch return error.Invalid;
    if (table_s.elements != want_p or table_b.elements != want_p) return error.Invalid;
    // `out` is written by dequant under a separate bind than the gathers, so Pipeline.disjoint cannot see this.
    if (out.overlaps(ids) or out.overlaps(table_w) or out.overlaps(table_s) or out.overlaps(table_b)) return error.Aliased;
    return .{ .rows = rows, .tokens = tokens };
}

// Q4 embedding: rows to `scratch`, bf16 out; tables are single bindings — larger refused, never chunked.
pub fn embedding(o: *Ops, cmds: *Commands, out: View, ids: View, table_w: View, table_s: View, table_b: View, k: u64, scratch: *Arena, timeout_ns: u64) Error!void {
    const g = try embeddingGeometry(out, ids, table_w, table_s, table_b, k);
    const range = o.dev.properties.limits.maxStorageBufferRange;
    if (table_w.byteLen() > range or table_s.byteLen() > range or table_b.byteLen() > range) return error.TooLarge;
    const row_words = k / 8;
    const row_groups = k / 64;
    // Allocations happen before any dispatch, so a full scratch is a clean refusal, not a torn result.
    const gathered_w = try scratch.alloc(.u32, g.tokens * row_words);
    const gathered_s = try scratch.alloc(.bf16, g.tokens * row_groups);
    const gathered_b = try scratch.alloc(.bf16, g.tokens * row_groups);
    try o.gather(cmds, gathered_w, table_w, ids, g.rows, timeout_ns);
    try o.gather(cmds, gathered_s, table_s, ids, g.rows, timeout_ns);
    try o.gather(cmds, gathered_b, table_b, ids, g.rows, timeout_ns);
    try o.dequant(cmds, out, gathered_w, gathered_s, gathered_b, k, group_size, timeout_ns);
}

const testing = std.testing;

test "chunkRows returns zero when one binding fits and aligned groups when it does not" {
    const fits: Limits = .{ .max_range = 1 << 30, .alignment = 256 };
    try testing.expectEqual(@as(u64, 0), try chunkRows(fits, 4096, 1000));
    const tight: Limits = .{ .max_range = 1 << 27, .alignment = 256 };
    try testing.expectEqual(@as(u64, 65536), try chunkRows(tight, 4096, 100_000)); // 128 MiB fills
    const small: Limits = .{ .max_range = 1 << 16, .alignment = 256 };
    const rows = try chunkRows(small, 64, 1 << 20); // 16 steps fill 64 KiB
    try testing.expectEqual(@as(u64, 2048), rows);
    try testing.expectEqual(@as(u64, 0), rows % 128);
    try testing.expect(rows * 32 <= small.max_range);
}

test "chunkRows refuses an aligned group larger than the range" {
    const absurd: Limits = .{ .max_range = 1 << 12, .alignment = 1 << 12 };
    try testing.expectError(error.TooLarge, chunkRows(absurd, 64, 1 << 20));
}

test "chunkRows enforces even BF16 chunk parity and checkProjectAliasing catches overlaps" {
    const dev: @import("device.zig").Device = undefined;
    const lim: Limits = .{ .max_range = 2147483647, .alignment = 16 };
    const rows = try chunkRows(lim, 2048, 2097152);
    try testing.expectEqual(@as(u64, 0), rows % 2);
    try testing.expectEqual(@as(u64, 2097150), rows);
    const buf = @import("memory.zig").Buffer{ .dev = &dev, .handle = @ptrFromInt(0x10), .memory = null, .len = 1 << 20, .kind = .device, .mapped = null, .coherent = false };
    const x = try View.init(&buf, .bf16, 0, 128);
    const w = try View.init(&buf, .u32, 1024, 16 * 16);
    const s = try View.init(&buf, .bf16, 4096, 16 * 2);
    const b = try View.init(&buf, .bf16, 8192, 16 * 2);
    const ok_out = try View.init(&buf, .bf16, 16384, 16);
    try checkProjectAliasing(ok_out, x, w, s, b);
    try testing.expectError(error.Aliased, checkProjectAliasing(try View.init(&buf, .bf16, 0, 16), x, w, s, b));
    try testing.expectError(error.Aliased, checkProjectAliasing(try View.init(&buf, .bf16, 1024, 16), x, w, s, b));
}

test "project geometry derives m and n and refuses torn or wrong-kind views" {
    const dev: @import("device.zig").Device = undefined;
    const buf = @import("memory.zig").Buffer{ .dev = &dev, .handle = null, .memory = null, .len = 1 << 20, .kind = .device, .mapped = null, .coherent = false };
    const x = try View.init(&buf, .bf16, 0, 3 * 128);
    const out = try View.init(&buf, .bf16, 1024, 3 * 100);
    const w = try View.init(&buf, .u32, 2048, 100 * 16);
    const scales = try View.init(&buf, .bf16, 4096, 100 * 2);
    const biases = try View.init(&buf, .bf16, 4096, 100 * 2);
    const g = try projectGeometry(out, x, w, scales, biases, 128, .rows);
    try testing.expectEqual(@as(u64, 3), g.m);
    try testing.expectEqual(@as(u64, 100), g.n);
    try testing.expectError(error.Invalid, projectGeometry(out, x, w, scales, biases, 100, .rows));
    try testing.expectError(error.Invalid, projectGeometry(out, x, w, scales, biases, 256, .rows));
    const f32x = try View.init(&buf, .f32, 1024, 3 * 128);
    try testing.expectError(error.Invalid, projectGeometry(out, f32x, w, scales, biases, 128, .rows)); // mixed kinds
    // the wide combination: f32 x and f32 out over the same bf16 scales and biases
    const f32out = try View.init(&buf, .f32, 16384, 3 * 100);
    const g32 = try projectGeometry(f32out, f32x, w, scales, biases, 128, .rows);
    try testing.expectEqual(@as(u64, 3), g32.m);
    try testing.expectEqual(@as(u64, 100), g32.n);
    const torn = try View.init(&buf, .u32, 2048, 100 * 16 + 1);
    try testing.expectError(error.Invalid, projectGeometry(out, x, torn, scales, biases, 128, .rows));
}

test "project geometry refuses an output that aliases any input view" {
    const dev: @import("device.zig").Device = undefined;
    const buf = @import("memory.zig").Buffer{ .dev = &dev, .handle = null, .memory = null, .len = 1 << 20, .kind = .device, .mapped = null, .coherent = false };
    // Chunked scatters write `out` under a separate bind than the qmm reads, so Pipeline.disjoint cannot see the alias.
    const x = try View.init(&buf, .bf16, 1024, 3 * 128);
    const w = try View.init(&buf, .u32, 2048, 100 * 16);
    const scales = try View.init(&buf, .bf16, 8192, 100 * 2);
    const biases = try View.init(&buf, .bf16, 8192, 100 * 2);
    const out_over_x = try View.init(&buf, .bf16, 1024, 3 * 100);
    try testing.expectError(error.Aliased, projectGeometry(out_over_x, x, w, scales, biases, 128, .rows));
    const out_over_w = try View.init(&buf, .bf16, 2052, 3 * 100);
    try testing.expectError(error.Aliased, projectGeometry(out_over_w, x, w, scales, biases, 128, .rows));
    const out_over_s = try View.init(&buf, .bf16, 8192, 3 * 100);
    try testing.expectError(error.Aliased, projectGeometry(out_over_s, x, w, scales, biases, 128, .rows));
    const clean = try View.init(&buf, .bf16, 16384, 3 * 100);
    const g = try projectGeometry(clean, x, w, scales, biases, 128, .rows);
    try testing.expectEqual(@as(u64, 100), g.n);
    // x/w/scales/biases are read-only in every dispatch: overlapping them is legal.
    const x_over_w = try View.init(&buf, .bf16, 2048, 3 * 128);
    _ = try projectGeometry(clean, x_over_w, w, scales, biases, 128, .rows);
}

test "tiled storage holds n rounded up to whole tiles of columns" {
    const dev: @import("device.zig").Device = undefined;
    const buf = @import("memory.zig").Buffer{ .dev = &dev, .handle = null, .memory = null, .len = 1 << 20, .kind = .device, .mapped = null, .coherent = false };
    const out = try View.init(&buf, .bf16, 0, 3 * 100);
    const x = try View.init(&buf, .bf16, 1024, 3 * 128);
    const w = try View.init(&buf, .u32, 2048, 128 * 16);
    const scales = try View.init(&buf, .bf16, 16384, 128 * 2);
    const biases = try View.init(&buf, .bf16, 32768, 128 * 2);
    const g = try projectGeometry(out, x, w, scales, biases, 128, .tiles);
    try testing.expectEqual(@as(u64, 100), g.n);
    try testing.expectError(error.Invalid, projectGeometry(out, x, w, scales, biases, 128, .rows));
}

test "the tiled image takes matching bf16 or f32 activations and refuses a mix" {
    const dev: @import("device.zig").Device = undefined;
    const buf = @import("memory.zig").Buffer{ .dev = &dev, .handle = null, .memory = null, .len = 1 << 20, .kind = .device, .mapped = null, .coherent = false };
    const out = try View.init(&buf, .bf16, 0, 3 * 100);
    const x = try View.init(&buf, .bf16, 1024, 3 * 128);
    try tiledActivation(out, x);
    const f32x = try View.init(&buf, .f32, 8192, 3 * 128);
    const f32out = try View.init(&buf, .f32, 16384, 3 * 100);
    try tiledActivation(f32out, f32x);
    try testing.expectError(error.Invalid, tiledActivation(f32out, x));
    try testing.expectError(error.Invalid, tiledActivation(out, f32x));
}

test "the tile image follows the activation kind and the chunk rows" {
    try testing.expectEqual(TileImage.tile_f32, tileImage(true, 1));
    try testing.expectEqual(TileImage.tile_f32, tileImage(true, 33));
    try testing.expectEqual(TileImage.tile, tileImage(false, 1));
    try testing.expectEqual(TileImage.tile, tileImage(false, 3));
    try testing.expectEqual(TileImage.tile_rows, tileImage(false, 4));
    try testing.expectEqual(TileImage.tile_rows, tileImage(false, 33));
}

test "the rows image yields to the tile when its grid cannot fit the X limit" {
    // BF16 aligned m=4194304, n=1, k=64: rows needs 65,536 groups; tile's 16,384 fit.
    try testing.expectEqual(@as(u64, 65536), rowsGroups(4194304, 1, 256));
    try testing.expectEqual(TileImage.tile, tileImageFits(false, 4194304, 1, 256, 65535));
    try testing.expectEqual(TileImage.tile_rows, tileImageFits(false, 4194304, 1, 256, 65536));
    // Small grids and f32 activations are untouched by the limit.
    try testing.expectEqual(TileImage.tile_rows, tileImageFits(false, 33, 64, 256, 65535));
    try testing.expectEqual(TileImage.tile, tileImageFits(false, 3, 64, 256, 65535));
    try testing.expectEqual(TileImage.tile_f32, tileImageFits(true, 4194304, 1, 256, 65535));
}

test "the vec4 qmm image is chosen only when every vector load is 16-byte aligned" {
    const dev: @import("device.zig").Device = undefined;
    const buf = @import("memory.zig").Buffer{ .dev = &dev, .handle = null, .memory = null, .len = 1 << 20, .kind = .device, .mapped = null, .coherent = false };
    const w = try View.init(&buf, .u32, 2048, 100 * 16);
    const x = try View.init(&buf, .bf16, 64, 3 * 128);
    // The weight stream is scalar words now; the activation stream still needs uvec4 alignment.
    try testing.expectEqual(Qmm.vec4, qmmVariant(x, w));
    // 4-byte windows are legal views, but a uvec4 load through them would be misaligned.
    try testing.expectEqual(Qmm.scalar, qmmVariant(try View.init(&buf, .bf16, 68, 3 * 128), w));
    try testing.expectEqual(Qmm.scalar, qmmVariant(try View.init(&buf, .bf16, 72, 3 * 128), w));
    try testing.expectEqual(Qmm.scalar, qmmVariant(x, try View.init(&buf, .u32, 2052, 100 * 16)));
    try testing.expectEqual(Qmm.scalar, qmmVariant(x, try View.init(&buf, .u32, 2056, 100 * 16)));
    try testing.expectEqual(Qmm.vec4, qmmVariant(try View.init(&buf, .bf16, 16, 3 * 128), try View.init(&buf, .u32, 32, 100 * 16)));
}

test "embedding geometry derives rows and tokens and refuses torn tables" {
    const dev: @import("device.zig").Device = undefined;
    const buf = @import("memory.zig").Buffer{ .dev = &dev, .handle = null, .memory = null, .len = 1 << 20, .kind = .device, .mapped = null, .coherent = false };
    const ids = try View.init(&buf, .u32, 0, 5);
    const out = try View.init(&buf, .bf16, 64, 5 * 128);
    const w = try View.init(&buf, .u32, 2048, 100 * 16);
    const scales = try View.init(&buf, .bf16, 4096, 100 * 2);
    const biases = try View.init(&buf, .bf16, 4096, 100 * 2);
    const g = try embeddingGeometry(out, ids, w, scales, biases, 128);
    try testing.expectEqual(@as(u64, 100), g.rows);
    try testing.expectEqual(@as(u64, 5), g.tokens);
    try testing.expectError(error.Invalid, embeddingGeometry(out, ids, w, scales, biases, 64)); // out rows torn
    const torn_s = try View.init(&buf, .bf16, 4096, 99 * 2);
    try testing.expectError(error.Invalid, embeddingGeometry(out, ids, w, torn_s, biases, 128));
    // k 64 gathers one scale a token: five tokens leave a ragged bf16 pair, six fill whole words.
    const k64_out5 = try View.init(&buf, .bf16, 12288, 5 * 64);
    const ids6 = try View.init(&buf, .u32, 0, 6);
    const k64_out6 = try View.init(&buf, .bf16, 12288, 6 * 64);
    const w64 = try View.init(&buf, .u32, 8704, 100 * 8);
    const s64 = try View.init(&buf, .bf16, 8704, 100);
    try testing.expectError(error.Invalid, embeddingGeometry(k64_out5, ids, w64, s64, s64, 64));
    const g64 = try embeddingGeometry(k64_out6, ids6, w64, s64, s64, 64);
    try testing.expectEqual(@as(u64, 6), g64.tokens);
    try testing.expectEqual(@as(u64, 100), g64.rows);
}

test "embedding geometry refuses an output that aliases the ids or table views" {
    const dev: @import("device.zig").Device = undefined;
    const buf = @import("memory.zig").Buffer{ .dev = &dev, .handle = null, .memory = null, .len = 1 << 20, .kind = .device, .mapped = null, .coherent = false };
    // `out` is written by dequant under a separate bind than the gathers, so Pipeline.disjoint cannot see the alias.
    const ids = try View.init(&buf, .u32, 0, 5);
    const w = try View.init(&buf, .u32, 2048, 100 * 16);
    const scales = try View.init(&buf, .bf16, 8192, 100 * 2);
    const biases = try View.init(&buf, .bf16, 8192, 100 * 2);
    const out_over_ids = try View.init(&buf, .bf16, 0, 5 * 128);
    try testing.expectError(error.Aliased, embeddingGeometry(out_over_ids, ids, w, scales, biases, 128));
    const out_over_w = try View.init(&buf, .bf16, 2052, 5 * 128);
    try testing.expectError(error.Aliased, embeddingGeometry(out_over_w, ids, w, scales, biases, 128));
    const out_over_b = try View.init(&buf, .bf16, 8200, 5 * 128);
    try testing.expectError(error.Aliased, embeddingGeometry(out_over_b, ids, w, scales, biases, 128));
    const clean = try View.init(&buf, .bf16, 16384, 5 * 128);
    const g = try embeddingGeometry(clean, ids, w, scales, biases, 128);
    try testing.expectEqual(@as(u64, 5), g.tokens);
}

test "Q4 projection splits weight bindings and oversized workgroup grids" {
    const c = @import("vk");
    const Calls = struct {
        var dispatches: usize = 0;
        var updates: usize = 0;
        var group_x: [8]u32 = undefined;
        var pushes: [8]params.Params = undefined;
        fn updateSets(_: c.VkDevice, _: c_uint, _: [*c]const c.VkWriteDescriptorSet, _: c_uint, _: [*c]const c.VkCopyDescriptorSet) callconv(.c) void {
            updates += 1;
        }
        fn bindPipe(_: c.VkCommandBuffer, _: c.VkPipelineBindPoint, _: c.VkPipeline) callconv(.c) void {}
        fn bindSets(_: c.VkCommandBuffer, _: c.VkPipelineBindPoint, _: c.VkPipelineLayout, _: c_uint, _: c_uint, _: [*c]const c.VkDescriptorSet, _: c_uint, _: [*c]const c_uint) callconv(.c) void {}
        fn push(_: c.VkCommandBuffer, _: c.VkPipelineLayout, _: c.VkShaderStageFlags, _: c_uint, _: c_uint, data: ?*const anyopaque) callconv(.c) void {
            pushes[dispatches] = @as(*align(1) const params.Params, @ptrCast(data.?)).*;
        }
        fn bar(_: c.VkCommandBuffer, _: c.VkPipelineStageFlags, _: c.VkPipelineStageFlags, _: c.VkDependencyFlags, _: c_uint, _: [*c]const c.VkMemoryBarrier, _: c_uint, _: [*c]const c.VkBufferMemoryBarrier, _: c_uint, _: [*c]const c.VkImageMemoryBarrier) callconv(.c) void {}
        fn disp(_: c.VkCommandBuffer, x: c_uint, _: c_uint, _: c_uint) callconv(.c) void {
            group_x[dispatches] = x;
            dispatches += 1;
        }
        fn reset(_: c.VkCommandBuffer, _: c.VkCommandBufferResetFlags) callconv(.c) c.VkResult {
            return c.VK_SUCCESS;
        }
        fn beg(_: c.VkCommandBuffer, _: [*c]const c.VkCommandBufferBeginInfo) callconv(.c) c.VkResult {
            return c.VK_SUCCESS;
        }
    };
    var api: @import("device.zig").DeviceApi = undefined;
    api.vkUpdateDescriptorSets = Calls.updateSets;
    api.vkCmdBindPipeline = Calls.bindPipe;
    api.vkCmdBindDescriptorSets = Calls.bindSets;
    api.vkCmdPushConstants = Calls.push;
    api.vkCmdPipelineBarrier = Calls.bar;
    api.vkCmdDispatch = Calls.disp;
    api.vkResetCommandBuffer = Calls.reset;
    api.vkBeginCommandBuffer = Calls.beg;
    var dev: @import("device.zig").Device = undefined;
    dev.api = api;
    dev.handle = @ptrFromInt(0x2000);
    dev.properties = std.mem.zeroes(c.VkPhysicalDeviceProperties);
    dev.properties.limits.minStorageBufferOffsetAlignment = 4;
    dev.properties.limits.maxStorageBufferRange = 512;
    dev.properties.limits.maxComputeWorkGroupCount = .{ 65535, 65535, 65535 };
    // The five-binding qmm pipes and the four-binding u16 scatter; nothing else is touched.
    const dcache = @import("dispatch_cache.zig");
    const qmm_tables = try dcache.Tables.alloc();
    defer qmm_tables.free();
    const copy_tables = try dcache.Tables.alloc();
    defer copy_tables.free();
    var o: Ops = undefined;
    o.dev = &dev;
    o.qmm_q4_vec4 = .{ .dev = &dev, .layout = .{ .bindings = 5, .push_bytes = params.push_bytes, .writes = 1 << 4 }, .local = .{ 256, 1, 1 }, .tables = qmm_tables };
    o.copy_u16 = .{ .dev = &dev, .layout = .{ .bindings = 4, .push_bytes = params.push_bytes, .writes = 1 << 2 }, .local = .{ 256, 1, 1 }, .tables = copy_tables };
    o.dummy = .{ .dev = &dev, .handle = @ptrFromInt(0x60), .memory = null, .len = 256, .kind = .device, .mapped = null, .coherent = false };
    const buf: @import("memory.zig").Buffer = .{ .dev = &dev, .handle = @ptrFromInt(0x40), .memory = null, .len = 1 << 20, .kind = .device, .mapped = null, .coherent = false };
    const buf2: @import("memory.zig").Buffer = .{ .dev = &dev, .handle = @ptrFromInt(0x50), .memory = null, .len = 4096, .kind = .device, .mapped = null, .coherent = false };
    var arena: Arena = .{ .buffer = buf2, .next = 0, .alignment = 4 };
    var cmds: Commands = .{ .dev = &dev, .pool = undefined, .cmd = @ptrFromInt(0x1000), .fence = undefined };
    defer cmds.discard();
    // k = 64, m = 2, n = 18: rows = 16 under a 512-byte range, so the schedule is chunks of 16 and 2.
    const x = try View.init(&buf, .bf16, 0, 2 * 64);
    const w = try View.init(&buf, .u32, 256, 18 * 8);
    const scales = try View.init(&buf, .bf16, 1024, 18);
    const biases = try View.init(&buf, .bf16, 2048, 18);
    const out = try View.init(&buf, .bf16, 3072, 2 * 18);
    try projectAs(&o, null, &cmds, out, x, w, scales, biases, 64, &arena, 1 << 30);
    try testing.expectEqual(@as(usize, 4), Calls.dispatches);
    try testing.expectEqualSlices(u32, &.{ 4, 1, 1, 1 }, Calls.group_x[0..Calls.dispatches]);
    try testing.expectEqual(@as(usize, 4), Calls.updates);
    try testing.expectEqual(@as(u32, 4), cmds.pending);

    // The weights fit one binding, but 36 outputs need five vec4 groups and only three fit.
    dev.properties.limits.maxStorageBufferRange = 1024;
    dev.properties.limits.maxComputeWorkGroupCount[0] = 3;
    try projectAs(&o, null, &cmds, out, x, w, scales, biases, 64, &arena, 1 << 30);
    try testing.expectEqualSlices(u32, &.{ 3, 3 }, Calls.group_x[4..Calls.dispatches]);
    for (Calls.pushes[4..6], 0..) |p, row| {
        try testing.expectEqual(18, p.count);
        try testing.expectEqual(row * 64, p.lhs_offset);
        try testing.expectEqual(row * 18, p.output_offset);
    }
    dev.properties.limits.maxComputeWorkGroupCount[0] = 2;
    try testing.expectError(error.BadGroupCount, projectAs(&o, null, &cmds, out, x, w, scales, biases, 64, &arena, 1 << 30));
    try testing.expectEqual(6, Calls.dispatches);
}

test "checkIds refuses any id past the table" {
    try checkIds(&.{ 0, 3, 99 }, 100);
    try checkIds(&.{}, 1);
    try testing.expectError(error.OutOfRange, checkIds(&.{ 0, 100 }, 100));
}
