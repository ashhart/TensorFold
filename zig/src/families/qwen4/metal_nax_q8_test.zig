//! Host checks for the NAX u8 HC engine: lossless packing, refused shapes, bindings against the MSL and load cleanup.
const std = @import("std");
const t = std.testing;
const nax = @import("metal_nax_q8.zig");

const Fake = struct {
    var tensor_units = true;
    var fail_pipe: ?usize = null;
    var pipes_live: usize = 0;
    var libs_live: usize = 0;

    pub const ResourceOptions = struct {
        pub const shared: usize = 0;
        pub const untracked: usize = 1 << 8;
    };
    pub const Buffer = struct {
        mem: []align(16) u8,
        pub fn deinit(b: Buffer) void {
            t.allocator.free(b.mem);
        }
        pub fn slice(b: Buffer, comptime T: type, len: usize) []T {
            return @as([*]T, @ptrCast(b.mem.ptr))[0..len];
        }
        pub fn length(b: Buffer) usize {
            return b.mem.len;
        }
    };
    pub const Device = struct {
        pub fn buffer(_: Device, n: usize, _: usize) !Buffer {
            return .{ .mem = try t.allocator.alignedAlloc(u8, .@"16", n) };
        }
        pub fn tensorUnits(_: Device) bool {
            return tensor_units;
        }
    };
    pub const types = struct {
        pub fn languageVersion(major: u32, minor: u32) usize {
            return (@as(usize, major) << 16) + minor;
        }
    };
    pub const CompileOptions = struct {
        language: usize = 0,
        math_functions: enum { fast, precise } = .fast,
    };
    pub const Library = struct {
        pub fn fromSource(_: Device, src: []const u8, o: CompileOptions) !Library {
            if (src.len == 0 or o.math_functions != .precise or o.language != 4 << 16) return error.WrongLibraryOptions;
            libs_live += 1;
            return .{};
        }
        pub fn deinit(_: Library) void {
            libs_live -= 1;
        }
    };
    pub const Pipeline = struct {
        index: usize,
        pub fn init(_: Device, _: Library, name: [:0]const u8, _: bool) !Pipeline {
            for (nax.pipe_names, 0..) |n, i| if (std.mem.eql(u8, n, name)) {
                if (fail_pipe == i) return error.PipelineFailed;
                pipes_live += 1;
                return .{ .index = i };
            };
            return error.UnknownKernel;
        }
        pub fn deinit(_: Pipeline) void {
            pipes_live -= 1;
        }
    };
    pub const Size = struct {
        x: usize,
        y: usize,
        z: usize,
        pub fn of(x: usize, y: usize, z: usize) Size {
            return .{ .x = x, .y = y, .z = z };
        }
    };
    /// One dispatch: its pipeline, the slots bound before it and its grid.
    pub const Dispatch = struct { pipe: usize, slots: u32, groups: Size, threads: Size };
    pub const ComputeEncoder = struct {
        log: *std.ArrayList(Dispatch),
        pipe: *usize,
        slots: *u32,
        barriers: *usize,
        pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
            e.pipe.* = p.index;
            e.slots.* = 0;
        }
        pub fn setBuffer(e: ComputeEncoder, _: Buffer, _: usize, i: usize) void {
            e.slots.* |= @as(u32, 1) << @intCast(i);
        }
        pub fn setValue(e: ComputeEncoder, _: anytype, i: usize) void {
            e.slots.* |= @as(u32, 1) << @intCast(i);
        }
        pub fn dispatchGroups(e: ComputeEncoder, g: Size, th: Size) void {
            e.log.append(t.allocator, .{ .pipe = e.pipe.*, .slots = e.slots.*, .groups = g, .threads = th }) catch @panic("oom");
        }
        pub fn barrier(e: ComputeEncoder) void {
            e.barriers.* += 1;
        }
    };
};
const E = nax.Engine(Fake);

/// Slots a kernel declares in metal_nax_q8.metal, as a bit set.
fn declaredSlots(name: []const u8) !u32 {
    const at = std.mem.indexOf(u8, nax.source, name) orelse return error.KernelMissing;
    const end = std.mem.indexOfPos(u8, nax.source, at, ") {") orelse return error.KernelMissing;
    var set: u32 = 0;
    var cursor = at;
    while (std.mem.indexOfPos(u8, nax.source[0..end], cursor, "[[buffer(")) |i| {
        const close = std.mem.indexOfScalarPos(u8, nax.source, i, ')').?;
        set |= @as(u32, 1) << @intCast(try std.fmt.parseInt(u5, nax.source[i + 9 .. close], 10));
        cursor = close;
    }
    return set;
}

fn fill(words: []u32, scales: []u16, biases: []u16, seed: u32) void {
    for (words, 0..) |*w, i| w.* = @as(u32, @truncate(i *% 2654435761)) ^ seed;
    for (scales, 0..) |*s, i| s.* = @truncate(i *% 40503 +% seed);
    for (biases, 0..) |*b, i| b.* = @truncate(i *% 9973 +% seed *% 3);
}

/// Every packed word, scale and bias of output row `row` equals its source row.
fn expectRow(w: E.Weight, k: usize, row: usize, src: E.Mlx8Src, src_row: usize) !void {
    const ng = k / 64;
    const nt: usize = w.n_tile;
    const words = w.words.slice(u32, w.n * k / 4);
    const sb = w.sb.slice(u16, ng * w.n * 2);
    for (0..ng) |g| {
        const dst = (((row / nt) * ng + g) * nt + row % nt) * 16;
        try t.expectEqualSlices(u32, src.w[src_row * (k / 4) + g * 16 ..][0..16], words[dst..][0..16]);
        try t.expectEqual(src.s[src_row * ng + g], sb[(g * w.n + row) * 2]);
        try t.expectEqual(src.b[src_row * ng + g], sb[(g * w.n + row) * 2 + 1]);
    }
}

test "Qwen4 NAX q8: mlx8 concat repack is lossless across sources and tiles" {
    const k = 128;
    var w0: [16 * k / 4]u32 = undefined;
    var s0: [16 * 2]u16 = undefined;
    var b0: [16 * 2]u16 = undefined;
    var w1: [32 * k / 4]u32 = undefined;
    var s1: [32 * 2]u16 = undefined;
    var b1: [32 * 2]u16 = undefined;
    fill(&w0, &s0, &b0, 7);
    fill(&w1, &s1, &b1, 0x9E3779B9);
    const a: E.Mlx8Src = .{ .w = &w0, .s = &s0, .b = &b0, .n = 16 };
    const c: E.Mlx8Src = .{ .w = &w1, .s = &s1, .b = &b1, .n = 32 };
    const w16 = try E.packMlx8Concat(.{}, &.{ a, c }, k, 16);
    defer w16.deinit();
    try t.expectEqual(@as(u32, 48), w16.n);
    try t.expectEqual(@as(usize, 48 * k), w16.words.length());
    try t.expectEqual(@as(usize, 2 * 48 * 4), w16.sb.length());
    for (0..16) |r| try expectRow(w16, k, r, a, r);
    for (0..32) |r| try expectRow(w16, k, 16 + r, c, r);
    // N32 tiles: 16 rows are not a whole tile, so only the 32-row source packs.
    const w32 = try E.packMlx8Concat(.{}, &.{c}, k, 32);
    defer w32.deinit();
    for (0..32) |r| try expectRow(w32, k, r, c, r);
}

test "Qwen4 NAX q8: packing refuses shapes the kernels cannot read" {
    var words: [32 * 32]u32 = @splat(0);
    var sb: [64]u16 = @splat(0);
    const src: E.Mlx8Src = .{ .w = &words, .s = &sb, .b = &sb, .n = 32 };
    const odd: E.Mlx8Src = .{ .w = &words, .s = &sb, .b = &sb, .n = 24 };
    try t.expectError(error.InvalidNaxPack, E.packMlx8Concat(.{}, &.{}, 128, 16));
    try t.expectError(error.InvalidNaxPack, E.packMlx8Concat(.{}, &.{ src, src, src, src, src }, 128, 16));
    try t.expectError(error.InvalidNaxPack, E.packMlx8Concat(.{}, &.{src}, 96, 16));
    try t.expectError(error.InvalidNaxPack, E.packMlx8Concat(.{}, &.{src}, 128, 8));
    try t.expectError(error.InvalidNaxPack, E.packMlx8Concat(.{}, &.{odd}, 128, 16));
    try t.expectError(error.InvalidNaxPack, E.packHcDownInjectN32(.{}, src, null, nax.hc_down_k));
}

test "Qwen4 NAX q8: HC down and inject pack as 288 N32 columns with a zero tail" {
    const k = nax.hc_down_k;
    const a = t.allocator;
    const dw = try a.alloc(u32, nax.hc_down_cols * k / 4);
    defer a.free(dw);
    const ds = try a.alloc(u16, nax.hc_down_cols * k / 64);
    defer a.free(ds);
    const db = try a.alloc(u16, nax.hc_down_cols * k / 64);
    defer a.free(db);
    var iw: [nax.hc_inject_cols * k / 4]u32 = undefined;
    var is: [nax.hc_inject_cols * k / 64]u16 = undefined;
    var ib: [nax.hc_inject_cols * k / 64]u16 = undefined;
    fill(dw, ds, db, 3);
    fill(&iw, &is, &ib, 11);
    const down: E.Mlx8Src = .{ .w = dw.ptr, .s = ds.ptr, .b = db.ptr, .n = nax.hc_down_cols };
    const inj: E.Mlx8Src = .{ .w = &iw, .s = &is, .b = &ib, .n = nax.hc_inject_cols };
    for ([_]bool{ true, false }) |with_inj| {
        const w = try E.packHcDownInjectN32(.{}, down, if (with_inj) inj else null, k);
        defer w.deinit();
        try t.expectEqual(@as(u32, nax.hc_down_padded), w.n);
        for (0..nax.hc_down_cols) |r| try expectRow(w, k, r, down, r);
        const first_zero = nax.hc_down_cols + if (with_inj) nax.hc_inject_cols else 0;
        if (with_inj) for (0..nax.hc_inject_cols) |r| try expectRow(w, k, nax.hc_down_cols + r, inj, r);
        const zero_w: [16]u32 = @splat(0);
        const ng = k / 64;
        const words = w.words.slice(u32, w.n * k / 4);
        const sb = w.sb.slice(u16, ng * w.n * 2);
        for (first_zero..nax.hc_down_padded) |r| {
            for (0..ng) |g| {
                try t.expectEqualSlices(u32, &zero_w, words[(((r / 32) * ng + g) * 32 + r % 32) * 16 ..][0..16]);
                try t.expectEqual(@as(u32, 0), @as(u32, sb[(g * w.n + r) * 2]) | sb[(g * w.n + r) * 2 + 1]);
            }
        }
    }
}

test "Qwen4 NAX q8: encoders bind every slot each kernel declares and dispatch its grid" {
    var log: std.ArrayList(Fake.Dispatch) = .empty;
    defer log.deinit(t.allocator);
    var pipe: usize = 0;
    var slots: u32 = 0;
    var barriers: usize = 0;
    const enc: Fake.ComputeEncoder = .{ .log = &log, .pipe = &pipe, .slots = &slots, .barriers = &barriers };
    const eng: E = .{ .pipes = .{ .{ .index = 0 }, .{ .index = 1 }, .{ .index = 2 } } };
    const x = try Fake.Device.buffer(.{}, 16 * nax.hc_down_k * 2, 0);
    defer x.deinit();
    const small = try Fake.Device.buffer(.{}, 64, 0);
    defer small.deinit();
    const w_down: E.Weight = .{ .words = small, .sb = small, .n = nax.hc_down_padded, .k = nax.hc_down_k, .n_tile = 32 };
    const w_up: E.Weight = .{ .words = small, .sb = small, .n = 4 * nax.hc_hidden, .k = 256, .n_tile = 16 };
    const w_o: E.Weight = .{ .words = small, .sb = small, .n = nax.hc_hidden, .k = 4096, .n_tile = 32 };
    try eng.encodeHcDownUpMixN32M8(enc, w_down, w_up, x, 0, small, small, small, 0, small, 0, true, null, 1e-6, 3, nax.hc_hidden, nax.hc_streams);
    try eng.encodeOProjHcWbM8(enc, w_o, x, 0, small, 0, small, 0, small, small, 0, small, small, 5, true);
    // Weights packed in another tile layout are refused before anything is encoded.
    try t.expectError(error.InvalidNaxPack, eng.encodeHcDownUpMixN32M8(enc, w_up, w_up, x, 0, small, small, small, 0, small, 0, true, null, 1e-6, 3, nax.hc_hidden, nax.hc_streams));
    try t.expectError(error.InvalidNaxPack, eng.encodeHcDownUpMixN32M8(enc, w_down, w_down, x, 0, small, small, small, 0, small, 0, true, null, 1e-6, 3, nax.hc_hidden, nax.hc_streams));
    try t.expectEqual(@as(usize, 3), log.items.len);
    try t.expectEqual(@as(usize, 3), barriers);
    for (log.items) |d| try t.expectEqual(try declaredSlots(nax.pipe_names[d.pipe]), d.slots);
    try t.expectEqual(@as(usize, 0), log.items[0].pipe);
    try t.expectEqual(Fake.Size.of(9, 16, 1), log.items[0].groups);
    try t.expectEqual(Fake.Size.of(256, 1, 1), log.items[0].threads);
    try t.expectEqual(@as(usize, 1), log.items[1].pipe);
    try t.expectEqual(Fake.Size.of(nax.hc_hidden / 16, 1, 1), log.items[1].groups);
    try t.expectEqual(Fake.Size.of(512, 1, 1), log.items[1].threads);
    try t.expectEqual(@as(usize, 2), log.items[2].pipe);
    try t.expectEqual(Fake.Size.of(nax.hc_hidden / 16, 1, 1), log.items[2].groups);
    try t.expectEqual(@as(u32, 16), nax.safeMExt(x.length(), 0, 3, nax.hc_down_k));
    try t.expectEqual(@as(u32, 3), nax.safeMExt(x.length(), 2, 3, nax.hc_down_k));
    try t.expect(nax.hcRowsFit(2, nax.hc_hidden, nax.hc_streams) and nax.hcRowsFit(8, nax.hc_hidden, nax.hc_streams));
    try t.expect(!nax.hcRowsFit(1, nax.hc_hidden, nax.hc_streams) and !nax.hcRowsFit(9, nax.hc_hidden, nax.hc_streams));
}

/// Byte offset of 16-column compute tile `tile` at K group `kt`, as tf_nax_u8_n16_m8_s16_hcwb addresses `W`.
fn oprojTileOffset(tile: usize, k_tiles: usize, kt: usize) usize {
    return (tile >> 1) * k_tiles * 2048 + (tile & 1) * 1024 + kt * 2048;
}

test "Qwen4 NAX q8: o_proj reads N32-packed rows where the packer wrote them and refuses N16 packing" {
    try t.expect(std.mem.indexOf(u8, nax.source, "W + (size_t)(n_tile >> 1) * (size_t)k_tiles * 2048u + (size_t)(n_tile & 1u) * 1024u") != null);
    try t.expect(std.mem.indexOf(u8, nax.source, "wt(w_n + (size_t)kt * 2048u, dextents<int32_t, 2>(64, 16))") != null);
    const n = 64;
    const k = 128;
    var words: [n * k / 4]u32 = undefined;
    var scales: [n * k / 64]u16 = undefined;
    var biases: [n * k / 64]u16 = undefined;
    fill(&words, &scales, &biases, 0x51);
    const src: E.Mlx8Src = .{ .w = &words, .s = &scales, .b = &biases, .n = n };
    const src_bytes = std.mem.sliceAsBytes(words[0..]);
    const w32 = try E.packMlx8Concat(.{}, &.{src}, k, 32);
    defer w32.deinit();
    const packed32 = w32.words.slice(u8, n * k);
    const sb = w32.sb.slice(u16, (k / 64) * n * 2);
    for (0..n / 16) |tile| for (0..k / 64) |kt| for (0..16) |c| {
        const row = tile * 16 + c;
        const at = oprojTileOffset(tile, k / 64, kt) + c * 64;
        try t.expectEqualSlices(u8, src_bytes[row * k + kt * 64 ..][0..64], packed32[at..][0..64]);
        try t.expectEqual(scales[row * (k / 64) + kt], sb[(kt * n + row) * 2]);
    };
    // The same address in N16 storage holds row 0's second K group, not row 16's first: the swap R920-1 described.
    const w16 = try E.packMlx8Concat(.{}, &.{src}, k, 16);
    defer w16.deinit();
    try t.expectEqualSlices(u8, src_bytes[64..][0..64], w16.words.slice(u8, n * k)[oprojTileOffset(1, k / 64, 0)..][0..64]);
    try t.expectEqual(@as(usize, 1024), oprojTileOffset(1, 4096 / 64, 0)); // K = 4096: N16 storage puts it at 65536
    var log: std.ArrayList(Fake.Dispatch) = .empty;
    defer log.deinit(t.allocator);
    var pipe: usize = 0;
    var slots: u32 = 0;
    var barriers: usize = 0;
    const enc: Fake.ComputeEncoder = .{ .log = &log, .pipe = &pipe, .slots = &slots, .barriers = &barriers };
    const eng: E = .{ .pipes = .{ .{ .index = 0 }, .{ .index = 1 }, .{ .index = 2 } } };
    try t.expectError(error.InvalidNaxPack, eng.encodeOProjHcWbM8(enc, w16, w16.words, 0, w16.sb, 0, w16.sb, 0, w16.sb, w16.sb, 0, w16.sb, w16.sb, 5, true));
    try t.expectEqual(@as(usize, 0), log.items.len + barriers + slots);
    try eng.encodeOProjHcWbM8(enc, w32, w32.words, 0, w32.sb, 0, w32.sb, 0, w32.sb, w32.sb, 0, w32.sb, w32.sb, 5, true);
    try t.expectEqual(Fake.Size.of(n / 16, 1, 1), log.items[0].groups);
}

test "Qwen4 NAX q8: load refuses devices without tensor units and releases made pipelines on a failure" {
    Fake.tensor_units = false;
    try t.expectError(error.Unsupported, E.load(.{}));
    Fake.tensor_units = true;
    defer Fake.fail_pipe = null;
    for (0..nax.pipe_names.len) |k| {
        Fake.fail_pipe = k;
        try t.expectError(error.PipelineFailed, E.load(.{}));
        try t.expectEqual(@as(usize, 0), Fake.pipes_live);
        try t.expectEqual(@as(usize, 0), Fake.libs_live);
    }
    Fake.fail_pipe = null;
    var eng = try E.load(.{});
    try t.expectEqual(nax.pipe_names.len, Fake.pipes_live);
    eng.deinit();
    try t.expectEqual(@as(usize, 0), Fake.pipes_live);
}

test "Qwen4 NAX q8: both switches are off unless set, and the fused o_proj needs the pair" {
    try t.expect(!try nax.hcPairChosen());
    try t.expect(!try nax.oprojHcChosen());
    for (nax.pipe_names) |name| _ = try declaredSlots(name);
}
