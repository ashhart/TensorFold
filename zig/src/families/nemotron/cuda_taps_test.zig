//! cuda_taps.zig's launches over a recording Ops: whose ring, which rows, and the block a mixture's tap waits for.
const std = @import("std");
const taps = @import("cuda_taps.zig");
const chunk = @import("cuda_forward_chunk.zig");
const fwd = @import("cuda_forward.zig");
const state = @import("cuda_state.zig");

const D = 64;
const Tap = struct { h: u64, r: u64, ring: u64, meta: u64, ring_rows: usize, slot: usize, row0: usize, rows: usize, keep: usize };
const Recorder = struct {
    var log: [8]Tap = undefined;
    var n: usize = 0;
    var filled: ?u32 = null;

    pub fn draftTap(_: Recorder, h: u64, r: u64, ring: u64, meta: u64, ring_rows: usize, _: usize, slot: usize, row0: usize, rows: usize, keep: usize, d: usize) !void {
        try std.testing.expectEqual(@as(usize, D), d);
        log[n] = .{ .h = h, .r = r, .ring = ring, .meta = meta, .ring_rows = ring_rows, .slot = slot, .row0 = row0, .rows = rows, .keep = keep };
        n += 1;
    }
    pub fn fill32(_: Recorder, _: u64, v: u32, _: usize) !void {
        filled = v;
    }
};
const Buffers = struct { tap_ring: u64 = 0, meta: u64 = 0, p_meta: u64 = 0xF0 };
const Seg = struct { b: *const Buffers, row0: usize, rows: usize };
const Kind = enum { mamba, attention, moe };
const Fake = struct {
    ops: Recorder = .{},
    b: Buffers = .{},
    c: struct { hidden: usize = D } = .{},
    w: struct { blocks: [4]struct { kind: Kind } = .{ .{ .kind = .mamba }, .{ .kind = .moe }, .{ .kind = .mamba }, .{ .kind = .moe } } } = .{},
    draft_taps: [8]u32 = .{ 1, 3, 0, 0, 0, 0, 0, 0 },
    n_draft_taps: usize = 2,
    tap_rows: usize = 6,
    tap_ring: u64 = 0x9000,
    tap_zero: u64 = 0x100,
    unread: bool = true,
    pre: usize = 0,
    post: usize = 0,
    finished: bool = false,

    pub fn chunkBegin(_: *Fake, _: anytype) !void {}
    pub fn chunkPre(f: *Fake, _: anytype, _: usize) !void {
        f.pre += 1;
    }
    pub fn chunkMixer(_: *Fake, _: anytype, _: usize) !void {}
    pub fn chunkPost(f: *Fake, _: anytype, _: usize) !void {
        f.post += 1;
    }
    pub fn chunkFinish(f: *Fake, _: anytype) !void {
        f.finished = true;
    }
};

test "Nemotron DFlash2: a shared window's taps go to each stream's own ring, its rows from its own position" {
    const f: Fake = .{};
    const a: Buffers = .{ .tap_ring = 0xA000, .meta = 1 };
    const b: Buffers = .{ .tap_ring = 0xB000, .meta = 2 };
    Recorder.n = 0;
    try taps.window(&f, 3, 0x10000, 0x20000, &[_]Seg{ .{ .b = &a, .row0 = 0, .rows = 3 }, .{ .b = &b, .row0 = 3, .rows = 8 } });
    try std.testing.expectEqual(@as(usize, 2), Recorder.n);
    try std.testing.expectEqual(Tap{ .h = 0x10000, .r = 0x20000, .ring = 0xA000, .meta = 1, .ring_rows = 6, .slot = 1, .row0 = 0, .rows = 3, .keep = 3 }, Recorder.log[0]);
    const at = 3 * D * 2;
    try std.testing.expectEqual(Tap{ .h = 0x10000 + at, .r = 0x20000 + at, .ring = 0xB000, .meta = 2, .ring_rows = 6, .slot = 1, .row0 = 0, .rows = 8, .keep = 6 }, Recorder.log[1]);
    // a layer nobody taps launches nothing; a buffer without its own ring writes the engine's (LiLiCorr's one stream)
    try taps.window(&f, 2, 0x10000, 0x20000, &[_]Seg{.{ .b = &a, .row0 = 0, .rows = 3 }});
    try std.testing.expectEqual(@as(usize, 2), Recorder.n);
    try taps.window(&f, 1, 0x10000, 0x20000, &[_]Seg{.{ .b = &.{ .meta = 3 }, .row0 = 0, .rows = 1 }});
    try std.testing.expectEqual(@as(u64, 0x9000), Recorder.log[2].ring);
    try std.testing.expectEqual(@as(usize, 0), Recorder.log[2].slot);
}

test "Nemotron DFlash2: a prompt chunk's mixture tap is the normed-in residual beside zero rows, at the chunk's position" {
    const f: Fake = .{};
    Recorder.n = 0;
    Recorder.filled = null;
    try taps.folded(&f, &.{ .rows = 10, .pos = 40, .x = 0x5000 }, 1);
    try std.testing.expectEqual(@as(?u32, 40), Recorder.filled);
    try std.testing.expectEqual(Tap{ .h = 0x5000, .r = 0x100, .ring = 0x9000, .meta = 0xF0, .ring_rows = 6, .slot = 0, .row0 = 0, .rows = 10, .keep = 6 }, Recorder.log[0]);
}

test "Nemotron DFlash2: an unread chunk runs on to the norm that makes its last mixture tap whole, no further" {
    var f: Fake = .{ .n_draft_taps = 1 }; // layer 1's slots join in block 2's norm, the last state block too
    try chunk.chunk(&f, 4, 0);
    try std.testing.expectEqual([2]usize{ 3, 2 }, .{ f.pre, f.post });
    try std.testing.expect(!f.finished);
    f = .{}; // layer 3 is the last block: the final norm reads it
    try chunk.chunk(&f, 4, 0);
    try std.testing.expectEqual([2]usize{ 4, 4 }, .{ f.pre, f.post });
    try std.testing.expect(f.finished);
    f = .{ .tap_zero = 0 }; // dense deltas tap in their own block, as before
    try chunk.chunk(&f, 4, 0);
    try std.testing.expect(!f.finished);
}

test "Nemotron DFlash2: a window of two streams is refused before any launch unless each has a ring" {
    var f: fwd.Forward = undefined;
    f.n_draft_taps = 1;
    var own: state.Buffers = undefined;
    own.tap_ring = 0xA000;
    var none: state.Buffers = undefined;
    none.tap_ring = 0;
    const two = [_]fwd.Seg{ .{ .b = &own, .row0 = 0, .rows = 1, .sampled = false }, .{ .b = &none, .row0 = 1, .rows = 1, .sampled = false } };
    f.w = &(struct {
        var w: @import("cuda_weights.zig").Weights = undefined;
    }).w;
    try std.testing.expectError(error.TapsNeedOneSegment, f.windowSegs(&two));
}

test "Nemotron DFlash2: after the taps arm, the sampled windows have graphs again and the engine draws greedily" {
    const E = struct {
        windows: [2][3]?u8 = .{ .{ null, 1, 1 }, @splat(null) },
        sampling: ?@import("cuda_sampler.zig").Sampling = null,
        pub fn setSampling(e: *@This(), s: ?@import("cuda_sampler.zig").Sampling) !void {
            e.sampling = s;
        }
        pub fn captureWindows(e: *@This()) !void {
            for (e.windows[@intFromBool(e.sampling != null)][1..]) |*g| g.* = 2;
        }
    };
    var e: E = .{};
    try taps.sampledWindows(&e);
    try std.testing.expectEqual([2][3]?u8{ .{ null, 1, 1 }, .{ null, 2, 2 } }, e.windows);
    try std.testing.expectEqual(null, e.sampling);
    e = .{ .windows = @splat(@splat(null)) }; // an engine without graphs keeps none
    try taps.sampledWindows(&e);
    try std.testing.expectEqual([2][3]?u8{ @splat(null), @splat(null) }, e.windows);
}
