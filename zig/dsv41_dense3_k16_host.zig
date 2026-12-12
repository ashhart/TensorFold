//! dense3 K2=16 streaming order (a pinned model of the branch) against exl3_format's decoder on the stored trellis.
const std = @import("std");
const format = @import("exl3_format");
const prepare = @import("exl3_prepare");
const t = std.testing;

const K2 = 16;
const tile_i16 = K2 * 8; // int16 words a tile (exl3_format.Width.tileWords)
const stride_k = 8 * 4 * K2; // u32 words of one k step across a 128-column block (exl3_block_dense.strides)

/// Faults planted in the model; each must be caught by the oracle.
const Fault = enum { none, prefix_next_lane, prefix_no_wrap, chunk_stride, stale_last_chunk, half_swap };

const Shape = struct { k: usize, n: usize, sk: usize, wk: usize };

/// dense3.cu's K2 == 16 statements, verbatim: a change to any of them must revisit the model below.
const pinned = [_][]const u8{
    "if constexpr (K2 != 16) {",
    "const int kt0 = split * (per_warp * wk) + warp * per_warp;",
    "const uint32_t* base = s.T + nb * s.stride_nb + (size_t)kt0 * s.stride_k + 4 * lane;",
    "if (groups > 0) cur_u = __ldg(reinterpret_cast<const uint4*>(base));",
    "const uint32_t* gbase = base + (size_t)gi * gstride;",
    "nxt_u = __ldg(reinterpret_cast<const uint4*>(gbase + ((j >> 1) + 1) * 128));",
    "if (gi + 1 < groups) nxt_u = __ldg(reinterpret_cast<const uint4*>(gbase + gstride));",
    "if (gi + 1 < steps) load_a(x0, x1, kt0 + gi + 1, t, an);",
    "const uint32_t tails = (cur_u.y & 0xffffu) | (cur_u.w << 16);",
    "const uint32_t pre = __shfl_sync(0xffffffffu, tails, (lane + 31) & 31);",
    "const uint32_t hi = h ? cur_u.z : cur_u.x;",
    "const uint32_t lo = h ? cur_u.w : cur_u.y;",
    "const uint32_t p = h ? (pre >> 16) : pre;",
    "decode2<CB>(((p << 8) | (hi >> 24)) & 0xffffu, hi >> 16),",
    "decode2<CB>((hi >> 8) & 0xffffu, hi & 0xffffu)",
    "mma16816(acc[j + h][0], a, b0);",
    "decode2<CB>(((hi << 8) | (lo >> 24)) & 0xffffu, lo >> 16),",
    "decode2<CB>((lo >> 8) & 0xffffu, lo & 0xffffu)",
    "mma16816(acc[j + h][1], a, b1);",
    "cur_u = nxt_u;",
    "for (int c = 0; c < 4; ++c) a[c] = an[c];",
};

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s ^= r.s << 13;
        r.s ^= r.s >> 7;
        r.s ^= r.s << 17;
        return r.s;
    }
};

const U4 = [4]u32;

fn ld4(w: []const u32, at: usize) U4 {
    return w[at..][0..4].*;
}

/// One shape's stored trellis, its lanes layout, and per (kt, tile, value) states the model reads and a use count.
const Case = struct {
    shape: Shape,
    trellis: []i16,
    lanes: []u32,
    got: []u32,
    uses: []u8,

    fn init(a: std.mem.Allocator, s: Shape, rng: *Rng) !Case {
        const kt = s.k / 16;
        const nt = s.n / 16;
        const trellis = try a.alloc(i16, kt * nt * tile_i16);
        errdefer a.free(trellis);
        for (trellis) |*v| v.* = @bitCast(@as(u16, @truncate(rng.next())));
        const strips = try prepare.strips(a, std.mem.sliceAsBytes(trellis), kt, nt, tile_i16);
        defer a.free(strips);
        const lanes_bytes = try prepare.lanes(a, strips, kt, K2);
        defer a.free(lanes_bytes);
        const lanes = try a.alloc(u32, lanes_bytes.len / 4);
        errdefer a.free(lanes);
        for (lanes, 0..) |*w, i| w.* = std.mem.readInt(u32, lanes_bytes[4 * i ..][0..4], .little);
        const got = try a.alloc(u32, kt * nt * 256);
        errdefer a.free(got);
        const uses = try a.alloc(u8, kt * nt);
        return .{ .shape = s, .trellis = trellis, .lanes = lanes, .got = got, .uses = uses };
    }

    fn deinit(c: *Case, a: std.mem.Allocator) void {
        a.free(c.trellis);
        a.free(c.lanes);
        a.free(c.got);
        a.free(c.uses);
    }

    /// Every program of the launch: (nb, split) blocks, their warps, the K2 == 16 group loop.
    fn run(c: *Case, fault: Fault) !void {
        const s = c.shape;
        const kt_all = s.k / 16;
        const nb_all = s.n / 128;
        const nt = s.n / 16;
        const per_warp = kt_all / s.sk / s.wk;
        const groups = per_warp; // group_steps(16) == 1
        @memset(c.got, 0);
        @memset(c.uses, 0);
        for (0..nb_all) |nb| for (0..s.sk) |split| for (0..s.wk) |warp| {
            const kt0 = split * (per_warp * s.wk) + warp * per_warp;
            const base0 = nb * (kt_all * stride_k) + kt0 * stride_k;
            var cur: [32]U4 = undefined;
            for (0..32) |l| cur[l] = if (groups > 0) ld4(c.lanes, base0 + 4 * l) else .{ 0, 0, 0, 0 };
            var a_step: usize = kt0; // load_a before the loop, then one step ahead at the last chunk
            for (0..groups) |gi| {
                const gbase = base0 + gi * stride_k;
                var an: usize = std.math.maxInt(usize);
                var j: usize = 0;
                while (j < 8) : (j += 2) {
                    var nxt: [32]U4 = undefined;
                    const chunk: usize = if (fault == .chunk_stride) 4 else 128;
                    for (0..32) |l| {
                        nxt[l] = .{ 0, 0, 0, 0 };
                        if (j < 6) {
                            nxt[l] = ld4(c.lanes, gbase + ((j >> 1) + 1) * chunk + 4 * l);
                        } else if (gi + 1 < groups and fault != .stale_last_chunk) nxt[l] = ld4(c.lanes, gbase + stride_k + 4 * l);
                    }
                    if (j == 6 and gi + 1 < groups) an = kt0 + gi + 1;
                    var tails: [32]u32 = undefined;
                    for (0..32) |l| tails[l] = (cur[l][1] & 0xffff) | (cur[l][3] << 16);
                    for (0..32) |l| {
                        const src: usize = switch (fault) {
                            .prefix_next_lane => (l + 1) & 31,
                            else => (l + 31) & 31,
                        };
                        const pre: u32 = if (fault == .prefix_no_wrap and l == 0) 0 else tails[src];
                        for (0..2) |h| {
                            const sw = fault == .half_swap;
                            const hi = if ((h == 1) != sw) cur[l][2] else cur[l][0];
                            const lo = if ((h == 1) != sw) cur[l][3] else cur[l][1];
                            const p = if (h == 1) pre >> 16 else pre;
                            const st = [8]u32{
                                ((p << 8) | (hi >> 24)) & 0xffff,  hi >> 16, (hi >> 8) & 0xffff, hi & 0xffff,
                                ((hi << 8) | (lo >> 24)) & 0xffff, lo >> 16, (lo >> 8) & 0xffff, lo & 0xffff,
                            };
                            const kt = kt0 + gi;
                            if (a_step != kt) return error.InputStepMismatch;
                            const tile = kt * nt + nb * 8 + j + h;
                            if (l == 0) c.uses[tile] += 1;
                            for (0..8) |v| c.got[tile * 256 + 8 * l + v] = st[v];
                        }
                    }
                    cur = nxt;
                }
                a_step = an;
            }
        };
    }

    /// Mismatched states against exl3_format.tileStates, and a hard error if any tile is read other than once.
    fn mismatches(c: *const Case) !usize {
        var bad: usize = 0;
        for (c.uses) |u| if (u != 1) return error.TileCoverage;
        const w: format.Width = .{ .halves = K2 };
        for (0..c.uses.len) |tile| {
            var want: [256]u32 = undefined;
            format.tileStates(w, c.trellis[tile * tile_i16 ..][0..tile_i16], &want);
            for (0..256) |p| bad += @intFromBool(c.got[tile * 256 + p] != want[p]);
        }
        return bad;
    }

    /// W [K, N] fp16 bits from the model's states, placed as the mma fragments place them, against exl3_format.unpack.
    fn weightsMatch(c: *const Case, a: std.mem.Allocator) !bool {
        const s = c.shape;
        const want = try a.alloc(f16, s.k * s.n);
        defer a.free(want);
        format.unpack(.{ .halves = K2 }, .mul1, c.trellis, s.k / 16, s.n / 16, want);
        var place: [256]format.Placement = undefined;
        format.tilePlacement(&place);
        const nt = s.n / 16;
        for (0..c.uses.len) |tile| for (0..256) |p| {
            const v = format.codebookValue(.mul1, @intCast(c.got[tile * 256 + p]));
            const row = (tile / nt) * 16 + place[p].row;
            const col = (tile % nt) * 16 + place[p].col;
            const ref: u16 = @bitCast(want[row * s.n + col]);
            if (@as(u16, @bitCast(v)) != ref) return false;
        };
        return true;
    }
};

// One group a warp (final group, no next group), several groups, both warp widths, one to four k splits.
const shapes = [_]Shape{
    .{ .k = 256, .n = 128, .sk = 4, .wk = 4 },
    .{ .k = 128, .n = 256, .sk = 1, .wk = 8 },
    .{ .k = 512, .n = 256, .sk = 1, .wk = 4 },
    .{ .k = 1024, .n = 128, .sk = 2, .wk = 8 },
    .{ .k = 2048, .n = 384, .sk = 4, .wk = 4 },
};

test "dense3 K2=16: the model is pinned to the kernel's streaming statements" {
    const src = @embedFile("kernels/cuda/exl3_block/dense3.cu");
    for (pinned) |line| std.testing.expect(std.mem.indexOf(u8, src, line) != null) catch |e| {
        std.debug.print("dense3.cu no longer contains: {s}\n", .{line});
        return e;
    };
    for ([_][]const u8{ "<16, 2, 4, 3>", "<16, 2, 4, 4>", "<16, 2, 8, 1>", "<16, 2, 8, 2>" }) |cfg| {
        var buf: [96]u8 = undefined;
        const inst = try std.fmt.bufPrint(&buf, "template __global__ void dsv41_dense3::lanes_linear_kernel{s}", .{cfg});
        try t.expect(std.mem.indexOf(u8, src, inst) != null);
    }
    try t.expect(std.mem.indexOf(u8, src, "template __global__ void dsv41_dense3::lanes_unpack_kernel<16, 2>") != null);
}

test "dense3 K2=16: every state, tile and input step equals the stored-byte oracle" {
    const a = t.allocator;
    var rng: Rng = .{ .s = 0x9e3779b97f4a7c15 };
    for (shapes) |s| {
        var c = try Case.init(a, s, &rng);
        defer c.deinit(a);
        try c.run(.none);
        try t.expectEqual(@as(usize, 0), try c.mismatches());
        try t.expect(try c.weightsMatch(a));
    }
}

test "dense3 K2=16: lane 0 takes its prefix from lane 31 (all-ones tails make the wrap visible)" {
    const a = t.allocator;
    var rng: Rng = .{ .s = 3 };
    var c = try Case.init(a, shapes[0], &rng);
    defer c.deinit(a);
    @memset(c.trellis, 0);
    // lane 31's last tile bytes of tile 0: stream bits 1984..2047; lane 0's first window reaches back into them
    for (c.trellis[0..tile_i16][124..128]) |*v| v.* = -1;
    const strips = try prepare.strips(a, std.mem.sliceAsBytes(c.trellis), 256 / 16, 128 / 16, tile_i16);
    defer a.free(strips);
    const lanes_bytes = try prepare.lanes(a, strips, 256 / 16, K2);
    defer a.free(lanes_bytes);
    for (c.lanes, 0..) |*w, i| w.* = std.mem.readInt(u32, lanes_bytes[4 * i ..][0..4], .little);
    try c.run(.none);
    try t.expectEqual(@as(usize, 0), try c.mismatches());
    try t.expectEqual(@as(u32, 0xff00), c.got[0]); // value 0's window: lane 31's last byte, then lane 0's first
    try c.run(.prefix_no_wrap);
    try t.expect(try c.mismatches() > 0);
}

test "dense3 K2=16: planted wrong prefix, chunk and half selections are caught" {
    const a = t.allocator;
    var rng: Rng = .{ .s = 0x51ed2701 };
    for ([_]Fault{ .prefix_next_lane, .prefix_no_wrap, .chunk_stride, .stale_last_chunk, .half_swap }) |f| {
        var caught = false;
        for (shapes) |s| {
            var c = try Case.init(a, s, &rng);
            defer c.deinit(a);
            try c.run(f);
            if (try c.mismatches() > 0) caught = true;
        }
        std.testing.expect(caught) catch |e| {
            std.debug.print("planted fault {s} was not caught\n", .{@tagName(f)});
            return e;
        };
    }
}
