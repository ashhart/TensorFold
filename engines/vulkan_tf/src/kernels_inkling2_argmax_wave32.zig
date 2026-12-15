//! The argmax stages' 32-lane butterfly: the shared-memory tree's winner with one workgroup barrier.
const std = @import("std");
const module_owner = @import("kernels_inkling2.zig");
const Builder = module_owner.Builder;

pub const Best = struct { v: u32, i: u32 };

/// Folds every lane's (v, i) to the workgroup winner on full 32-lane subgroups; `waves` lanes of shared memory.
pub fn argmaxWave32(b: *Builder, v: u32, i: u32, comptime waves: u32, shared_v: u32, shared_i: u32) Best {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const own = butterfly(b, .{ .v = v, .i = i });
    const lane = b.subgroupLocalId();
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const sg = b.subgroupId();
    b.storeWorkgroup(shared_v, sg, own.v);
    b.storeWorkgroup(shared_i, sg, own.i);
    b.ifEnd(if_l0);
    b.workgroupBarrier();
    const in = b.uLt(lane, b.constU32(waves));
    const at = b.uMin(tu32, lane, b.constU32(waves - 1));
    return butterfly(b, .{
        .v = b.select(tf32, in, b.loadWorkgroup(shared_v, at), b.constF32(-3.4028234e38)),
        .i = b.select(tu32, in, b.loadWorkgroup(shared_i, at), b.constU32(0xFFFFFFFF)),
    });
}

/// The tree's pick (largest value, lower index on ties, a sentinel index loses) is a strict order, so xor pairs agree.
fn butterfly(b: *Builder, start: Best) Best {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sentinel = b.constU32(0xFFFFFFFF);
    var cur = start;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        const bv = b.subgroupShuffleXor(tf32, cur.v, b.constU32(mask));
        const bi = b.subgroupShuffleXor(tu32, cur.i, b.constU32(mask));
        const b_better = b.logicalOr(b.iEqual(cur.i, sentinel), b.logicalOr(b.fGt(bv, cur.v), b.logicalAnd(b.fEq(bv, cur.v), b.uLt(bi, cur.i))));
        const b_wins = b.logicalAnd(b.iNotEqual(bi, sentinel), b_better);
        cur = .{ .v = b.select(tf32, b_wins, bv, cur.v), .i = b.select(tu32, b_wins, bi, cur.i) };
    }
    return cur;
}

const sentinel_i: u32 = 0xFFFFFFFF;
const neg_max: f32 = -3.4028234e38;
const Pair = struct { v: f32, i: u32 };

fn better(a: Pair, b: Pair) bool {
    if (b.i == sentinel_i) return false;
    return a.i == sentinel_i or b.v > a.v or (b.v == a.v and b.i < a.i);
}

fn tree(lanes: []Pair) Pair {
    var stride = lanes.len / 2;
    while (stride > 0) : (stride /= 2) {
        for (0..stride) |l| {
            if (better(lanes[l], lanes[l + stride])) lanes[l] = lanes[l + stride];
        }
    }
    return lanes[0];
}

fn xorFold(sg: *[32]Pair) void {
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        var next: [32]Pair = undefined;
        for (0..32) |l| next[l] = if (better(sg[l], sg[l ^ mask])) sg[l ^ mask] else sg[l];
        sg.* = next;
    }
}

fn wave32(lanes: []const Pair) Pair {
    var leaders: [32]Pair = @splat(.{ .v = neg_max, .i = sentinel_i });
    for (0..lanes.len / 32) |w| {
        var sg: [32]Pair = lanes[w * 32 ..][0..32].*;
        xorFold(&sg);
        for (sg) |p| std.debug.assert(p.i == sg[0].i);
        leaders[w] = sg[0];
    }
    if (lanes.len == 32) return leaders[0];
    xorFold(&leaders);
    return leaders[0];
}

test "ink2 argmax wave32: the butterfly picks the shared tree's winner bit for bit (ties, signed zeros, empties)" {
    const values = [_]f32{ neg_max, -1.0, -0.0, 0.0, 2.5, 2.5, 7.0 };
    var rng: u32 = 0x9E3779B9;
    for ([_]usize{ 64, 256 }) |n| {
        for (0..4000) |_| {
            var lanes: [256]Pair = undefined;
            for (0..n) |l| {
                rng = rng *% 1664525 +% 1013904223;
                const empty = (rng >> 28) < 3;
                lanes[l] = if (empty) .{ .v = neg_max, .i = sentinel_i } else .{ .v = values[(rng >> 8) % values.len], .i = @intCast((l * 37 + (rng >> 20)) % 4096 * 256 + l) };
            }
            const fast = wave32(lanes[0..n]);
            const slow = tree(lanes[0..n]);
            try std.testing.expectEqual(slow.i, fast.i);
            try std.testing.expectEqual(@as(u32, @bitCast(slow.v)), @as(u32, @bitCast(fast.v)));
        }
    }
}

test "ink2 argmax wave32: modules validate with one barrier and a wave-sized shared array; the trees keep theirs" {
    const a = std.testing.allocator;
    const validate = @import("kernels_inkling2_validate_deep_module.zig").validateDeepModule;
    const cases = .{
        .{ module_owner.buildInk2ArgmaxStage0Wave32, 1, 20, 64 },
        .{ module_owner.buildInk2ArgmaxStage1Wave32, 1, 20, 16 },
        .{ module_owner.buildInk2ArgmaxStage0, 9, 0, 2048 },
        .{ module_owner.buildInk2ArgmaxStage1, 7, 0, 512 },
    };
    inline for (cases) |c| {
        const words = try c[0](a);
        defer a.free(words);
        const st = try validate(a, words, false);
        try std.testing.expectEqual(@as(u32, c[1]), st.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, c[2]), st.sg_shuffle_xor_count);
        try std.testing.expectEqual(@as(u64, c[3]), st.lds_bytes);
    }
}
