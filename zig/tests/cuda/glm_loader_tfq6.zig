//! glm-loader-gate's TFQ v6 experts: a layer's four uploads made on the host from its shard, a tile at a time.
const std = @import("std");
const cuda = @import("cuda");

const fmt = cuda.tfq3_format.tfq6;
const Meta = *align(1) const fmt.Tfp6TensorMeta;

/// A rank's experts in the loader's order: each one's gate, up and down in turn, with offsets into these arrays.
const Made = struct {
    words: std.ArrayList(u32) = .empty,
    scales: std.ArrayList(u16) = .empty,
    su_sv: std.ArrayList(u16) = .empty,
    metas: std.ArrayList(fmt.ExpertMeta) = .empty,

    /// The 128 x 128 tiles of `m` in rows [lo, hi), or in those inputs of a `down`: where its words and scales start.
    fn tiles(o: *Made, a: std.mem.Allocator, shard: fmt.Tfp6Shard, m: Meta, down: bool, lo: usize, hi: usize) !struct { u64, u32 } {
        const at: struct { u64, u32 } = .{ o.words.items.len, @intCast(o.scales.items.len) };
        const across = m.c / 128;
        const all = shard.tensorWords(m);
        const each = all.len / (m.r / 128 * across);
        for (0..m.r / 128 * across) |t| {
            const from = 128 * (if (down) t % across else t / across);
            if (from < lo or from >= hi) continue;
            for (all[t * each ..][0..each]) |w| try o.words.append(a, w);
            try o.scales.append(a, shard.tensorScales(m)[t]);
        }
        return at;
    }

    /// Vector `v`, only its [lo, hi) if it runs along the width: where it starts, 0 without one.
    fn vector(o: *Made, a: std.mem.Allocator, v: ?[]align(1) const u16, wide: bool, lo: usize, hi: usize) !u32 {
        const at: u32 = @intCast(o.su_sv.items.len);
        for (v orelse return 0, 0..) |x, k| if (!wide or (k >= lo and k < hi)) try o.su_sv.append(a, x);
        return at;
    }
};

/// Layer `i`'s upload `moe.tfq6.WHAT` on the rank of share `s`, as `p.gpa`'s bytes.
pub fn made(p: anytype, c: anytype, s: anytype, i: u32, what: []const u8) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(p.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const path = try cuda.tfq6.findMoeShard(a, p.io, p.dir, i) orelse return error.MissingTfq6Shard;
    const shard = try fmt.validateTfp6Shard(try std.Io.Dir.cwd().readFileAlloc(p.io, path, a, .unlimited));
    const lo = s.moe.lo;
    const hi = s.moe.hi;
    var o: Made = .{};
    for (0..c.experts) |e| {
        var x = std.mem.zeroes(fmt.ExpertMeta);
        var a8 = true;
        var gate_su: ?u32 = null;
        inline for (.{ "gate", "up", "down" }, 0..) |proj, j| {
            const down = j == 2;
            const m = shard.find(try std.fmt.allocPrint(a, "e{d:0>3}.{s}", .{ e, proj })) orelse return error.MissingExpert;
            const size: [2]usize = if (down) .{ c.hidden, c.moe_inter } else .{ c.moe_inter, c.hidden };
            if (m.r != size[0] or m.c != size[1]) return error.CutOutside;
            @field(x, proj ++ "_word_off"), @field(x, proj ++ "_sc_off") = try o.tiles(a, shard, m, down, lo, hi);
            const shared = j == 1 and m.hasSu() and gate_su == m.su_off; // gate and up may share one S_u
            if (j == 0 and m.hasSu()) gate_su = m.su_off;
            @field(x, proj ++ "_su_off") = if (shared) x.gate_su_off else try o.vector(a, shard.tensorSu(m), down, lo, hi);
            @field(x, proj ++ "_sv_off") = try o.vector(a, shard.tensorSv(m), !down, lo, hi);
            @field(x, proj ++ "_rate_x2") = m.rate_x2;
            x.flags |= @as(u32, @intFromBool(m.hasSu())) << (2 * j) | @as(u32, @intFromBool(m.hasSv())) << (2 * j + 1);
            a8 = a8 and m.hasA8();
        }
        if (a8) x.flags |= 64;
        try o.metas.append(a, x);
    }
    inline for (.{ "words", "scales", "su_sv", "metas" }) |f| {
        if (std.mem.eql(u8, what, f)) return p.gpa.dupe(u8, std.mem.sliceAsBytes(@field(o, f).items));
    }
    return error.UnknownUpload;
}
