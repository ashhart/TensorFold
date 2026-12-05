//! Partition helpers over `fp8/config.Config`, delegating geometry math to `../fp8_partition.zig`.
const base = @import("../fp8_partition.zig");
const config = @import("config.zig");

const Config = config.Config;
pub const max_world = base.max_world;
pub const block = base.block;
pub const Share = base.Share;
pub const even = base.even;
pub const ffn = base.ffn;

pub const Attn = struct {
    heads: Share,
    q_rows: Share,
    gate_rows: Share,
    kv_rows: Share,
    o_cols: Share,
    q_a_rows: Share = .{ .lo = 0, .len = 0 },

    pub fn of(c: Config, layer: usize, rank: usize, world: usize) !Attn {
        const h = c.heads(layer);
        const hs = try even(h.count, 1, rank, world);
        const qa = even(c.q_lora, 1, rank, world) catch Share{ .lo = 0, .len = 0 };
        const a: Attn = .{
            .heads = hs,
            .q_rows = hs.scaled(h.nope + h.rope),
            .gate_rows = hs.scaled(h.v),
            .kv_rows = hs.scaled(h.nope + h.v),
            .o_cols = hs.scaled(h.v),
            .q_a_rows = qa,
        };
        for ([_]Share{ a.q_rows, a.gate_rows, a.o_cols }) |s| {
            if (s.lo % block != 0 or s.len % block != 0) return error.SplitNotOnBlocks;
        }
        return a;
    }
};

pub fn expert(c: Config, rank: usize, world: usize) !Share {
    return even(c.expert_width, block, rank, world);
}

pub const Engram = struct {
    heads: Share,
    cols: Share,
    bias: bool,

    pub fn of(c: Config, rank: usize, world: usize) !Engram {
        const total = config.engram_heads;
        if (world == 0 or world > max_world or rank >= world or total % world != 0) return error.UnsupportedWorld;
        const h = try even(total, 1, rank, world);
        return .{
            .heads = h,
            .cols = .{ .lo = h.lo * c.engram_dim, .len = h.len * c.engram_dim },
            .bias = rank == 0,
        };
    }

    pub fn rows(e: Engram, c: Config, slot: usize) Share {
        var lo: usize = 0;
        for (c.engram_sizes[slot][0..e.heads.lo]) |p| lo += @intCast(p);
        var len: usize = 0;
        for (c.engram_sizes[slot][e.heads.lo..][0..e.heads.len]) |p| len += @intCast(p);
        return .{ .lo = lo, .len = len };
    }
};

pub fn vocab(c: Config, rank: usize, world: usize) !Share {
    return even(c.vocab, 1, rank, world);
}

pub fn check(c: Config, world: usize, why: *config.Why) !void {
    if (world != 1 and world != 2 and world != 4) {
        why.set("Hy4-flash supports TP=1, 2 or 4 (got {d})", .{world});
        return error.UnsupportedWorld;
    }
    for (0..world) |r| {
        for (0..c.layers) |l| _ = Attn.of(c, l, r, world) catch |e| {
            why.set("layer {d}: {d} heads do not split over {d} ranks on {d}-row blocks", .{ l, c.heads(l).count, world, block });
            return e;
        };
        _ = expert(c, r, world) catch |e| return refuse(why, "routed expert width", c.expert_width, world, e);
        _ = ffn(c.shared_width, r, world) catch |e| return refuse(why, "shared expert width", c.shared_width, world, e);
        _ = ffn(c.dense_width, r, world) catch |e| return refuse(why, "dense FFN width", c.dense_width, world, e);
        _ = Engram.of(c, r, world) catch |e| return refuse(why, "Engram heads", config.engram_heads, world, e);
        _ = vocab(c, r, world) catch |e| return refuse(why, "vocabulary", c.vocab, world, e);
    }
}

fn refuse(why: *config.Why, what: []const u8, n: usize, world: usize, e: anyerror) anyerror {
    why.set("{s} {d} does not split over {d} ranks", .{ what, n, world });
    return e;
}
