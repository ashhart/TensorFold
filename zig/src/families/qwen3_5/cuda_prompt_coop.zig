//! TF_QWEN_PROMPT_COOP: a prompt chunk of 49 to 1,536 rows over an e4m3 cache, each 16-row fold shared by 2 to 4 warps.
const std = @import("std");
const cuda = @import("cuda");
const E = @import("cuda_engine.zig");
const geometry = @import("cuda_geometry.zig");
const Seg = @import("cuda_cache.zig").Seg;
const split = @import("cuda_prompt_split.zig");
const head_dim = geometry.head_dim;

/// A block shape: `p` warps a chain (16 rows of one query head) and `ch` chains a block (one key head, 64 rows).
pub const Shape = struct {
    p: u32,
    ch: u32,

    /// prefill_attention_coop.cuh's Shape::SMEM: two key slots, the staged queries, and the exchanged words.
    pub fn shared(c: Shape) u32 {
        return (2 * 32 * 32 + c.ch * 16 * 32) * 16 + (c.ch * 8 * 2 * 32 + c.ch * 8 * 16 + c.ch * c.p * 16) * 4;
    }

    /// Blocks a 64-row block and key head: its 24 chains over `ch`.
    fn perBlock(c: Shape) u32 {
        return 24 / c.ch;
    }
};

pub const shapes = [_]Shape{ .{ .p = 4, .ch = 2 }, .{ .p = 4, .ch = 3 }, .{ .p = 2, .ch = 4 }, .{ .p = 2, .ch = 6 } };
/// Each shape's block time against the tile kernel's block (8 chains in 8 warps), one block of either on every SM.
const block_time = [_]f32{ 0.335, 0.422, 0.52, 0.71 };
/// The SM count the block times are fitted on; a card of another count keeps the other prompt kernels.
pub const tuned_sms = 170;
/// Chunks of up to `fewest_rows` - 1 rows keep the other prompt kernels.
pub const fewest_rows = 49;
pub const most_rows = 1536;
/// Query heads a key head the kernel is built for (the 27B's 24 over 4).
const group = 6;

/// Instances of prefill_attention_coop.cuh; index 0 a whole window, 1 pages.
pub const Fns = struct { f: [shapes.len][2]cuda.Function, sms: usize };

fn symbol(c: Shape, paged: usize) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN25tf_prefill_attention_coop11coop_kernelILi{d}ELi{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi", .{ c.p, c.ch, paged });
}

pub fn resolve(attention: cuda.Module, sms: usize) !Fns {
    var f: Fns = .{ .f = undefined, .sms = sms };
    inline for (shapes, 0..) |c, i| inline for (0..2) |pg| {
        f.f[i][pg] = try attention.function(comptime symbol(c, pg));
        try f.f[i][pg].allowDynamicShared(c.shared());
    };
    return f;
}

var state: std.atomic.Value(u8) = .init(0); // 0 unread, 1 off, 2 on, 3 on and checked against the tile kernel

fn mode() u8 {
    var v = state.load(.monotonic);
    if (v == 0) {
        const env = @import("sys").environment;
        const on = env.value(bool, "TF_QWEN_PROMPT_COOP", @import("profile").lookup("TF_QWEN_PROMPT_COOP"), false) catch false;
        const check = env.value(bool, "TF_QWEN_PROMPT_SPLITK_VERIFY", @import("profile").lookup("TF_QWEN_PROMPT_SPLITK_VERIFY"), false) catch false;
        v = if (!on) 1 else if (check) 3 else 2;
        state.store(v, .monotonic);
    }
    return v;
}

/// TF_QWEN_PROMPT_SPLITK_VERIFY: every chunk of this path is also run by the tile kernel and compared bit for bit.
pub fn verifies() bool {
    return mode() == 3;
}

// The tile kernel's rows are compared out of e.po, the decode partials, which hold every chunk this path takes.
comptime {
    std.debug.assert(most_rows * 2 <= E.most_verify * 64 * 4);
}

/// Whether this chunk takes the cooperative path: the switch, head rows in the cache, and a shape from `pick`.
pub fn admits(e: *const E.Engine, sg: Seg, rows: usize) bool {
    const g = e.g;
    if (mode() == 1 or !g.heads) return false;
    return pick(rows, @intCast(sg.len), e.prompt_attn.coop.sms, g.kv_heads, g.q_heads, e.kv8) != null;
}

/// The rule: a chunk's shape from its rows, the cached keys, the card's SMs, the heads and the cache type, else null.
pub fn pick(rows: usize, cached: usize, sms: usize, kv_heads: usize, q_heads: usize, fp8: bool) ?usize {
    _ = cached; // a shape's block and the tile kernel's scan the same keys, so the cache's length moves neither's waves
    if (sms != tuned_sms or !fp8 or kv_heads == 0 or q_heads != group * kv_heads) return null;
    if (rows < fewest_rows or rows > most_rows) return null;
    return choose(rows, sms, kv_heads);
}

/// The shape for a chunk: the fewest predicted waves times block time; null when the tile kernel is as quick.
pub fn choose(rows: usize, sms: usize, kv_heads: usize) ?usize {
    const blocks = (rows + 63) / 64;
    const last_groups = (rows + 15) / 16 - 4 * (blocks - 1); // 16-row groups of the last 64-row block
    // the tile kernel's blocks: 3 of 8 chains (2 query heads x 64 rows) for every key head and 64-row block
    const tile_waves = (blocks * kv_heads * 3 + sms - 1) / sms;
    var best: ?usize = null;
    var best_t: f32 = 0.97 * @as(f32, @floatFromInt(tile_waves));
    for (shapes, block_time, 0..) |c, cost, i| {
        const last = (last_groups * group + c.ch - 1) / c.ch; // blocks of the last 64-row block that hold a row
        const active = ((blocks - 1) * c.perBlock() + last) * kv_heads;
        const t = @as(f32, @floatFromInt((active + sms - 1) / sms)) * cost;
        if (t < best_t) {
            best_t = t;
            best = i;
        }
    }
    return best;
}

/// The chunk's rows from byte `at` of e.qn into `out`, one launch of the chosen shape.
pub fn run(e: *E.Engine, sg: Seg, layer: usize, rows: usize, at: u64, out: u64) !void {
    const g = e.g;
    const i = pick(rows, @intCast(sg.len), e.prompt_attn.coop.sms, g.kv_heads, g.q_heads, e.kv8).?;
    const c = shapes[i];
    const paged = sg.pt != 0;
    var a: cuda.Args = .{};
    const words = split.cacheWords(e, sg, layer, at);
    for (words) |v| a.add(v);
    a.add(out);
    for ([_]usize{ @intCast(sg.len), rows, g.q_heads, g.kv_heads, group }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(@as(f32, 1.0 / 16.0));
    a.add(@as(c_int, @intCast(sg.cap)));
    a.add(@as(u64, if (paged) sg.pt else 0));
    a.add(@as(i64, if (paged) @as(i64, @intCast(sg.ps)) else 0));
    a.add(@as(c_int, if (paged) sg.ptok else 1));
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast((rows + 63) / 64 * c.perBlock()), .y = @intCast(g.kv_heads) }, .block = .{ .x = 32 * c.p * c.ch }, .shared = c.shared() };
    try cuda.launch.launch(e.prompt_attn.coop.f[i][@intFromBool(paged)], cfg, e.stream, &a);
}

test "Qwen prompt coop: the block shape per chunk size on 170 SMs and four key heads" {
    const t = std.testing;
    // null: the tile kernel already fills one or two waves
    for ([_][2]usize{ .{ 49, 0 }, .{ 100, 0 }, .{ 224, 0 }, .{ 256, 1 }, .{ 320, 1 }, .{ 352, 2 }, .{ 448, 2 }, .{ 480, 3 }, .{ 640, 3 }, .{ 960, 1 }, .{ 1024, 3 }, .{ 1344, 3 } }) |c|
        try t.expectEqual(@as(?usize, c[1]), choose(c[0], 170, 4));
    for ([_]usize{ 704, 896, 1408, 1536 }) |rows| try t.expectEqual(@as(?usize, null), choose(rows, 170, 4));
}

test "Qwen prompt coop: 47 and 48 rows keep the split passes' rows, 49 rows take a shape, at any cache length" {
    const t = std.testing;
    try t.expect(fewest_rows - 1 <= split.most_rows);
    for ([_]usize{ 0, 4096, 32768, 140000, 262095 }) |cached| {
        for ([_]usize{ 1, 16, 47, 48 }) |rows| try t.expectEqual(@as(?usize, null), pick(rows, cached, 170, 4, 24, true));
        try t.expectEqual(@as(?usize, 0), pick(49, cached, 170, 4, 24, true));
        try t.expectEqual(@as(?usize, 3), pick(1344, cached, 170, 4, 24, true));
        try t.expectEqual(@as(?usize, null), pick(1537, cached, 170, 4, 24, true));
        // a bf16 cache and other head layouts keep the tile kernel
        try t.expectEqual(@as(?usize, null), pick(49, cached, 170, 4, 24, false));
        try t.expectEqual(@as(?usize, null), pick(49, cached, 170, 4, 16, true));
        try t.expectEqual(@as(?usize, null), pick(49, cached, 170, 0, 0, true));
        // a card of another SM count than the block times' own keeps them too
        for ([_]usize{ 0, 48, 82, 84, 188 }) |sms| try t.expectEqual(@as(?usize, null), pick(49, cached, sms, 4, 24, true));
    }
}

test "Qwen prompt coop: the shared memory each shape asks for stays within one block's 99 KiB" {
    const t = std.testing;
    for (shapes, [_]u32{ 54784, 65792, 76288, 98048 }) |c, bytes| {
        try t.expectEqual(bytes, c.shared());
        try t.expect(c.shared() <= 99 * 1024);
        try t.expectEqual(@as(u32, 24), c.perBlock() * c.ch);
    }
}
