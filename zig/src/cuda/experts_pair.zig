//! Two GLM prompt allocations on one NVFP4 grouped plan, with 128 pairs an item.

const std = @import("std");
const experts = @import("experts.zig");
const layout = @import("experts_prompt_layout.zig");
const Plan = @import("grouped.zig").Plan;
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;

/// Member IDs below `split` select A, the rest select B; each pair keeps its original arithmetic.
pub fn run(e: *const experts.Nvfp4Experts, s: Stream, epi: experts.Epi, a: experts.Rows, b: experts.Rows, l: experts.Layer, p: Plan, out_a: u64, out_b: u64, split: usize, items: usize, skip: i32) !void {
    if (epi == .down_f32 or (epi == .up and l.relu2)) return error.EpilogueNotBuilt;
    const gate = epi == .up;
    try sameRows(gate, a, b, split);
    const parts: usize = if (gate) 2 else 1;
    const nb = (if (gate) l.width else l.dims) / experts.Nvfp4Experts.cols;
    if (items < 1) return;
    const fi: usize = @intFromBool(!gate);
    const wn = experts.Nvfp4Experts.pair_prompt_wn[fi];
    const blocks = try grid(items, nb, wn);
    var args: launch_.Args = .{};
    args.add(a.x);
    args.add(@as(i32, @intCast(a.stride)));
    args.add(@as(i32, @intCast(if (gate) a.slots else 0)));
    args.add(if (gate) l.up else l.down);
    args.add(if (gate) l.up_scale else l.down_scale);
    args.add(@as(i32, @intCast((if (gate) l.dims else l.width) / 32)));
    args.add(@as(i32, @intCast(nb)));
    for ([_]u64{ p.items, p.counts, p.members, out_a }) |v| args.add(v);
    args.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
    args.add(if (gate) l.limit else @as(f32, 0.0));
    args.add(skip);
    args.add(b.x);
    args.add(out_b);
    args.add(@as(i32, @intCast(split)));
    const cfg: launch_.Config = .{ .grid = .{ .x = blocks, .y = 1, .z = 1 }, .block = .{ .x = @intCast(2 * wn * 32), .y = 1, .z = 1 }, .shared = layout.pairPromptSmem(parts, wn) };
    try launch_.launch(e.pair_fns[fi], cfg, s, &args);
}

/// The most blocks a launch may have in x: CUDA's grid limit, and the kernel decodes blockIdx.x as a signed int.
pub const max_grid_x: u32 = std.math.maxInt(i32);

/// Every item's ceil(nb / wn) column groups as one grid.x, refused past max_grid_x rather than truncated or wrapped.
pub fn grid(items: usize, nb: usize, wn: usize) error{PairGridTooLarge}!u32 {
    const groups = nb / wn + @intFromBool(nb % wn != 0);
    const x = std.math.mul(usize, items, groups) catch return error.PairGridTooLarge;
    if (x > max_grid_x) return error.PairGridTooLarge;
    return @intCast(x);
}

/// The kernel takes A's stride and slots for both chunks, so B must match them and `split` must end one of A's rows.
fn sameRows(gate: bool, a: experts.Rows, b: experts.Rows, split: usize) !void {
    if (a.stride != b.stride or (gate and a.slots != b.slots)) return error.PairRowsDiffer;
    if (gate and a.slots > 0 and split % a.slots != 0) return error.PairSplitMidRow;
}

const testing = std.testing;

fn layer() experts.Layer {
    return .{ .format = .nvfp4, .up = 0, .down = 0, .width = 64, .dims = 64, .experts = 4 };
}

/// No items: `run` returns before any launch, so a host test sees only its argument checks.
fn noItems(epi: experts.Epi, a: experts.Rows, b: experts.Rows, split: usize) !void {
    const plan: Plan = .{ .members = 0, .items = 0, .counts = 0, .rank = 0, .hist = 0 };
    return run(undefined, undefined, epi, a, b, layer(), plan, 0, 0, split, 0, -1);
}

test "experts pair: B with A's stride and slots and a split on a row of A passes, as the GLM pair calls them" {
    const slots = 9;
    try noItems(.up, .{ .x = 1, .stride = 64, .slots = slots }, .{ .x = 2, .stride = 64, .slots = slots }, 3 * slots);
    try noItems(.down_bf16, .{ .x = 1, .stride = 64 }, .{ .x = 2, .stride = 64 }, 3 * slots);
    try noItems(.up, .{ .x = 1, .stride = 64, .slots = slots }, .{ .x = 2, .stride = 64, .slots = slots }, 0);
}

test "experts pair: a B stride or slot count the kernel would not see, or a split inside a row, is refused" {
    const slots = 9;
    try testing.expectError(error.PairRowsDiffer, noItems(.up, .{ .x = 1, .stride = 64, .slots = slots }, .{ .x = 2, .stride = 128, .slots = slots }, slots));
    try testing.expectError(error.PairRowsDiffer, noItems(.up, .{ .x = 1, .stride = 64, .slots = slots }, .{ .x = 2, .stride = 64, .slots = 8 }, slots));
    try testing.expectError(error.PairRowsDiffer, noItems(.down_bf16, .{ .x = 1, .stride = 64 }, .{ .x = 2, .stride = 32 }, slots));
    try testing.expectError(error.PairSplitMidRow, noItems(.up, .{ .x = 1, .stride = 64, .slots = slots }, .{ .x = 2, .stride = 64, .slots = slots }, slots + 1));
    try noItems(.down_bf16, .{ .x = 1, .stride = 64 }, .{ .x = 2, .stride = 64 }, slots + 1);
}

test "experts pair: the grid is each item's column groups, up to CUDA's 2^31 - 1 blocks and no further" {
    try testing.expectEqual(@as(u32, 1), try grid(1, 1, 4));
    try testing.expectEqual(@as(u32, 16), try grid(1, 64, 4));
    try testing.expectEqual(@as(u32, 17), try grid(1, 65, 4));
    try testing.expectEqual(@as(u32, 3 * 24), try grid(3, 192, 8));
    try testing.expectEqual(@as(u32, 0), try grid(5, 0, 8));
    // the old cast: items * ceil(nb / wn) for every row below and at the limit agrees with the checked value
    for ([_][3]usize{ .{ 4096, 64, 4 }, .{ 2049, 192, 8 }, .{ 77, 1000, 8 } }) |c| try testing.expectEqual(@as(u32, @intCast(c[0] * ((c[1] + c[2] - 1) / c[2]))), try grid(c[0], c[1], c[2]));
    try testing.expectEqual(max_grid_x, try grid(max_grid_x, 4, 4));
    try testing.expectEqual(max_grid_x - 1, try grid((max_grid_x - 1) / 2, 8, 4));
    try testing.expectError(error.PairGridTooLarge, grid(@as(usize, max_grid_x) + 1, 4, 4));
    try testing.expectError(error.PairGridTooLarge, grid(@as(usize, max_grid_x) / 16 + 1, 64, 4));
    try testing.expectError(error.PairGridTooLarge, grid(1 << 32, 1, 1));
    try testing.expectError(error.PairGridTooLarge, grid(std.math.maxInt(usize), 192, 8));
    try testing.expectError(error.PairGridTooLarge, grid(2, std.math.maxInt(usize), 1));
}

test "experts pair: a long prompt whose grid passes the limit is refused before any launch" {
    const slots = 8;
    const a: experts.Rows = .{ .x = 1, .stride = 64, .slots = slots };
    const b: experts.Rows = .{ .x = 2, .stride = 64, .slots = slots };
    const plan: Plan = .{ .members = 0, .items = 0, .counts = 0, .rank = 0, .hist = 0 };
    var wide = layer();
    wide.width = 2048;
    wide.dims = 6144;
    // gate-up: 2048 / 32 = 64 column blocks, 16 groups of 4; down: 6144 / 32 = 192, 24 groups of 8
    const over_up = @as(usize, max_grid_x) / 16 + 1;
    const over_down = @as(usize, max_grid_x) / 24 + 1;
    try testing.expectError(error.PairGridTooLarge, run(undefined, undefined, .up, a, b, wide, plan, 0, 0, 0, std.math.maxInt(usize), -1));
    try testing.expectError(error.PairGridTooLarge, run(undefined, undefined, .up, a, b, wide, plan, 0, 0, 0, over_up, -1));
    try testing.expectError(error.PairGridTooLarge, run(undefined, undefined, .down_bf16, a, b, wide, plan, 0, 0, 0, over_down, -1));
}
