//! Grouped TFQ5 Metal MoE on the host: the plan's permutation, one weight read an item, and each pair's bytes.
const std = @import("std");
const fake = @import("metal");
const grouped = @import("tfq5_metal_grouped.zig");
const plan = @import("tfq5_moe_group_plan.zig");
const emu = @import("tfq5_moe_group_emu.zig");

const T = std.testing;
const widths = [_]u32{ 1, 2, 8, 16, 32, 64 };

const Picks = enum { random, shared, distinct, invalid, sorted };

/// Row r's top-k at r * stride; `random` and `invalid` are unsorted, `invalid` adds -1 and out-of-range ids.
fn fill(rng: std.Random, kind: Picks, rows: u32, top_k: u32, stride: u32, experts: u32, out: []i32) void {
    @memset(out, -7);
    for (0..rows) |r| for (0..top_k) |s| {
        const q: u32 = @intCast(r * top_k + s);
        out[r * stride + s] = switch (kind) {
            .random => @intCast(rng.uintLessThan(u32, experts)),
            .shared => 3,
            .distinct => @intCast(q % experts),
            .invalid => if (q % 5 == 1) -1 else if (q % 7 == 2) @intCast(experts + q) else @intCast(rng.uintLessThan(u32, experts)),
            .sorted => @intCast((r + s) % experts),
        };
    };
}

/// The expert a pair's pick names, invalid picks as `experts`.
fn idOf(picks: []const i32, q: u32, top_k: u32, stride: u32, experts: u32) u32 {
    const e = picks[(q / top_k) * stride + q % top_k];
    return if (e < 0 or @as(u32, @intCast(e)) >= experts) experts else @intCast(e);
}

/// Every property the kernels rely on, for one plan.
fn checkPlan(picks: []const i32, rows: u32, top_k: u32, stride: u32, experts: u32) !void {
    const pairs = rows * top_k;
    var words: [plan.words(plan.max_pairs)]u32 = undefined;
    var again: [plan.words(plan.max_pairs)]u32 = undefined;
    const n = plan.plan(picks, rows, top_k, stride, experts, &words);
    _ = plan.plan(picks, rows, top_k, stride, experts, &again);
    try T.expectEqualSlices(u32, words[0..plan.words(pairs)], again[0..plan.words(pairs)]);
    try T.expect(n >= 1 and n <= plan.maxItems(pairs, experts));
    const slots = words[1 + pairs ..][0..pairs];
    var seen: [plan.max_pairs]bool = @splat(false);
    for (slots) |q| {
        try T.expect(q < pairs and !seen[q]);
        seen[q] = true;
    }
    var counts: [400]u32 = @splat(0);
    for (0..pairs) |q| counts[idOf(picks, @intCast(q), top_k, stride, experts)] += 1;
    var next: u32 = 0;
    var minimal: u32 = 0;
    for (counts[0 .. experts + 1]) |cnt| minimal += (cnt + plan.rows_per_item - 1) / plan.rows_per_item;
    try T.expectEqual(minimal, n);
    var prev: ?plan.Item = null;
    for (words[1..][0..n]) |w| {
        const it = plan.unpack(w);
        try T.expect(it.len >= 1 and it.len <= plan.rows_per_item and it.expert <= experts);
        try T.expectEqual(next, it.first);
        next += it.len;
        if (prev) |p| {
            try T.expect(p.expert <= it.expert);
            // an expert takes a second item only once its first holds eight pairs
            if (p.expert == it.expert) try T.expectEqual(plan.rows_per_item, p.len);
        }
        for (slots[it.first..][0..it.len], 0..) |q, k| {
            try T.expectEqual(it.expert, idOf(picks, q, top_k, stride, experts));
            if (k > 0) try T.expect(slots[it.first + k - 1] < q);
        }
        if (prev) |p| if (p.expert == it.expert) try T.expect(slots[p.first + p.len - 1] < slots[it.first]);
        prev = it;
    }
    try T.expectEqual(pairs, next);
}

test "TFQ5 group plan: an exact permutation by expert at 1 to 64 rows, top-k 6 and 8, every pick pattern" {
    var prng = std.Random.DefaultPrng.init(0x7F5E);
    var picks: [64 * 10]i32 = undefined;
    for (widths) |rows| for ([_]u32{ 6, 8 }) |top_k| for ([_]u32{ 384, 256, 8 }) |experts| {
        for (std.enums.values(Picks)) |kind| for ([_]u32{ top_k, top_k + 2 }) |stride| {
            fill(prng.random(), kind, rows, top_k, stride, experts, &picks);
            try checkPlan(&picks, rows, top_k, stride, experts);
        };
    };
}

test "TFQ5 group plan: one shared expert fills items of eight; distinct experts take one item each" {
    var picks: [64 * 6]i32 = undefined;
    var words: [plan.words(plan.max_pairs)]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(1);
    fill(prng.random(), .shared, 64, 6, 6, 384, &picks);
    try T.expectEqual(@as(u32, 48), plan.plan(&picks, 64, 6, 6, 384, &words));
    fill(prng.random(), .distinct, 64, 6, 6, 384, &picks);
    try T.expectEqual(@as(u32, 384), plan.plan(&picks, 64, 6, 6, 384, &words));
    try T.expectEqual(@as(u32, 384), plan.maxItems(384, 384));
    @memset(&picks, -1);
    try T.expectEqual(@as(u32, 48), plan.plan(&picks, 64, 6, 6, 384, &words));
    try T.expectEqual(@as(u32, 384), plan.unpack(words[1]).expert);
}

const Fixture = struct {
    words: []u32,
    scales: []f16,
    su_sv: []f16,
    metas: []emu.Meta,
    lut: [2048]f16,

    fn init(a: std.mem.Allocator, rng: std.Random, experts: usize, k: u32) !Fixture {
        var f: Fixture = undefined;
        for (&f.lut) |*v| v.* = @floatCast((rng.float(f32) * 2 - 1) * 0.6);
        f.metas = try a.alloc(emu.Meta, experts);
        var words: std.ArrayList(u32) = .empty;
        var scales: std.ArrayList(f16) = .empty;
        var su_sv: std.ArrayList(f16) = .empty;
        for (f.metas, 0..) |*m, e| {
            m.flags = switch (e % 4) {
                0 => 0x3F,
                1 => 0x3A, // no gate or up su: the shared-rotation path
                2 => 0x15, // su only
                else => 0x3F,
            };
            for (0..3) |which| {
                m.rate[which] = 3 + @as(u32, @intCast((e * 3 + which * 5) % 8));
                m.word[which] = words.items.len;
                for (0..(k / 128) * (k / 128) * 256 * m.rate[which]) |_| try words.append(a, rng.int(u32));
                m.sc[which] = @intCast(scales.items.len);
                for (0..(k / 128) * (k / 128)) |_| try scales.append(a, @floatCast(0.02 + rng.float(f32) * 0.1));
                m.su[which] = @intCast(su_sv.items.len);
                for (0..k) |_| try su_sv.append(a, @floatCast(0.6 + rng.float(f32) * 0.8));
                m.sv[which] = @intCast(su_sv.items.len);
                for (0..k) |_| try su_sv.append(a, @floatCast(0.6 + rng.float(f32) * 0.8));
            }
            // an expert whose gate and up share one su vector, as a checkpoint may write them
            if (e % 4 == 3) m.su[1] = m.su[0];
        }
        f.words = try words.toOwnedSlice(a);
        f.scales = try scales.toOwnedSlice(a);
        f.su_sv = try su_sv.toOwnedSlice(a);
        return f;
    }

    fn deinit(f: *Fixture, a: std.mem.Allocator) void {
        inline for (.{ f.words, f.scales, f.su_sv, f.metas }) |s| a.free(s);
    }

    fn model(f: *const Fixture, k: u32) emu.Model {
        return .{ .words = f.words, .scales = f.scales, .su_sv = f.su_sv, .metas = f.metas, .lut = &f.lut, .dims = k, .inter = k };
    }
};

const Run = struct { act: []f32, ey: []f32, count: emu.Count = .{} };

fn run(a: std.mem.Allocator, m: emu.Model, call: emu.Call, picks: []const i32, x: []const f32, group: bool, words: []u32) !Run {
    const pairs = call.rows * call.top_k;
    var r: Run = .{ .act = try a.alloc(f32, pairs * m.inter), .ey = try a.alloc(f32, call.rows * call.out_slot_stride * m.dims) };
    @memset(r.act, 7.5);
    @memset(r.ey, 9.25);
    if (group) emu.grouped(m, call, picks, x, r.act, r.ey, &r.count, words) else emu.perPair(m, call, picks, x, r.act, r.ey, &r.count);
    return r;
}

fn sameBytes(a: []const f32, b: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

test "TFQ5 grouped MoE replay: every pair's act and ey bytes equal the per-pair kernels' at 1 to 64 rows, top-k 6" {
    const a = T.allocator;
    var prng = std.Random.DefaultPrng.init(0x6A0C);
    const rng = prng.random();
    const k: u32 = 256;
    const experts: u32 = 24;
    var f = try Fixture.init(a, rng, experts, k);
    defer f.deinit(a);
    const m = f.model(k);
    const top_k: u32 = 6;
    const per_pair_blocks: usize = 2 * 2 * 2 + 2 * 2;
    var picks: [64 * 8]i32 = undefined;
    var words: [plan.words(plan.max_pairs)]u32 = undefined;
    for (widths) |rows| for (std.enums.values(Picks)) |kind| {
        if (rows == 64 and kind != .random and kind != .shared) continue;
        const stride = top_k + @intFromBool(kind == .sorted);
        const call: emu.Call = .{ .rows = rows, .top_k = top_k, .pick_stride = stride, .x_stride = k + 128, .out_slot_stride = top_k + 1 };
        fill(rng, kind, rows, top_k, stride, experts, &picks);
        const x = try a.alloc(f32, rows * call.x_stride);
        defer a.free(x);
        for (x) |*v| v.* = (rng.float(f32) * 2 - 1) * 0.8;
        const one = try run(a, m, call, &picks, x, false, &words);
        defer inline for (.{ one.act, one.ey }) |s| a.free(s);
        const many = try run(a, m, call, &picks, x, true, &words);
        defer inline for (.{ many.act, many.ey }) |s| a.free(s);
        try T.expect(sameBytes(one.act, many.act));
        try T.expect(sameBytes(one.ey, many.ey));
        var valid: usize = 0;
        for (0..rows * top_k) |q| valid += @intFromBool(idOf(&picks, @intCast(q), top_k, stride, experts) < experts);
        try T.expectEqual(valid * per_pair_blocks, one.count.blocks);
        var items_valid: usize = 0;
        for (words[1..][0..words[0]]) |w| items_valid += @intFromBool(plan.unpack(w).expert < experts);
        try T.expectEqual(items_valid * per_pair_blocks, many.count.blocks);
        if (kind == .shared and rows >= 2) try T.expect(many.count.blocks * 8 <= one.count.blocks + 7 * per_pair_blocks);
    };
}

test "TFQ5 grouped MoE replay: planted control, a plan with two slots swapped moves bytes" {
    const a = T.allocator;
    var prng = std.Random.DefaultPrng.init(0xC0);
    const rng = prng.random();
    var f = try Fixture.init(a, rng, 8, 128);
    defer f.deinit(a);
    const m = f.model(128);
    const call: emu.Call = .{ .rows = 4, .top_k = 6, .pick_stride = 6, .x_stride = 128, .out_slot_stride = 6 };
    var picks: [24]i32 = undefined;
    fill(rng, .random, 4, 6, 6, 8, &picks);
    const x = try a.alloc(f32, 4 * 128);
    defer a.free(x);
    for (x) |*v| v.* = rng.float(f32) - 0.5;
    var words: [plan.words(plan.max_pairs)]u32 = undefined;
    const one = try run(a, m, call, &picks, x, false, &words);
    defer inline for (.{ one.act, one.ey }) |s| a.free(s);
    _ = plan.plan(&picks, 4, 6, 6, 8, &words);
    const first = plan.unpack(words[1]);
    const last = plan.unpack(words[words[0]]);
    std.mem.swap(u32, &words[1 + 24 + first.first], &words[1 + 24 + last.first]);
    var bad: Run = .{ .act = try a.alloc(f32, 24 * 128), .ey = try a.alloc(f32, 24 * 128) };
    defer inline for (.{ bad.act, bad.ey }) |s| a.free(s);
    @memset(bad.act, 7.5);
    @memset(bad.ey, 9.25);
    emu.items(m, call, &words, x, bad.act, bad.ey, &bad.count);
    try T.expect(!sameBytes(one.ey, bad.ey));
}

test "TFQ5 grouped Metal encode: plan, barrier, gate/up and down over the bound items, per-pair bindings" {
    fake.live = 0;
    var g = (grouped.Grouped.load(.{})) orelse return error.TestUnexpectedResult;
    var e: fake.Encoder = .{};
    const B = fake.Buffer;
    const layer = .{ .words = .{ .buf = B{ .id = 1, .len = 0 }, .off = 0 }, .scales = .{ .buf = B{ .id = 2, .len = 0 }, .off = 0 }, .su_sv = .{ .buf = B{ .id = 3, .len = 0 }, .off = 0 }, .metas = .{ .buf = B{ .id = 4, .len = 0 }, .off = 0 }, .lut_fp16 = .{ .buf = B{ .id = 5, .len = 0 }, .off = 0 }, .dims = @as(u32, 2048), .inter = @as(u32, 512) };
    const ref = struct {
        fn of(id: usize, off: usize) struct { buf: B, off: usize } {
            return .{ .buf = .{ .id = id, .len = 0 }, .off = off };
        }
    }.of;
    const params = .{ .rows = @as(u32, 16), .top_k = @as(u32, 8), .experts = @as(u32, 256) };
    g.encode(&e, layer, ref(6, 64), ref(7, 0), ref(8, 128), ref(9, 256), params);
    const items = plan.maxItems(128, 256);
    try T.expectEqual(@as(u32, 128), items);
    const want = [_]fake.Call{
        .{ .pipeline = "tf_tfq5_moe_group_plan" },        .{ .buffer = .{ .id = 7, .off = 0, .at = 0 } },                                                  .{ .buffer = .{ .id = 0xB0F, .off = 0, .at = 1 } },
        .{ .value = 2 },                                  .{ .dispatch = .{ .groups = .{}, .threads = .{ .width = 128 } } },                               .barrier,
        .{ .pipeline = "tf_tfq5_moe_gu_grouped" },        .{ .buffer = .{ .id = 1, .off = 0, .at = 0 } },                                                  .{ .buffer = .{ .id = 2, .off = 0, .at = 1 } },
        .{ .buffer = .{ .id = 3, .off = 0, .at = 2 } },   .{ .buffer = .{ .id = 4, .off = 0, .at = 3 } },                                                  .{ .buffer = .{ .id = 5, .off = 0, .at = 4 } },
        .{ .buffer = .{ .id = 6, .off = 64, .at = 5 } },  .{ .buffer = .{ .id = 0xB0F, .off = 0, .at = 6 } },                                              .{ .buffer = .{ .id = 8, .off = 128, .at = 7 } },
        .{ .value = 8 },                                  .{ .dispatch = .{ .groups = .{ .width = 4, .height = items }, .threads = .{ .width = 256 } } },  .barrier,
        .{ .pipeline = "tf_tfq5_moe_down_grouped" },      .{ .buffer = .{ .id = 1, .off = 0, .at = 0 } },                                                  .{ .buffer = .{ .id = 2, .off = 0, .at = 1 } },
        .{ .buffer = .{ .id = 3, .off = 0, .at = 2 } },   .{ .buffer = .{ .id = 4, .off = 0, .at = 3 } },                                                  .{ .buffer = .{ .id = 5, .off = 0, .at = 4 } },
        .{ .buffer = .{ .id = 8, .off = 128, .at = 5 } }, .{ .buffer = .{ .id = 0xB0F, .off = 0, .at = 6 } },                                              .{ .buffer = .{ .id = 9, .off = 256, .at = 7 } },
        .{ .value = 8 },                                  .{ .dispatch = .{ .groups = .{ .width = 16, .height = items }, .threads = .{ .width = 256 } } },
    };
    try T.expectEqual(want.len, e.n);
    for (want, e.calls[0..e.n]) |w, got| try T.expectEqualDeep(w, got);
    try T.expectEqual(plan.words(plan.max_pairs) * 4, g.words.len);
    g.deinit();
    try T.expectEqual(@as(isize, 0), fake.live);
}

test "TFQ5 grouped Metal load: a failed library or a narrow pipeline leaves the per-pair kernels and leaks nothing" {
    fake.live = 0;
    fake.fail_library = true;
    try T.expect(grouped.Grouped.load(.{}) == null);
    fake.fail_library = false;
    for ([_][]const u8{ "tf_tfq5_moe_group_plan", "tf_tfq5_moe_gu_grouped", "tf_tfq5_moe_down_grouped" }) |name| {
        fake.narrow = name;
        try T.expectError(error.UnsupportedTfq5Pipeline, grouped.Grouped.loadOrFail(.{}));
        try T.expectEqual(@as(isize, 0), fake.live);
    }
    fake.narrow = null;
}

test {
    _ = plan;
}
