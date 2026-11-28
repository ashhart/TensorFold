//! Startup diagnostics exercise an enabled cache that cannot hold its first legal state, without a device.
const std = @import("std");
const pool = @import("cuda_kv_pool.zig");
const api = @import("engine_api");
const t = std.testing;
const Fake = struct {
    pub const snap_grid = 2048;
    pub const snap_save = 1;
    var calls: usize = 0;
    pub fn snap_min_bytes(target: *anyopaque) u64 {
        const bytes: *u64 = @ptrCast(@alignCast(target));
        calls += 1;
        return bytes.*;
    }
};
const Log = struct {
    var calls: usize = 0;
    var text: [1024]u8 = undefined;
    var len: usize = 0;
    pub fn warn(comptime format: []const u8, args: anytype) void {
        calls += 1;
        len = (std.fmt.bufPrint(&text, format, args) catch unreachable).len;
    }
};
test "cache capacity: 256K context, four streams, 0.3 GiB cannot retain one planned state" {
    const bytes: u64 = 322122547;
    const o: api.Open = .{ .dir = "", .model_type = "glm5_next", .context = 262144, .lanes = 4 };
    var minimum: u64 = 384 << 20;
    const loaded = .{ .target = @as(*anyopaque, &minimum) };
    const kept = pool.kept(Fake, loaded, null, o, 10 << 30, (10 << 30) - bytes, 0, false);
    try t.expectEqual(bytes, kept.copied);
    const before = kept;
    Fake.calls = 0;
    const facts = pool.capacity(Fake, loaded, kept, 262144).?;
    try t.expectEqual(@as(usize, 1), Fake.calls);
    try t.expectEqual(bytes, facts.budget_bytes);
    try t.expectEqual(minimum, facts.minimum_state_bytes);
    Log.calls = 0;
    pool.warnCapacity(facts, false, 0, Log);
    try t.expectEqual(@as(usize, 1), Log.calls);
    for ([_][]const u8{ "322122547", "402653184", "--context", "--parallel", "--prompt-cache-gib", "TENSORFOLD_MEMORY_RESERVE_GIB" }) |word| try t.expect(std.mem.indexOf(u8, Log.text[0..Log.len], word) != null);
    try t.expectEqualDeep(before, kept);
    Log.calls = 0;
    pool.warnCapacity(.{ .budget_bytes = minimum, .minimum_state_bytes = minimum }, false, 0, Log);
    pool.warnCapacity(.{ .budget_bytes = minimum + 1, .minimum_state_bytes = minimum }, false, 0, Log);
    pool.warnCapacity(facts, true, 0, Log);
    pool.warnCapacity(null, false, 0, Log);
    try t.expectEqual(@as(usize, 0), Log.calls);
    pool.warnCapacity(.{ .budget_bytes = minimum - 1, .minimum_state_bytes = minimum }, false, 0, Log);
    try t.expectEqual(@as(usize, 1), Log.calls);
    // on pages whose windows took the cache first, the warning names what they took and --prompt-cache-gib
    pool.warnCapacity(.{ .budget_bytes = 0, .minimum_state_bytes = minimum }, false, 12 << 30, Log);
    try t.expectEqual(@as(usize, 2), Log.calls);
    for ([_][]const u8{ "12.000 GiB", "windows past the engine's own", "--prompt-cache-gib N keeps N GiB" }) |word| try t.expect(std.mem.indexOf(u8, Log.text[0..Log.len], word) != null);
    try t.expectEqual(@as(?api.PromptCacheCapacity, null), pool.capacity(struct {}, loaded, kept, 262144));
    try t.expectEqual(@as(?api.PromptCacheCapacity, null), pool.capacity(Fake, loaded, kept, 2048));
}

test "CUDA cache default: a family without snapshot slots budgets its whole ask, one that declares them still half" {
    // no snap_slots: its states are copies, the cache the store's
    const Copies = struct {
        pub const snap_save = 1;
    };
    const Slots = struct {
        pub const snap_save = 1;
        pub const snap_slots = 1;
    };
    const o: api.Open = .{ .dir = "", .model_type = "qwen4_exp", .prompt_cache_gib = 6 };
    // the served shape's layout: 18,880 bytes a token, 4,096-token pages, a state's 110.28 MiB fixed part
    const l: @import("core").kv_pool.Layout = .{ .fixed_bytes = 0, .token_bytes = 18_880, .page_tokens = 4096, .snap_bytes = 115_642_368 };
    var problem: []const u8 = "";
    const copies = (try pool.plan(Copies, std.testing.allocator, l, 31 << 30, o, 262_144, &problem, false, false, 0, null)).?;
    try t.expectEqual(@as(usize, 0), copies.snaps);
    try t.expectEqual(@as(u64, 6 << 30), copies.copied); // the whole 6 GiB ask is the store's budget
    const slots = (try pool.plan(Slots, std.testing.allocator, l, 31 << 30, o, 262_144, &problem, false, false, 0, null)).?;
    try t.expectEqual(@as(usize, 27), slots.snaps); // a family that declares slots still reserves the half
    try t.expectEqual(@as(u64, 3_320_107_008), slots.copied); // the /stats budget the kvtier-pool window read
    try t.expectEqual(copies.pages, slots.pages); // the same pages: 2,977.7 MiB changes hands, not the plan
    // a family that declares slots and names a count keeps exactly that many, as before
    const named8 = (try pool.plan(Slots, std.testing.allocator, l, 31 << 30, o, 262_144, &problem, false, false, 0, 8)).?;
    try t.expectEqual(@as(usize, 8), named8.snaps);
    try t.expectEqual(@as(u64, 0), named8.copied); // slots only: the rest of the ask is pages, not copied rows
    try t.expectEqual(@as(u64, (6 << 30) - 8 * 115_642_368), named8.kept);
}

test "KV pool plan: a family's load-set window rows before its build constant, and none without either" {
    const l: @import("core").kv_pool.Layout = .{ .fixed_bytes = 0, .token_bytes = 1 << 20, .page_tokens = 1, .snap_bytes = 0 };
    const o: api.Open = .{ .dir = "model", .model_type = "n", .lanes = 8, .prompt_cache_gib = 0 };
    const Fixed = struct {
        pub const window_rows: u32 = 8;
    };
    const Loaded = struct {
        var rows: usize = 32;
        pub fn windowRows() usize {
            return rows;
        }
    };
    try t.expectEqual(@as(u64, 8192 + 8), pool.budgetOf(Fixed, l, 88 << 30, o, 8192, false, false, 0, null).window);
    try t.expectEqual(@as(u64, 8192 + 32), pool.budgetOf(Loaded, l, 88 << 30, o, 8192, false, false, 0, null).window);
    Loaded.rows = 48;
    try t.expectEqual(@as(u64, 8192 + 48), pool.budgetOf(Loaded, l, 88 << 30, o, 8192, false, false, 0, null).window);
    try t.expectEqual(@as(u64, 8192), pool.budgetOf(struct {}, l, 88 << 30, o, 8192, false, false, 0, null).window);
}
