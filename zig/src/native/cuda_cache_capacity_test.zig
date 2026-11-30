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

test "a paged family that declares snap_save but no snap_slots, with snap_bytes 0, plans its whole ask for the store (qwen3_5 paged, no TF_QWEN_KV_SHARE)" {
    const Qwen = struct {
        pub const snap_save = 1;
    };
    const l: @import("core").kv_pool.Layout = .{ .fixed_bytes = 0, .token_bytes = 4096, .page_tokens = 512, .snap_bytes = 0 };
    const o: api.Open = .{ .dir = "", .model_type = "qwen3_5", .prompt_cache_gib = 16 };
    var problem: []const u8 = "";
    const p = (try pool.plan(Qwen, std.testing.allocator, l, 60 << 30, o, 262_144, &problem, false, false, 0, null)).?;
    try t.expectEqual(@as(usize, 0), p.snaps); // no slot is planned
    try t.expectEqual(@as(u64, 16 << 30), p.copied);
    const k = pool.kept(Qwen, .{}, p, o, 60 << 30, 0, 0, false);
    try t.expectEqual(@as(usize, 0), k.snaps);
    try t.expectEqual(@as(u64, 16 << 30), k.copied); // the whole ask, none held for slots the store drops
}

test "a family that declares snap_slots keeps its planned slots with snap_bytes set (the TF_QWEN_KV_SHARE control)" {
    const Slots = struct {
        pub const snap_save = 1;
        pub const snap_slots = 1;
    };
    const l: @import("core").kv_pool.Layout = .{ .fixed_bytes = 0, .token_bytes = 4096, .page_tokens = 512, .snap_bytes = 4 << 20 };
    const o: api.Open = .{ .dir = "", .model_type = "qwen3_5", .prompt_cache_gib = 16 };
    var problem: []const u8 = "";
    const p = (try pool.plan(Slots, std.testing.allocator, l, 60 << 30, o, 262_144, &problem, false, false, 0, 8)).?;
    try t.expectEqual(@as(usize, 8), p.snaps);
    const k = pool.kept(Slots, .{ .snap_bytes = 4 << 20 }, p, o, 60 << 30, 0, 0, false);
    try t.expectEqual(@as(usize, 8), k.snaps); // slots planned and delivered to the store
}

test "a GLM-shaped family keeps the slots TF_KV_SHARE names, though it declares no snap_slots" {
    // GLM-5.3-Flash on CUDA: share_states and no snap_slots. TF_KV_SHARE=4 passes four slots (cuda_streams.shareSlots).
    const Glm = struct {
        pub const snap_save = 1;
        pub const share_kept_ppm = 0;
        var got: usize = 0;
        pub fn attach(_: *anyopaque, _: u32, _: usize) !void {} // GLM's own: attach is what reaches share_states
        pub fn share_states(_: *anyopaque, snaps: usize, _: u32, _: ?@import("core").kv_pool.Budget) !void {
            got = snaps;
        }
    };
    const o: api.Open = .{ .dir = "", .model_type = "glm5_next", .prompt_cache_gib = 6 };
    // GLM's paged layout with TF_KV_SHARE: a kept state's slot is the layout's snap_bytes
    const l: @import("core").kv_pool.Layout = .{ .fixed_bytes = 0, .token_bytes = 13_056, .page_tokens = 512, .snap_bytes = 115_642_368 };
    const b = pool.budgetOf(Glm, l, 60 << 30, o, 262_144, false, false, 0, 4);
    try t.expect(b.slots_only); // TF_KV_SHARE's slots, not the copy-only default
    try t.expectEqual(@as(?usize, 4), b.snaps);
    var problem: []const u8 = "";
    const p = (try pool.plan(Glm, std.testing.allocator, l, 60 << 30, o, 262_144, &problem, false, false, 0, 4)).?;
    try t.expectEqual(@as(usize, 4), p.snaps);
    try t.expectEqual(@as(u64, 0), p.copied);
    Glm.got = 0;
    var ctx: u32 = 0;
    try t.expect(try pool.attach(Glm, std.testing.allocator, @ptrCast(&ctx), p, b, &problem));
    try t.expectEqual(@as(usize, 4), Glm.got); // the four slots reach families/glm/cuda_native.zig's share_states
}

test "a family whose layout names no slots plans its whole ask the same on either budgetOf (Flash Next after 97719b4)" {
    // Flash Next's decls: snap_save and no snap_slots; 97719b4 gives its paged layout snap_bytes 0
    const Fnx = struct {
        pub const snap_save = 1;
    };
    const l: @import("core").kv_pool.Layout = .{ .fixed_bytes = 0, .token_bytes = 18_880, .page_tokens = 4096, .snap_bytes = 0 };
    const o: api.Open = .{ .dir = "", .model_type = "qwen4_exp", .prompt_cache_gib = 6 };
    var problem: []const u8 = "";
    const b = pool.budgetOf(Fnx, l, 31 << 30, o, 262_144, false, false, 0, null);
    try t.expectEqual(@as(u64, 6 << 30), b.cache);
    try t.expect(!b.slots_only); // the plan above reads `snaps` null on main, 0 on the PR head: the same split either way
    const p = (try pool.plan(Fnx, std.testing.allocator, l, 31 << 30, o, 262_144, &problem, false, false, 0, null)).?;
    try t.expectEqual(@as(usize, 0), p.snaps);
    try t.expectEqual(@as(u64, 6 << 30), p.copied); // the whole named ask reaches the store, on both trees
}
