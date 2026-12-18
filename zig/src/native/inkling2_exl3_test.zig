//! Host and Metal admission tests for native Inkling 2 Mini EXL3.
const std = @import("std");
const api = @import("engine_api");
const dspark = @import("../families/inkling2/metal_exl3/dspark.zig");
const st = @import("../families/inkling2/metal_exl3/state.zig");
const profile = @import("inkling2_exl3_profile.zig");
const native = @import("inkling2_exl3.zig");
const open = native.open;
const drafterDirectory = native.drafterDirectory;
const draftGateWidth = native.draftGateWidth;
const cacheBudget = native.cacheBudget;
const longest = native.longest;
const longestFor = native.longestFor;
const longestForRing = native.longestForRing;
const refusal = native.refusal;
const Host = native.Host;
const contextProblem = native.contextProblem;
const loadProblem = native.loadProblem;

test "Inkling native admission keeps DSpark opt-in and refuses --loops and learned modes" {
    var o: api.Open = .{ .dir = "checkpoint", .model_type = "inkling2_loop" };
    try std.testing.expect(refusal(o) == null);
    try std.testing.expect(drafterDirectory(o) == null);
    o.drafter = "checkpoint";
    try std.testing.expectEqualStrings("checkpoint", drafterDirectory(o).?);
    o.drafts = false;
    try std.testing.expect(drafterDirectory(o) == null);
    o.speed_up = "distributed";
    try std.testing.expect(refusal(o) != null);
    o.speed_up = null;
    o.loops = 2;
    try std.testing.expectEqualStrings("inkling2_loop: the model has exactly three core passes; --loops cannot override them", refusal(o).?);
    o.loops = null;
    o.vision = .{};
    try std.testing.expect(refusal(o) == null);
    o.vision = null;
    o.cfg_enabled = true;
    try std.testing.expect(refusal(o) != null);
    o.cfg_enabled = false;
    o.learn = "learned";
    try std.testing.expect(refusal(o) != null);
    try std.testing.expect(contextProblem(0, 10) != null);
    try std.testing.expect(contextProblem(-1, 10) != null);
    try std.testing.expect(contextProblem(11, 10) != null);
    try std.testing.expect(contextProblem(10, 10) == null);
}

test "Inkling native open publishes the exact admission refusal for --learn and --loops" {
    var problem: []const u8 = "not published";
    const o: api.Open = .{ .dir = "unused", .model_type = "inkling2_loop", .learn_conversations = true };
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations", problem);

    problem = "not published";
    const lo: api.Open = .{ .dir = "unused", .model_type = "inkling2_loop", .loops = 2 };
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, lo, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: the model has exactly three core passes; --loops cannot override them", problem);

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectEqualStrings("the native Inkling 2 Mini engine cannot load this checkpoint (FileNotFound)", try loadProblem(arena.allocator(), error.FileNotFound));
}

test "Inkling native open releases DSpark when the later context admission refuses (TF_INKLING2_METAL_DIR, TF_INKLING2_DSPARK_DIR)" {
    const dir = @import("sys").getenv("TF_INKLING2_METAL_DIR") orelse return error.SkipZigTest;
    const drafter_dir = @import("sys").getenv("TF_INKLING2_DSPARK_DIR") orelse return error.SkipZigTest;
    var problem: []const u8 = "not published";
    var o: api.Open = .{ .dir = dir, .model_type = "inkling2_loop", .context = 0, .drafter = drafter_dir };
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: --context must be at least one token, and the selected context must fit the Metal state budget", problem);
    o.context = std.math.maxInt(i64);
    problem = "not published";
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: --context exceeds the largest window this Mac can afford beside the checkpoint and DSpark state", problem);
    // Null skips errdefer; omitting explicit deinit leaks allocations caught by std.testing.allocator.
}

test "Inkling native open unwinds DSpark when the later Host allocation fails (TF_INKLING2_METAL_DIR, TF_INKLING2_DSPARK_DIR)" {
    const Fault = struct {
        drafter_allocated: bool = false,
        host_failed: bool = false,

        fn allocator(f: *@This()) std.mem.Allocator {
            return .{ .ptr = f, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
        }
        fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            if (f.drafter_allocated and len == @sizeOf(Host)) {
                f.host_failed = true;
                return null;
            }
            const memory = std.testing.allocator.rawAlloc(len, alignment, ra) orelse return null;
            if (len == @sizeOf(dspark.Drafter)) f.drafter_allocated = true;
            return memory;
        }
        fn resize(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) bool {
            return std.testing.allocator.rawResize(memory, alignment, len, ra);
        }
        fn remap(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) ?[*]u8 {
            return std.testing.allocator.rawRemap(memory, alignment, len, ra);
        }
        fn free(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
            std.testing.allocator.rawFree(memory, alignment, ra);
        }
    };
    const dir = @import("sys").getenv("TF_INKLING2_METAL_DIR") orelse return error.SkipZigTest;
    const drafter_dir = @import("sys").getenv("TF_INKLING2_DSPARK_DIR") orelse return error.SkipZigTest;
    var fault: Fault = .{};
    var problem: []const u8 = "";
    const o: api.Open = .{ .dir = dir, .model_type = "inkling2_loop", .context = 1, .lanes = 1, .drafter = drafter_dir };
    try std.testing.expectError(error.OutOfMemory, open(std.testing.allocator, fault.allocator(), std.testing.io, o, &problem));
    try std.testing.expect(fault.drafter_allocated and fault.host_failed);
    // Removing errdefer leaks DSpark and its weights in std.testing.allocator.
}

test "Inkling native draft gate width refuses anything but a stream count" {
    try std.testing.expectEqual(@as(u32, 0), try draftGateWidth(""));
    try std.testing.expectEqual(@as(u32, 0), try draftGateWidth(" 0 "));
    try std.testing.expectEqual(@as(u32, 2), try draftGateWidth("1"));
    try std.testing.expectEqual(@as(u32, 13), try draftGateWidth("12")); // drafts while at most a dozen drafted streams
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), try draftGateWidth("4294967294"));
    for ([_][]const u8{ "-1", "1.5", "x", "4294967295" }) |bad| {
        try std.testing.expectError(error.BadDraftGate, draftGateWidth(bad));
    }
}

test "Inkling native load limit clamps before integer conversion" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(8_000_000_000 - 5 * gib, try cacheBudget(16 * gib, 14 * gib, "8", 3 * gib));
    try std.testing.expectEqual(9 * gib, try cacheBudget(16 * gib, 14 * gib, "1e30", 3 * gib));
    try std.testing.expectEqual(0, try cacheBudget(4 * gib, 4 * gib, null, 3 * gib));
    for ([_][]const u8{ "0", "-1", "nan", "inf", "bad" }) |text| {
        try std.testing.expectError(error.BadLoadLimit, cacheBudget(16 * gib, 14 * gib, text, 3 * gib));
    }
}

test "Inkling native RAM-aware profile and cacheBudget fit 16 GB, 24 GB, 36 GB, and 96 GB Macs cleanly" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    const shards_bytes: u64 = 8_856 * mib; // measured EXL3 Mini 2.5bpw checkpoint shards
    const fp8_prefill_bytes: u64 = 38 * mib; // NAX w_bf16 when tensorUnits=true
    const df2_fixed: u64 = 565 * mib; // measured dflash2.fixedBytes() with 32k shortlist
    const df2_lane: u64 = (42 * mib) + (512 * 1024); // measured 42.5 MiB/stream DFlash2 KV ring
    const exl3_128: u64 = 50 * mib; // conservative EXL3 scratch + descriptors at prompt_rows=128
    const exl3_512: u64 = 120 * mib; // conservative EXL3 scratch + descriptors at prompt_rows=512
    const exl3_4096: u64 = 890 * mib; // EXL3 scratch + 81 MiB prefill_slc buffers at prompt_rows=4096

    // Default unfixed lanes cap to 2 on <= 18 GiB Macs, while explicit --parallel N is honored.
    try std.testing.expectEqual(@as(u32, 2), native.effectiveLanes(8, false, 16 * gib));
    try std.testing.expectEqual(@as(u32, 1), native.effectiveLanes(1, false, 16 * gib));
    try std.testing.expectEqual(@as(u32, 4), native.effectiveLanes(4, true, 16 * gib));
    try std.testing.expectEqual(@as(u32, 8), native.effectiveLanes(8, true, 16 * gib));
    try std.testing.expectEqual(@as(u32, 8), native.effectiveLanes(8, false, 24 * gib));
    try std.testing.expectEqual(@as(u32, 8), native.effectiveLanes(8, false, 96 * gib));

    // 16 GiB Mac (10.67 GiB working set): prompt_rows=128 fits >=4K for default(2), --parallel 1, and --parallel 4.
    const p16 = profile.Profile.resolve(true, false, 16 * gib);
    try std.testing.expectEqual(@as(u32, 128), p16.prompt_rows);
    const scratch16 = st.scratchBytesFor(st.batch_rows, st.max_attention_stride, st.visit_slots) +
        st.scratchBytesFor(p16.prompt_rows, st.max_attention_stride, st.visit_slots);
    const resident16_df2 = shards_bytes + fp8_prefill_bytes + exl3_128 + scratch16 + df2_fixed;
    const ws16_tight: u64 = (16 * gib * 2) / 3; // 10.67 GiB
    const budget16_tight = try cacheBudget(16 * gib, ws16_tight, null, resident16_df2);
    const ring16 = st.slidingRingFor(p16.prompt_rows);
    const lanes16_def = native.effectiveLanes(8, false, 16 * gib);
    try std.testing.expect(longestForRing(st.visit_slots, ring16, budget16_tight, 1048576, lanes16_def, df2_lane, 0, 0) >= 4096);
    try std.testing.expect(longestForRing(st.visit_slots, ring16, budget16_tight, 1048576, 1, df2_lane, 0, 0) >= 4096);
    try std.testing.expect(longestForRing(st.visit_slots, ring16, budget16_tight, 1048576, 4, df2_lane, 0, 0) >= 4096);
    // Explicit --parallel 8 on 16 GiB drops automatic DFlash2 and boots plain with >= 24K context.
    const fits16_p8_df2 = longestForRing(st.visit_slots, ring16, budget16_tight, 1048576, 8, df2_lane, 0, 0);
    try std.testing.expect(fits16_p8_df2 < 4096);
    const budget16_plain = try cacheBudget(16 * gib, ws16_tight, null, resident16_df2 - df2_fixed);
    try std.testing.expect(longestForRing(st.visit_slots, ring16, budget16_plain, 1048576, 8, 0, 0, 0) >= 24_000);

    // 16 GiB Mac with 12 GiB working set fits >= 32K context with DFlash2 at default lanes.
    const budget16_12 = try cacheBudget(16 * gib, 12 * gib, null, resident16_df2);
    try std.testing.expect(longestForRing(st.visit_slots, ring16, budget16_12, 1048576, lanes16_def, df2_lane, 0, 0) >= 32_768);

    // 24 GiB Mac (16 GiB and 18 GiB working sets): prompt_rows=512 fits >= 100K context with 8 streams + DFlash2.
    const p24 = profile.Profile.resolve(true, true, 24 * gib);
    try std.testing.expectEqual(@as(u32, 512), p24.prompt_rows);
    const scratch24 = st.scratchBytesFor(st.batch_rows, st.max_attention_stride, st.visit_slots) +
        st.scratchBytesFor(p24.prompt_rows, st.max_attention_stride, st.visit_slots);
    const resident24 = shards_bytes + fp8_prefill_bytes + exl3_512 + scratch24 + df2_fixed;
    const budget24_16 = try cacheBudget(24 * gib, 16 * gib, null, resident24);
    try std.testing.expect(longestForRing(st.visit_slots, st.slidingRingFor(p24.prompt_rows), budget24_16, 1048576, 8, df2_lane, 0, 0) >= 100_000);
    const budget24_18 = try cacheBudget(24 * gib, 18 * gib, null, resident24);
    try std.testing.expect(longestForRing(st.visit_slots, st.slidingRingFor(p24.prompt_rows), budget24_18, 1048576, 8, df2_lane, 0, 0) >= 160_000);

    // 36 GiB Mac: keeps full prompt_rows=4096 and >= 150K context with 8 streams + DFlash2.
    const p36 = profile.Profile.resolve(true, false, 36 * gib);
    try std.testing.expectEqual(@as(u32, 4096), p36.prompt_rows);
    const scratch36 = st.scratchBytesFor(st.batch_rows, st.max_attention_stride, st.visit_slots) +
        st.scratchBytesFor(p36.prompt_rows, st.max_attention_stride, st.visit_slots);
    const resident36 = shards_bytes + fp8_prefill_bytes + exl3_4096 + scratch36 + df2_fixed;
    const budget36 = try cacheBudget(36 * gib, 27 * gib, null, resident36);
    try std.testing.expect(longestForRing(st.visit_slots, st.slidingRingFor(p36.prompt_rows), budget36, 1048576, 8, df2_lane, 0, 0) >= 150_000);

    // 96 GiB Mac: keeps prompt_rows=4096 and full 1M context window.
    const p96 = profile.Profile.resolve(true, true, 96 * gib);
    try std.testing.expectEqual(@as(u32, 4096), p96.prompt_rows);
    const budget96 = try cacheBudget(96 * gib, 72 * gib, null, resident36);
    try std.testing.expectEqual(@as(usize, 1048576), longestForRing(st.visit_slots, st.slidingRingFor(p96.prompt_rows), budget96, 1048576, 8, df2_lane, 0, 0));
}

test "Inkling native longest context accounts target, streams and shared draft scores" {
    const budget = st.cacheBytes(7) + 2 * (11 + 7 * 13) + 7 * 17;
    try std.testing.expectEqual(@as(usize, 7), longest(budget, 8, 2, 11, 13, 17));
    try std.testing.expectEqual(@as(usize, 0), longest(st.cacheBytes(1) - 1, 8, 1, 0, 0, 0));
    try std.testing.expectEqual(@as(usize, 4096), longestFor(st.visit_slots, st.cacheBytes(4096), 1 << 20, 1, 0, 0, 0));
    // A stream's bytes are within the ring's slack of its fixed bytes and a token's bytes a token, never under.
    const token = dspark.Drafter.tokenBytes();
    const fixed = dspark.Drafter.streamBytes(0) + dspark.Drafter.ring_slack * token;
    for ([_]usize{ 1, 127, 128, 129, 4096, 262144 }) |n| {
        const bound = fixed + n * token;
        try std.testing.expect(bound >= dspark.Drafter.streamBytes(n));
        try std.testing.expect(bound - dspark.Drafter.streamBytes(n) <= dspark.Drafter.ring_slack * token);
    }
    // 36 GiB of state hold the model's whole window for eight drafted streams.
    const shared = dspark.Drafter.scoreBytes(1) - dspark.Drafter.scoreBytes(0);
    try std.testing.expectEqual(@as(usize, 262144), longest(36 << 30, 262144, 8, fixed, token, shared));
}

fn startDrafted(streams: u32, with_shared: bool) !void {
    const lanes = @import("lanes");
    const be = @import("../families/inkling2/metal_exl3/backend.zig");
    const Metal = be.Metal;
    const t = std.testing;
    var metal: Metal = undefined;
    metal.options = .{ .capacity = 4096, .streams = streams, .budget = 0 };
    metal.timed = st.window_rows;
    metal.shared_timed = if (with_shared) be.shared_widths.len else 0;
    for (&metal.costs, 1..) |*cost, width| cost.* = .{ .width = @intCast(width), .ms = @floatFromInt(width) };
    if (with_shared) {
        for (be.shared_widths, 0..) |width, i| metal.shared[i] = .{ .width = @intCast(width), .ms = @floatFromInt(width) };
    }
    const m = try lanes.shared_head_cost_check.attached(metal.facts(), .{ .depth = 7, .step_ms = 1, .batched = true });
    var cfg = try lanes.Config.init(t.allocator, m, st.window_rows, st.window_rows - 1);
    defer cfg.deinit(t.allocator);
    var fake: lanes.fake.Fake = .{ .gpa = t.allocator };
    defer fake.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(t.allocator, &cfg, fake.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(t.allocator, t.io, &core, .{ .lanes = streams });
    defer host.stop();
    try host.start();
    try t.expect(cfg.family_mtp and cfg.most_drafts == 7 and !cfg.family_costs.empty());
    try t.expectEqual(streams > 1, cfg.family_streams);
    try t.expectEqual(with_shared, !cfg.shared_costs.empty());
    try t.expectEqual(streams <= 1 or with_shared, cfg.shared_heads);
    if (streams > 1 and !with_shared) {
        var unpriced = cfg;
        unpriced.shared_heads = true;
        try t.expectError(error.UnpricedSharedDrafts, unpriced.checkSharedPrices());
    }
}

test "Inkling EXL3 startup: a single admitted lane keeps its drafter" {
    try startDrafted(1, false);
}

test "Inkling EXL3 startup: four lanes with timed shared widths enable shared head drafting" {
    try startDrafted(4, true);
}

test "Inkling EXL3 startup: four lanes without shared widths fail closed and refuse forced shared heads" {
    try startDrafted(4, false);
}
