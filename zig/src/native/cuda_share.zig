//! CUDA families whose prompt store can trade its admitted copy bytes for pool pages.
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");
const kv = core.kv_pool;
const hooks = core.kv_prompts;
const Adapter = @import("prompt_pages.zig").Adapter;
const TailMode = @import("prompt_pages.zig").TailMode;
const Limits = api.prompt_radix.Limits;
const kolibri = @import("kolibri1").native;
const spark = @import("spark25").native;

const preflight = @import("cuda_share_refusal.zig");
const eligible = preflight.eligible;

pub const Choice = struct {
    limits: ?Limits = null,
    reason: ?[]const u8 = null,
    tail: TailMode = .existing, // beside `limits`: `decide` priced it, `.exact` holding `limits.pages`

    /// Explicit counts take the tail mode their admitted pages fund; `decide`'s choice keeps its own.
    pub fn tailed(c: Choice, comptime F: type, loaded: anytype, plan: ?kv.Plan, limit: ?usize) Choice {
        var t = c;
        if (c.limits == null) t.tail = TailMode.choose(F, loaded, plan, limit);
        return t;
    }

    pub fn open(c: Choice, comptime F: type, a: std.mem.Allocator, loaded: anytype, layout: ?kv.Layout, limit: ?usize) !?*Adapter {
        if (comptime !@hasDecl(F, "share_attach")) return null;
        const snaps = limit orelse return null;
        const adapter = try Adapter.openWithMode(F, a, loaded.target, layout.?.page_tokens, snaps, c.tail);
        if (c.limits) |bounds| (adapter orelse return error.PageStoreUnavailable).store.limit(bounds);
        return adapter;
    }

    pub fn text(c: Choice, a: std.mem.Allocator, cache: []const u8) ![]const u8 {
        const exact = if (c.tail == .exact) " with exact tails" else "";
        if (c.limits) |l| return std.fmt.allocPrint(a, "{s}, TF_KV_SHARE share by default{s} ({d} prefix pages, {d} states)", .{ cache, exact, l.pages, l.snaps });
        if (c.reason) |why| return std.fmt.allocPrint(a, "{s}, TF_KV_SHARE copies: {s}", .{ cache, why });
        return c.tail.text(a, cache);
    }
};

/// Explicit counts (including zero) already went through the existing stream planner.
pub fn admit(comptime F: type, loaded: anytype, o: api.Open, window: u32, paged: *?kv.Plan) !Choice {
    if (comptime F != spark and F != kolibri) return .{};
    if (!eligible(o.model_type)) return .{};
    return decide(F, loaded.target, o, try hooks.shareCount(), loaded.layout, window, paged);
}

fn decide(comptime F: type, target: *anyopaque, o: api.Open, count: ?usize, layout: ?kv.Layout, window: u32, paged: *?kv.Plan) Choice {
    if (count != null or !eligible(o.model_type)) return .{};
    if (preflight.plainConfidential(o) or o.prompt_cache_gib == 0) return .{};
    if (o.automatic_spill) return .{ .reason = "automatic SSD spill (#3619)" };
    if (o.learn_conversations) return .{ .reason = "--learn-conversations" };
    if (o.learn != null) return .{ .reason = "--learn" };
    if (o.spill != .off) return .{ .reason = "--spill-gib" };
    if (o.cache_salt_per_key) return .{ .reason = "--cache-salt-per-key" };
    if (o.confidential_keep_seconds > 0) return .{ .reason = "--confidential-keep-seconds" };
    if (o.keep == 0) return .{ .reason = "--checkpoint-slots 0" };
    const l = layout orelse return .{ .reason = "pages unavailable" };
    if (paged.* == null or l.pageBytes() == 0 or window < l.page_tokens) return .{ .reason = "pages unavailable" };
    const p = &paged.*.?;
    const pages = p.copied / l.pageBytes();
    if (pages == 0) return .{ .reason = "budget below one page" };

    const rings = statePages(F, target, l, window) orelse return .{ .reason = "no tail bound" };
    if (pages <= rings) return .{ .reason = "budget below one shared state" };

    // As in kv.split, spend up to half on states, allowing one when it and a prefix page fit.
    const cap: usize = if (o.keep) |k| @intCast(@max(0, k)) else kv.most_snaps;
    const snaps = @min(cap, kv.most_snaps, @max(1, pages / 2 / @max(1, rings)));
    if (snaps == 0) return .{ .reason = "no checkpoint slots" };
    p.pages += pages;
    p.kept = pages * l.pageBytes();
    p.copied = 0;
    const prefix = pages - snaps * rings;
    return .{ .limits = .{ .pages = prefix, .snaps = snaps }, .tail = if (comptime @hasDecl(F, "share_tail_pages")) .{ .exact = prefix } else .existing };
}

/// Pool pages a state takes past its prefix: Kolibri-1's worst-case exact tail, else Spark2.5's largest rings.
fn statePages(comptime F: type, target: *anyopaque, l: kv.Layout, window: u32) ?u64 {
    if (comptime @hasDecl(F, "share_tail_pages")) return F.share_tail_pages(target);
    const at = window - window % l.page_tokens;
    const bytes = F.snap_bytes(target, at) - at * l.token_bytes;
    return std.math.divCeil(u64, bytes, l.pageBytes()) catch unreachable;
}

const testing = std.testing;

test {
    _ = @import("cuda_kolibri_tail_test.zig");
}

test "CUDA cache default: Spark2.5 yields to automatic spill and shares where there is no disk" {
    const refusal = @import("cuda_refusal.zig");
    var o: api.Open = .{ .dir = "d", .model_type = spark.model_type, .learn = "spill", .learn_conversations = true, .spill = .evicted };
    try testing.expect(refusal.family(spark, o) == null);
    var p: ?kv.Plan = null;
    try testing.expectEqualStrings("--learn-conversations", Fixture.choose(o, null, &p).reason.?);
    o.automatic_spill = true;
    const line = try Fixture.choose(o, null, &p).text(testing.allocator, "base");
    defer testing.allocator.free(line);
    try testing.expectEqualStrings("base, TF_KV_SHARE copies: automatic SSD spill (#3619)", line);
    o = .{ .dir = "d", .model_type = spark.model_type };
    p = .{ .lanes = 1, .snaps = 0, .pages = 8, .copied = 256 };
    try testing.expect(Fixture.choose(o, null, &p).limits != null);
    o.learn = "spill";
    o.learn_conversations = true;
    o.spill = .evicted;
    o.model_type = kolibri.model_type;
    try testing.expect(refusal.family(kolibri, o) != null);
    o.spill = .off;
    try testing.expect(refusal.family(kolibri, o) != null);
}

const Fixture = struct {
    fn snap_bytes(_: *anyopaque, at: u32) u64 {
        // Two prefix bytes a token, plus a ring that rounds to three 8-byte pages.
        return 2 * at + @min(at, 17);
    }
    const layout: kv.Layout = .{ .page_tokens = 4, .token_bytes = 2, .fixed_bytes = 24, .snap_bytes = 0 };

    fn choose(o: api.Open, count: ?usize, plan: *?kv.Plan) Choice {
        var target: u8 = 0;
        return decide(Fixture, &target, o, count, layout, 32, plan);
    }
};

test "CUDA cache default: Spark2.5 and Kolibri-1 share by default, Kolibri 1.1 and the rest stay opt-in" {
    const copy = try kv.plan(Fixture.layout, .{ .room = 1024, .engine = 0, .lanes = 2, .window = 32, .engine_paged = true, .cache = 257 });
    for ([_][]const u8{ "spark2_5", "kolibri1", "kolibri1_1", "gemma4", "gemma4_unified", "glm5_next", "glm_moe_dsa", "dory", "hy_v4_flash", "qwen4_exp" }, 0..) |name, i| {
        const o: api.Open = .{ .dir = "d", .model_type = name };
        var p: ?kv.Plan = copy;
        for ([_]usize{ 0, 7 }) |count| {
            const explicit = Fixture.choose(o, count, &p);
            try testing.expectEqualDeep(copy, p.?);
            try testing.expectEqualStrings("original", try explicit.text(testing.allocator, "original"));
        }
        const c = Fixture.choose(o, null, &p);
        try testing.expectEqual(i <= 1, c.limits != null);
        if (i > 1) try testing.expectEqualDeep(copy, p.?);
    }
}

test "CUDA cache default: implicit learning falls back and names the conflicting option" {
    var p: ?kv.Plan = null;
    var o: api.Open = .{ .dir = "d", .model_type = "spark2_5", .learn = "disk" };
    for ([_][]const u8{ "--learn", "--learn-conversations" }, 0..) |flag, i| {
        o.learn_conversations = i == 1;
        const line = try Fixture.choose(o, null, &p).text(testing.allocator, "base");
        defer testing.allocator.free(line);
        try testing.expectStringStartsWith(line, "base, TF_KV_SHARE copies: ");
        try testing.expect(std.mem.endsWith(u8, line, flag));
    }
    o = .{ .dir = "d", .model_type = "spark2_5" };
    try testing.expectEqualStrings("pages unavailable", Fixture.choose(o, null, &p).reason.?);
    o.cache_salt_per_key = true;
    try testing.expectEqualStrings("--cache-salt-per-key", Fixture.choose(o, null, &p).reason.?);
    o.cache_salt_per_key = false;
    o.confidential_keep_seconds = 3;
    try testing.expectEqualStrings("--confidential-keep-seconds", Fixture.choose(o, null, &p).reason.?);
}

test "CUDA cache default: plain confidential and zero cache retain nothing, bounded retention keeps copies" {
    inline for (.{ spark, kolibri }) |F| try retainsNothing(F);
}

fn retainsNothing(comptime F: type) !void {
    const familyOpen = @import("cuda_family_memory.zig").familyOpen;
    const pool = @import("cuda_kv_pool.zig");
    const enabled: api.Open = .{ .dir = "d", .model_type = F.model_type, .prompt_cache_gib = 0.125 };
    const copy: kv.Plan = .{ .lanes = 1, .snaps = 0, .pages = 8, .copied = 256 };
    var p: ?kv.Plan = copy;
    try testing.expect(Fixture.choose(enabled, null, &p).limits != null);
    for ([_]api.Open{
        .{ .dir = "d", .model_type = F.model_type, .prompt_cache_gib = 0 },
        .{ .dir = "d", .model_type = F.model_type, .confidential = true },
        .{ .dir = "d", .model_type = F.model_type, .confidential = true, .prompt_cache_gib = 0, .keep = 3 },
        .{ .dir = "d", .model_type = F.model_type, .confidential = true, .prompt_cache_gib = 0.125, .keep = 3 },
    }) |o| {
        p = copy;
        // Even a caller presenting an already funded plan must not convert those bytes to shared pages.
        try testing.expectEqualDeep(Choice{}, Fixture.choose(o, null, &p));
        try testing.expectEqualDeep(copy, p.?);
        const opened = familyOpen(F, o);
        try testing.expectEqual(@as(?f64, 0), opened.prompt_cache_gib);
        try testing.expect(opened.keep == null);
        const plan = try kv.plan(Fixture.layout, pool.budgetOf(F, Fixture.layout, 1 << 30, opened, 32, false, true, 0, null));
        try testing.expectEqual(0, plan.copied + plan.kept);
        try testing.expectEqual(0, plan.snaps);
        try testing.expect(!@import("cuda_streams.zig").opensStore(F, true, plan.copied + plan.kept, 7));
    }
    var bounded = enabled;
    bounded.confidential = true;
    bounded.confidential_keep_seconds = 3;
    try testing.expectEqualDeep(bounded, familyOpen(F, bounded));
    const choice = Fixture.choose(bounded, null, &p);
    try testing.expect(choice.limits == null);
    try testing.expectEqualStrings("--confidential-keep-seconds", choice.reason.?);
    try testing.expectEqualDeep(copy, p.?);
}

fn fits(copy: kv.Plan, shared: kv.Plan, l: Limits) bool {
    const bytes = Fixture.layout.pageBytes();
    return shared.lanes == copy.lanes and shared.taken == copy.taken and shared.copied == 0 and
        shared.kept == (shared.pages - copy.pages) * bytes and shared.kept <= copy.copied and
        (l.pages + 3 * l.snaps) * bytes <= shared.kept;
}

test "CUDA cache default: shared states and pages fit the admitted copy budget" {
    var o: api.Open = .{ .dir = "d", .model_type = "spark2_5" };
    for ([_]u64{ 0, 7, 31, 32, 63, 64, 257, 2048 }) |cache| {
        const copy = try kv.plan(Fixture.layout, .{ .room = 1024, .engine = 0, .lanes = 2, .window = 32, .engine_paged = true, .cache = cache });
        var p: ?kv.Plan = copy;
        const c = Fixture.choose(o, null, &p);
        if (copy.copied < 32) {
            try testing.expect(c.limits == null);
            try testing.expectEqualDeep(copy, p.?);
            continue;
        }
        const l = c.limits.?;
        try testing.expect(fits(copy, p.?, l));
        try testing.expect(!fits(copy, p.?, .{ .snaps = l.snaps + 1, .pages = l.pages }));
        try testing.expectEqual(@max(1, copy.copied / 48), l.snaps);
    }
    var p: ?kv.Plan = .{ .lanes = 1, .snaps = 0, .pages = 8, .copied = 256 };
    o.keep = 0;
    try testing.expect(Fixture.choose(o, null, &p).limits == null);
    o.keep = 2;
    const line = try Fixture.choose(o, null, &p).text(testing.allocator, "base");
    defer testing.allocator.free(line);
    try testing.expectEqualStrings("base, TF_KV_SHARE share by default (26 prefix pages, 2 states)", line);
}

test "CUDA cache default: real layouts, explicit rollback and the backend learning refusal" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const env = @import("sys").env;
    const name = "TF_KV_SHARE";
    const before = if (std.c.getenv(name)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            testing.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    inline for (.{ kolibri, spark }) |F| {
        var loaded: F.Loaded = undefined;
        var target: @TypeOf(loaded.target.*) = undefined;
        var m: @TypeOf(target.m.*) = undefined;
        loaded.target = &target;
        target.m = &m;
        target.prompts = null;
        m.context = 8192;
        if (F == kolibri) {
            m.ix = null;
            m.c.v11 = false;
            m.ring = 1024;
            m.c.layers = 4;
            m.c.window = 512;
            m.c.kv_heads = 2;
            m.c.head_dim = 128;
            m.c.full = @splat(false);
            m.c.full[3] = true;
            m.c.kv_from = @splat(null);
        } else {
            m.layers = 4;
            m.geo.kv_heads = 2;
        }
        const l = m.layout();
        loaded.layout = l;
        var o: api.Open = .{ .dir = "d", .model_type = F.model_type, .prompt_cache_gib = 0.125, .lanes = 4 };
        const copies = try kv.plan(l, @import("cuda_kv_pool.zig").budgetOf(F, l, 1 << 30, o, 8192, false, true, 0, null));
        var p: ?kv.Plan = copies;
        try testing.expectEqual(0, env.setenv(name, "0", 1));
        try testing.expect(!try @import("prompt_pages.zig").wanted(F, loaded));
        try testing.expect((try admit(F, loaded, o, 8192, &p)).limits == null);
        try testing.expectEqualDeep(copies, p.?);
        try testing.expectEqual(0, env.unsetenv(name));
        const choice = try admit(F, loaded, o, 8192, &p);
        const limits = choice.limits.?;
        // Kolibri's price comes from its own tail bound, not from statePages, so a wrong price there fails here.
        const per: u64 = if (comptime F == kolibri)
            kolibri.share_tail_pages(loaded.target).?
        else
            statePages(F, loaded.target, l, 8192).?;
        if (comptime F == kolibri) try testing.expectEqual(@as(u64, 4), per);
        try testing.expectEqual(copies.copied / l.pageBytes(), limits.pages + limits.snaps * per);
        const line = try choice.text(testing.allocator, "base");
        defer testing.allocator.free(line);
        if (comptime F == kolibri) {
            try testing.expectEqualDeep(TailMode{ .exact = limits.pages }, choice.tail);
            try testing.expectStringStartsWith(line, "base, TF_KV_SHARE share by default with exact tails (");
        } else {
            try testing.expect(choice.tail == .existing);
            try testing.expectStringStartsWith(line, "base, TF_KV_SHARE share by default (");
        }
        target.pool = try kv.Pool.init(testing.allocator, p.?.pages, l.pageBytes());
        defer target.pool.?.deinit();
        {
            const adapter = (try choice.open(F, testing.allocator, loaded, l, limits.snaps)).?;
            defer adapter.close();
            try testing.expectEqualDeep(limits, adapter.store.limits);
            try testing.expectEqual(F == kolibri, adapter.store.snapshot_tails);
            try testing.expect(target.prompts != null);
        }
        try testing.expect(target.prompts == null);
        try testing.expectEqual(copies.lanes, p.?.lanes);
        try testing.expectEqual(@as(u64, 1 << 27), copies.copied);
        try testing.expect((p.?.pages - copies.pages) * l.pageBytes() <= copies.copied);
        try testing.expectEqual(0, env.setenv(name, "7", 1));
        try testing.expect(try @import("prompt_pages.zig").wanted(F, loaded));
        try testing.expectEqual(@as(?usize, 7), try @import("cuda_streams.zig").shareStore(F, true, copies.copied, null, 0));
        o.learn = "disk";
        if (comptime F == kolibri) { // its family refusal names learning, as before the default
            try testing.expect(preflight.explicitRefusal(o) == null);
            continue;
        }
        try testing.expectStringStartsWith(@import("cuda_refusal.zig").backend(o).?, "--learn ");
        o.learn_conversations = true;
        try testing.expectStringStartsWith(@import("cuda_refusal.zig").backend(o).?, "--learn-conversations ");
        for ([_][:0]const u8{ "0", "000", "", "  " }) |v| {
            try testing.expectEqual(0, env.setenv(name, v, 1));
            try testing.expect(preflight.explicitRefusal(o) == null);
        }
        try testing.expectEqual(0, env.unsetenv(name));
        try testing.expect(preflight.explicitRefusal(o) == null);
        try testing.expectEqual(0, env.setenv(name, "bad", 1));
        try testing.expectStringStartsWith(preflight.explicitRefusal(o).?, "TF_KV_SHARE");
        o.model_type = "kolibri1_1";
        try testing.expect(preflight.explicitRefusal(o) == null);
        try testing.expect(limits.snaps > 0 and limits.pages > 0);
    }
}
