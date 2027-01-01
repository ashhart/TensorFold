//! A CUDA family's prompt cache in the native server: rules, budget and copies from the family's `snap_*` decls.
const std = @import("std");
const api = @import("engine_api");

/// Rules and copies from the family's decls, which Metal's TF_KV_SHARE store reads too (snap_rules.zig).
const snap_rules = @import("snap_rules.zig");
pub const Snaps = snap_rules.Snaps;

/// Any row, the head one token on (Nemotron's); respects `request_starts_warm_quiet` when opted in.
pub fn cacheRules(comptime F: type) api.prompt_cache.Rules {
    var rules = snap_rules.cacheRules(F);
    if (warmQuiet(F) > 0) rules.warm = .waits;
    return rules;
}

/// The family's own wait before a warm pass's first chunk (0: none); `request_starts_warm_quiet` only when opted in.
pub fn warmQuiet(comptime F: type) u64 {
    if (@hasDecl(F, "request_starts_warm_quiet")) return if (requestStep(F) > 0) F.request_starts_warm_quiet else 0;
    return if (@hasDecl(F, "warm_quiet")) F.warm_quiet else 0;
}

/// Native CUDA families own their grid, independently of the server's template chunk starts.
pub fn passRules(comptime F: type, prompt_rows: u32) api.prompt_cache.Rules {
    return passRulesFor(F, prompt_rows, false);
}

/// Resolve the family's planner, keeping an explicitly required checkpoint ladder enabled.
pub fn passRulesFor(comptime F: type, prompt_rows: u32, force_intermediate: bool) api.prompt_cache.Rules {
    var rules = cacheRules(F);
    rules.chunk = prompt_rows;
    if (@hasDecl(F, "snap_repeat_min")) rules.repeat_min = if (std.c.getenv("TF_FLASHNEXT_REPEAT_CACHE")) |v| (if (std.mem.eql(u8, std.mem.span(v), "0")) 0 else F.snap_repeat_min) else F.snap_repeat_min;
    // Opt-in until a served A/B shows the extra marks pay: TF_PROMPT_INTERMEDIATE=1 enables the family's ladder.
    if (rules.intermediate > 0 and !force_intermediate and !(@import("sys").environment.read(bool, "TF_PROMPT_INTERMEDIATE", false) catch false)) rules.intermediate = 0;
    // A chunk-invariant family resumes at every request start, so its cache cuts there too; others keep it off.
    if (!snapInvariant(F)) rules.chunk_starts = false;
    return rules;
}

/// The wait a server at `tp` ranks gets: on one rank, a family whose request-start opt-in is off warms on `warm_quiet`.
pub fn warmQuietAt(comptime F: type, tp: u32) u64 {
    const shared = warmQuiet(F);
    if (tp != 1 or shared > 0 or !@hasDecl(F, "warm_quiet")) return shared;
    return F.warm_quiet;
}

/// Final native-store rules: only a family's opt-in cross-rank request-start implementation warms across TP.
pub fn storeRules(comptime F: type, tp: u32, prompt_rows: u32) api.prompt_cache.Rules {
    return storeRulesFor(F, tp, prompt_rows, false);
}

/// Final native-store rules with a family-required intermediate ladder retained despite the global opt-in.
pub fn storeRulesFor(comptime F: type, tp: u32, prompt_rows: u32, force_intermediate: bool) api.prompt_cache.Rules {
    var rules = passRulesFor(F, prompt_rows, force_intermediate);
    if (tp != 1 and !@hasDecl(F, "request_starts_warm_quiet")) rules.warm = .off;
    if (tp != 1) rules.any_endpoint = false;
    if (warmQuietAt(F, tp) != warmQuiet(F)) { // one rank's own warm pass, on the family's grid
        rules.warm = .waits;
        if (@hasDecl(F, "warm_usable")) rules.warm_usable = F.warm_usable;
    }
    return rules;
}

const snapInvariant = snap_rules.snapInvariant;
pub const requestStep = snap_rules.requestStep;
pub const requestStepFor = snap_rules.requestStepFor;

pub fn suffixAnchor(comptime F: type, store: ?*const api.prompt_cache.Store) bool {
    if (!@hasDecl(F, "raw_tail_switch") or requestStep(F) == 0) return false;
    const s = store orelse return false;
    if (!s.rules.planned or !s.rules.tail or s.disk != null or s.confidential_keep) return false;
    const raw = @import("profile").lookup("TF_QWEN35_CUDA_ANCHOR") orelse return false;
    return std.mem.eql(u8, raw, "1");
}

/// An invariant family keeps every message start (1); an opted-in family keeps each or its `request_min_chunk` apart.
pub fn requestMinimum(comptime F: type) u32 {
    if (snapInvariant(F)) return 1;
    if (requestStep(F) == 0) return 256;
    return if (@hasDecl(F, "request_min_chunk")) F.request_min_chunk else 1;
}

/// The cache's bytes less what the family sets aside for its states (`snap_ready`, as Nemotron's spare buffers).
pub fn cacheBudget(comptime F: type, target: anytype, cache: u64) !u64 {
    return if (@hasDecl(F, "snap_ready")) cache - try F.snap_ready(target, cache) else cache;
}

test "a family with snap_grid keeps on its chunk starts, any other at any row as Nemotron does" {
    const Glm = struct {
        pub const snap_grid: u32 = 2048;
    };
    const Other = struct {};
    const Warm = struct {
        pub const warm_quiet: u64 = 1;
    };
    const Headless = struct {
        pub const snap_lookahead: u32 = 0;
    };
    const Ladder = struct {
        pub const snap_intermediate = .{ .tokens = 8192, .most = 4 };
    };
    try std.testing.expectEqual(@as(u32, 0), cacheRules(Headless).lookahead);
    const any = cacheRules(Other);
    try std.testing.expect(!any.planned and any.min_prompt == 0 and any.lookahead == 1 and any.warm == .off);
    try std.testing.expect(cacheRules(Warm).warm == .waits and cacheRules(Glm).warm == .off);
    try std.testing.expect(!any.planned and any.intermediate == 0);
    try std.testing.expectEqual(@as(u32, 8192), cacheRules(Ladder).intermediate);
    try std.testing.expectEqual(@as(u8, 4), cacheRules(Ladder).intermediate_most);
    const Stub = struct {
        fn bytes(_: *anyopaque, _: u32) u64 {
            return 0;
        }
        fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
            return error.Unused;
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {}
        fn drop(_: *anyopaque, _: api.prompt_cache.Saved) void {}
    };
    var unused: u8 = 0;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const prompt = try arena.allocator().alloc(u32, 3547);
    for (prompt, 0..) |*t, i| t.* = @intCast(i);
    const vtable: api.prompt_cache.Snapshots.VTable = .{
        .bytes = Stub.bytes,
        .save = Stub.save,
        .restore = Stub.restore,
        .drop = Stub.drop,
    };
    const copies: api.prompt_cache.Snapshots = .{ .ptr = &unused, .vtable = &vtable };
    var rules = cacheRules(Glm);
    rules.tail = true; // the family's setting on
    var store = api.prompt_cache.Store.init(std.testing.allocator, copies, rules, 1 << 30);
    defer store.deinit();
    const marks = try store.marks(arena.allocator(), prompt, 0, 3540, &.{}, &.{}, &.{});
    try std.testing.expectEqualSlices(u32, &[_]u32{2048}, marks);
    // a raw prompt names no history: its tail keeps the same chunk start
    try std.testing.expectEqualSlices(u32, &[_]u32{2048}, try store.marks(arena.allocator(), prompt, 0, 0, &.{}, &.{}, &.{}));
    // snap_tail names the setting that turns the tail on at 1 (GLM refuses values but 0 and 1 at startup)
    const env = @import("sys").env;
    const Tail = struct {
        pub const snap_tail = "TF_SNAPS_TEST_TAIL";
    };
    defer _ = env.unsetenv(Tail.snap_tail);
    for ([_]?[:0]const u8{ null, "", "0", "2", "1" }) |v| {
        _ = if (v) |s| env.setenv(Tail.snap_tail, s, 1) else env.unsetenv(Tail.snap_tail);
        const on = v != null and std.mem.eql(u8, v.?, "1");
        try std.testing.expect(cacheRules(Tail).tail == on and passRules(Tail, 2048).tail == on);
    }
    try std.testing.expect(!cacheRules(Other).tail);
}

test "the ladder stays off unless TF_PROMPT_INTERMEDIATE is set" {
    const env = @import("sys").env;
    const Ladder = struct {
        pub const snap_intermediate = .{ .tokens = 8192, .most = 4 };
    };
    _ = env.unsetenv("TF_PROMPT_INTERMEDIATE");
    try std.testing.expectEqual(@as(u32, 0), passRules(Ladder, 512).intermediate);
    _ = env.setenv("TF_PROMPT_INTERMEDIATE", "0", 1);
    defer _ = env.unsetenv("TF_PROMPT_INTERMEDIATE");
    try std.testing.expectEqual(@as(u32, 0), passRules(Ladder, 512).intermediate);
    _ = env.setenv("TF_PROMPT_INTERMEDIATE", "1", 1);
    try std.testing.expectEqual(@as(u32, 8192), passRules(Ladder, 512).intermediate);
    _ = env.unsetenv("TF_PROMPT_INTERMEDIATE");
    try std.testing.expectEqual(@as(u32, 0), storeRules(Ladder, 1, 512).intermediate);
    try std.testing.expectEqual(@as(u32, 8192), passRulesFor(Ladder, 512, true).intermediate);
    try std.testing.expectEqual(@as(u32, 8192), storeRulesFor(Ladder, 1, 512, true).intermediate);
}

test {
    _ = @import("cuda_snaps_test.zig");
}

test "only a family whose passes cut at request starts asks the server for them" {
    const Grid = struct {
        pub const snap_grid: u32 = 2048;
    };
    const Glm = struct {
        pub const snap_grid: u32 = 2048;
        pub const request_starts = true;
    };
    const Qwen = struct {
        pub const snap_grid: u32 = 4096;
        pub const request_starts = true;
    };
    try std.testing.expectEqual(@as(u32, 0), requestStepFor(Grid, "1"));
    try std.testing.expectEqual(@as(u32, 0), requestStepFor(struct {}, "1"));
    try std.testing.expectEqual(@as(u32, 2048), requestStepFor(Glm, "1"));
    try std.testing.expectEqual(@as(u32, 4096), requestStepFor(Qwen, "1"));
}

test "request starts: one family's switch turns only that family on; Qwen starts are default-on, opt-in families stay off when unset" {
    const sys = @import("sys");
    const profile = @import("profile");
    const Other = struct {
        pub const snap_grid: u32 = 2048;
        pub const request_starts = true;
        pub const request_starts_switch = "TF_SNAPS_TEST_REQUEST_STARTS";
    };
    const Unnamed = struct {
        pub const snap_grid: u32 = 2048;
        pub const request_starts = true;
    };
    const names = [_][:0]const u8{ "TF_QWEN_REQUEST_STARTS", "TF_GLM_REQUEST_STARTS", Other.request_starts_switch };
    var saved: [names.len]?[:0]u8 = @splat(null);
    for (names, &saved) |n, *s| if (sys.getenv(n)) |v| {
        s.* = try std.testing.allocator.dupeSentinel(u8, v, 0);
    };
    defer for (names, saved) |n, s| if (s) |old| {
        _ = sys.env.setenv(n, old, 1);
        std.testing.allocator.free(old);
    } else {
        _ = sys.env.unsetenv(n);
    };
    // not cuda.zig: that file also pulls cuda_disk.zig, which the CUDA runner owns as a module
    const registry = @import("cuda_families.zig").registry;
    var named = [_]usize{ 0, 0 }; // registry entry points naming Qwen's switch, GLM's
    inline for (registry) |F| if (@hasDecl(F, "request_starts_switch")) {
        const glm = std.mem.eql(u8, F.request_starts_switch, names[1]);
        try std.testing.expect(std.mem.startsWith(u8, F.model_type, if (glm) "glm5_next" else "qwen3_5") or
            (!glm and std.mem.eql(u8, F.model_type, "sensenova_loop")));
        try std.testing.expect(glm or std.mem.eql(u8, F.request_starts_switch, names[0]));
        const id = profile.registered(F.request_starts_switch) orelse return error.UnreviewedSwitch;
        try std.testing.expect(profile.entry(id).applies(F.model_type, "cuda"));
        named[@intFromBool(glm)] += 1;
    };
    try std.testing.expectEqual([_]usize{ 3, 1 }, named);
    for (0..names.len + 1) |on| { // on == names.len: every switch unset
        for (names, 0..) |n, i| try std.testing.expectEqual(@as(c_int, 0), if (i == on) sys.env.setenv(n, "1", 1) else sys.env.unsetenv(n));
        inline for (registry ++ .{ Other, Unnamed }) |F| {
            const switched = @hasDecl(F, "request_starts_switch");
            const opted = switched and on < names.len and std.mem.eql(u8, F.request_starts_switch, names[on]);
            const default_on = switched and @hasDecl(F, "request_starts_default_on") and F.request_starts_default_on;
            const invariant = @hasDecl(F, "snap_cut_invariant") and F.snap_cut_invariant;
            const on_now = opted or default_on or invariant; // unset arms leave default-on and invariant families on
            const grid: u32 = if (@hasDecl(F, "snap_grid")) F.snap_grid else if (@hasDecl(F, "prompt_rows")) F.prompt_rows else 0;
            try std.testing.expect(!switched or grid > 0);
            try std.testing.expectEqual(if (on_now) grid else 0, requestStep(F));
            const glm = on_now and switched and std.mem.eql(u8, F.request_starts_switch, names[1]); // GLM keeps 256 apart, as measured; Qwen and the test family keep every start
            try std.testing.expectEqual(@as(u32, if (on_now and !glm) 1 else 256), requestMinimum(F));
        }
    }
}

test "request starts: snap_cut_invariant: a chunk-invariant family keeps every message start by default" {
    const Nemotron = struct { // unplanned: uses its pass size as the step
        pub const snap_cut_invariant = true;
        pub const prompt_rows: u32 = 2048;
    };
    const Lfm = struct {
        pub const snap_cut_invariant = true;
        pub const prompt_rows: u32 = 512;
    };
    const WithGrid = struct { // a declared snap_grid wins over prompt_rows
        pub const snap_cut_invariant = true;
        pub const snap_grid: u32 = 4096;
        pub const prompt_rows: u32 = 2048;
        pub const request_min_chunk: u32 = 256; // ignored: an invariant family keeps every start
    };
    // No switch and no environment: starts are on, on the family's own grid.
    try std.testing.expectEqual(@as(u32, 2048), requestStep(Nemotron));
    try std.testing.expectEqual(@as(u32, 512), requestStep(Lfm));
    try std.testing.expectEqual(@as(u32, 4096), requestStep(WithGrid));
    try std.testing.expectEqual(@as(u32, 1), requestMinimum(Nemotron));
    try std.testing.expectEqual(@as(u32, 1), requestMinimum(WithGrid));
    // The cache must cut at the same starts the server now sends.
    try std.testing.expect(passRules(Nemotron, 2048).chunk_starts);
    try std.testing.expect(passRules(WithGrid, 4096).chunk_starts);
}

test "request starts: snap_cut_invariant: a switch cannot opt an invariant family out, nor cache rules alter its starts" {
    const sys = @import("sys");
    const Invariant = struct {
        pub const snap_cut_invariant = true;
        pub const prompt_rows: u32 = 1024;
        pub const request_starts_switch = "TF_SNAPS_TEST_INVARIANT";
        pub const request_starts = false; // the opt-in field is irrelevant on the invariant path
    };
    const before = cacheRules(Invariant);
    for ([_]?[:0]const u8{ null, "0", "1", "2" }) |v| {
        _ = if (v) |s| sys.env.setenv(Invariant.request_starts_switch, s, 1) else sys.env.unsetenv(Invariant.request_starts_switch);
        try std.testing.expectEqual(@as(u32, 1024), requestStep(Invariant));
        try std.testing.expectEqual(@as(u32, 1), requestMinimum(Invariant));
    }
    _ = sys.env.unsetenv(Invariant.request_starts_switch);
    try std.testing.expectEqualDeep(before, cacheRules(Invariant));
}

test "request starts: unset keeps CUDA's main prefill contract (starts default-on), explicit 0 turns them off" {
    const Qwen = struct {
        pub const snap_grid: u32 = 4096;
        pub const request_starts = true;
        pub const request_starts_default_on = true;
    };
    try std.testing.expectEqual(@as(u32, 4096), requestStepFor(Qwen, null));
    try std.testing.expectEqual(@as(u32, 0), requestStepFor(Qwen, "0"));
}

test "request starts: opt in is explicit, eligible and independent of cache rules" {
    const Qwen = struct {
        pub const snap_grid: u32 = 4096;
        pub const request_starts = true;
        pub const request_starts_default_on = true;
    };
    const Disabled = struct {
        pub const snap_grid: u32 = 4096;
        pub const request_starts = false;
    };
    try std.testing.expectEqual(@as(u32, 4096), requestStepFor(Qwen, null)); // Qwen starts are default-on
    for ([_]?[]const u8{ "", "0", "off", "on", "true", "2" }) |v| {
        try std.testing.expectEqual(@as(u32, 0), requestStepFor(Qwen, v)); // explicit non-1 turns them off
    }
    try std.testing.expectEqual(@as(u32, 4096), requestStepFor(Qwen, "1"));
    try std.testing.expectEqual(@as(u32, 0), requestStepFor(Disabled, "1"));
    const before = cacheRules(Qwen);
    _ = requestStepFor(Qwen, "1");
    try std.testing.expectEqualDeep(before, cacheRules(Qwen));
    try std.testing.expectEqual(@import("profile").Class.arithmetic, @import("profile").entry(.TF_QWEN_REQUEST_STARTS).class);
}

test "request starts: a suffix anchor needs a planned in-memory Qwen tail" {
    const Family = struct {
        pub const raw_tail_switch = "TF_QWEN35_CUDA_TAIL";
        pub const snap_grid = 4096;
        pub const snap_cut_invariant = true;
    };
    const env = @import("sys").env;
    const key = "TF_QWEN35_CUDA_ANCHOR";
    const t = std.testing;
    const previous = if (std.c.getenv(key)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (previous) |old| {
        _ = env.setenv(key, old, 1);
        t.allocator.free(old);
    } else {
        _ = env.unsetenv(key);
    };
    var store: api.prompt_cache.Store = undefined;
    store.rules = .{ .planned = true, .grid = 4096, .tail = true };
    store.disk = null;
    store.confidential_keep = false;
    try t.expectEqual(0, env.unsetenv(key));
    try t.expect(!suffixAnchor(Family, &store));
    try t.expectEqual(0, env.setenv(key, "1", 1));
    try t.expect(suffixAnchor(Family, &store));
    try t.expect(!suffixAnchor(Family, null));
    try t.expect(!suffixAnchor(struct {}, &store));
    store.confidential_keep = true;
    try t.expect(!suffixAnchor(Family, &store));
    store.confidential_keep = false;
    store.rules.tail = false;
    try t.expect(!suffixAnchor(Family, &store));
    try t.expectEqual(@import("profile").Class.arithmetic, @import("profile").entry(.TF_QWEN35_CUDA_ANCHOR).class);
}
