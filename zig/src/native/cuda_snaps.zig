//! A CUDA family's prompt cache in the native server: rules, budget and copies from the family's `snap_*` decls.
const std = @import("std");
const api = @import("engine_api");

/// Any row, the head one token on (Nemotron's); a family's snap_grid, snap_lookahead, warm_quiet, snap_fork, snap_tail.
pub fn cacheRules(comptime F: type) api.prompt_cache.Rules {
    var rules: api.prompt_cache.Rules = .{ .lookahead = 1, .min_prompt = 0 };
    if (@hasDecl(F, "snap_lookahead")) rules.lookahead = F.snap_lookahead;
    if (@hasDecl(F, "warm_quiet")) rules.warm = .waits;
    if (@hasDecl(F, "warm_usable")) rules.warm_usable = F.warm_usable;
    if (@hasDecl(F, "snap_fork")) rules.fork = F.snap_fork; // opt-in, a family at a time after its device check
    if (@hasDecl(F, "snap_tail")) rules.tail = if (@import("core").profile.lookup(F.snap_tail)) |v| std.mem.eql(u8, v, "1") else false;
    if (@hasDecl(F, "snap_intermediate")) { // a chunk-invariant family's opt-in ladder of intermediate checkpoints
        rules.intermediate = F.snap_intermediate.tokens;
        rules.intermediate_most = F.snap_intermediate.most;
    }
    if (@hasDecl(F, "snap_grid")) {
        rules.planned = true;
        rules.grid = F.snap_grid;
    }
    return rules;
}

/// The family's own wait before a warm pass's first chunk (0: it declares none).
pub fn warmQuiet(comptime F: type) u64 {
    return if (@hasDecl(F, "warm_quiet")) F.warm_quiet else 0;
}

/// Native CUDA families own their grid; a loaded `snap_grid` (the prefill step) keeps states on chunk starts only.
pub fn passRules(comptime F: type, prompt_rows: u32, snap_grid: u32) api.prompt_cache.Rules {
    var rules = cacheRules(F);
    rules.chunk = prompt_rows;
    if (@hasDecl(F, "snap_repeat_min")) rules.repeat_min = if (std.c.getenv("TF_FLASHNEXT_REPEAT_CACHE")) |v| (if (std.mem.eql(u8, std.mem.span(v), "0")) 0 else F.snap_repeat_min) else F.snap_repeat_min;
    // Opt-in until a served A/B shows the extra marks pay: TF_PROMPT_INTERMEDIATE=1 enables the family's ladder.
    if (rules.intermediate > 0 and !(@import("sys").environment.read(bool, "TF_PROMPT_INTERMEDIATE", false) catch false)) rules.intermediate = 0;
    // A chunk-invariant family resumes at every request start, so its cache cuts there too; others keep it off.
    if (!snapInvariant(F)) rules.chunk_starts = false;
    if (snap_grid > 0) {
        rules.chunk_starts = false;
        rules.planned = true;
        rules.grid = snap_grid;
    }
    return rules;
}

// A chunk-invariant family's rows do not depend on where a pass cuts, so it keeps message starts by default.
fn snapInvariant(comptime F: type) bool {
    return @hasDecl(F, "snap_cut_invariant") and F.snap_cut_invariant;
}

/// Request-start spacing: invariant families use their grid; other families retain their opt-in switch.
pub fn requestStep(comptime F: type) u32 {
    if (snapInvariant(F)) return if (@hasDecl(F, "snap_grid")) F.snap_grid else F.prompt_rows;
    if (!@hasDecl(F, "request_starts_switch")) return 0; // each family names its own opt-in, so it turns on alone
    return requestStepFor(F, @import("profile").lookup(F.request_starts_switch));
}

/// An invariant family keeps every message start (1); an opted-in family keeps each or its `request_min_chunk` apart.
pub fn requestMinimum(comptime F: type) u32 {
    if (snapInvariant(F)) return 1;
    if (requestStep(F) == 0) return 256;
    return if (@hasDecl(F, "request_min_chunk")) F.request_min_chunk else 1;
}

/// Only exact 1 turns message starts on; the family's `request_starts_default_on` cannot.
pub fn requestStepFor(comptime F: type, value: ?[]const u8) u32 {
    if (value) |v| {
        if (!std.mem.eql(u8, v, "1")) return 0;
    } else if (!@hasDecl(F, "request_starts_default_on") or !F.request_starts_default_on) return 0;
    return if (@hasDecl(F, "request_starts") and F.request_starts) F.snap_grid else 0;
}

/// The grid a loaded family declares (0: any row).
pub fn loadedGrid(loaded: anytype) u32 {
    return if (@hasField(@TypeOf(loaded), "snap_grid")) loaded.snap_grid else 0;
}

/// The cache's bytes less what the family sets aside for its states (`snap_ready`, as Nemotron's spare buffers).
pub fn cacheBudget(comptime F: type, target: anytype, cache: u64) !u64 {
    return if (@hasDecl(F, "snap_ready")) cache - try F.snap_ready(target, cache) else cache;
}

/// The family's `snap_*` copies and `image`, its disk rows (null: none); a container-level value, so the pointer holds.
pub fn Snaps(comptime F: type, comptime image: ?*const api.prompt_cache.rows.Image) type {
    return struct {
        pub const vtable: api.prompt_cache.Snapshots.VTable = .{
            .bytes = F.snap_bytes,
            .save = F.snap_save,
            .restore = F.snap_restore,
            .drop = F.snap_drop,
            .rows = image,
            .charged = if (@hasDecl(F, "snap_charged")) F.snap_charged else null,
            .spare = if (@hasDecl(F, "snap_spare")) F.snap_spare else null,
            .trim = if (@hasDecl(F, "snap_trim")) F.snap_trim else null,
            .reuses = if (@hasDecl(F, "snap_reuses")) F.snap_reuses else null,
        };
    };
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
        try std.testing.expect(cacheRules(Tail).tail == on and passRules(Tail, 2048, 0).tail == on);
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

test "a family that names its prefill step keeps marks on chunk starts, so a resumed pass cuts as a fresh one" {
    const Exl3 = struct {};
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
    const prompt = try arena.allocator().alloc(u32, 12780);
    for (prompt, 0..) |*t, i| t.* = @intCast(i);
    const vtable: api.prompt_cache.Snapshots.VTable = .{ .bytes = Stub.bytes, .save = Stub.save, .restore = Stub.restore, .drop = Stub.drop };
    const copies: api.prompt_cache.Snapshots = .{ .ptr = &unused, .vtable = &vtable };
    // any row: the history mark cuts the cold pass's last chunk to 7 rows, a different kernel path than the fresh pass
    var any = api.prompt_cache.Store.init(std.testing.allocator, copies, passRules(Exl3, 4096, 0), 1 << 30);
    defer any.deinit();
    const loose = try any.marks(arena.allocator(), prompt, 0, 12773, &.{}, &.{}, &.{});
    try std.testing.expect(std.mem.indexOfScalar(u32, loose, 12773) != null);
    var grid = api.prompt_cache.Store.init(std.testing.allocator, copies, passRules(Exl3, 4096, 4096), 1 << 30);
    defer grid.deinit();
    const exact = try grid.marks(arena.allocator(), prompt, 0, 12773, &.{}, &.{}, &.{});
    try std.testing.expect(std.mem.indexOfScalar(u32, exact, 12288) != null);
    for (exact) |m| try std.testing.expectEqual(@as(u32, 0), m % 4096);
}
