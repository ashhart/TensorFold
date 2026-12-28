//! The prompt cache under CUDA rules: no fork marks unless a family opts in, and where they sit when it does.
const std = @import("std");
const api = @import("engine_api");
const cacheRules = @import("cuda_snaps.zig").cacheRules;
const warmQuiet = @import("cuda_snaps.zig").warmQuiet;
const storeRules = @import("cuda_snaps.zig").storeRules;
const warmQuietAt = @import("cuda_snaps.zig").warmQuietAt;

/// Copies that hold nothing: a store keys its states by tokens and position, all that its plans read.
const Held = struct {
    var one: u8 = 0;
    const vtable: api.prompt_cache.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop };
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 100 + at;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
        return &one;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {}
    fn drop(_: *anyopaque, _: api.prompt_cache.Saved) void {}
};

const Asked = struct { from: [3]u32 = .{ 0, 0, 0 }, marks: [3][]const u32 = undefined, kept: []u32 = &.{} };

/// Three questions of `q` tokens on one document under `F`'s rules: where each resumes, its marks, every state kept.
fn questions(comptime F: type, a: std.mem.Allocator, sys: u32, doc: u32, q: u32, rewind: bool) !Asked {
    var store = api.prompt_cache.Store.init(std.testing.allocator, .{ .ptr = &Held.one, .vtable = &Held.vtable }, cacheRules(F), 1 << 30);
    defer store.deinit();
    var asked: Asked = .{};
    for (0..3) |i| {
        const prompt = try a.alloc(u32, sys + doc + q + 2); // the question, then the template's two-token tail
        for (prompt, 0..) |*t, j| t.* = @intCast(if (j >= sys + doc and j < sys + doc + q) 1_000_000 * (i + 1) + j else j + 1);
        const p = try store.beginRewind(a, prompt, sys + doc + q, if (rewind) sys else 0, &.{}, &.{}, null, &.{});
        for (p.marks) |m| try std.testing.expect(store.keep(prompt, m, null, &.{}, &.{}));
        asked.from[i] = p.from;
        asked.marks[i] = p.marks;
    }
    asked.kept = try a.alloc(u32, store.entries.items.len);
    for (asked.kept, store.entries.items) |*at, e| at.* = e.at;
    std.mem.sort(u32, asked.kept, {}, std.sort.asc(u32));
    return asked;
}

test "snap fork: without it a family keeps the states it kept before the rule, the stable mark at the part" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Other = struct {};
    const Grid = struct {
        pub const snap_grid: u32 = 2048;
    };
    try std.testing.expect(!cacheRules(Other).fork and !cacheRules(Grid).fork);
    // A document re-sent with a new question: each pass misses and keeps only its history's mark.
    const missed = try questions(Other, a, 4, 1000, 2, false);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0 }, &missed.from);
    for (missed.marks) |m| try std.testing.expectEqualSlices(u32, &.{1006}, m);
    try std.testing.expectEqualSlices(u32, &.{ 1006, 1006, 1006 }, missed.kept);
    // Resuming the rewind state, the stable mark sits at the part, keyed with the question's first token.
    const resumed = try questions(Other, a, 300, 1000, 300, true);
    try std.testing.expectEqualSlices(u32, &.{ 0, 299, 299 }, &resumed.from);
    try std.testing.expectEqualSlices(u32, &.{ 299, 1600 }, resumed.marks[0]);
    for (resumed.marks[1..]) |m| try std.testing.expectEqualSlices(u32, &.{ 1300, 1600 }, m);
    try std.testing.expectEqualSlices(u32, &.{ 299, 1300, 1300, 1600, 1600, 1600 }, resumed.kept);
}

test "snap fork: a family that opts in keeps where the questions part, and the next question resumes there" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Fork = struct {
        pub const snap_fork = true;
    };
    const GridFork = struct {
        pub const snap_grid: u32 = 4;
        pub const snap_fork = true;
    };
    try std.testing.expect(cacheRules(Fork).fork and cacheRules(GridFork).fork);
    // A miss keeps one before the part, 3 tokens from the history's mark (under min_gap), and the next resumes it.
    const missed = try questions(Fork, a, 4, 1000, 2, false);
    try std.testing.expectEqualSlices(u32, &.{ 1003, 1006 }, missed.marks[1]);
    try std.testing.expectEqual(@as(u32, 1003), missed.from[2]);
    // Resuming the rewind state, the stable mark sits one before the part, keyed with the document alone.
    const resumed = try questions(Fork, a, 300, 1000, 300, true);
    try std.testing.expectEqualSlices(u32, &.{ 1299, 1600 }, resumed.marks[1]);
    try std.testing.expectEqual(@as(u32, 1299), resumed.from[2]);
    // A planned family keeps the fork on its grid start (16), however near the history's (20).
    const planned = try questions(GridFork, a, 4, 16, 2, false);
    try std.testing.expectEqualSlices(u32, &.{ 16, 20 }, planned.marks[1]);
    try std.testing.expectEqual(@as(u32, 16), planned.from[2]);
}

test "snap fork: Flash Next opts in so prompts parting mid-message resume at part - 1" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Flash = @import("flashnext").native;
    const rules = cacheRules(Flash);
    try std.testing.expect(rules.fork and !rules.planned and rules.lookahead == 1);
    // Without a rewind boundary, Req 2 learns the fork at part - 1 (1003) and Req 3 resumes there.
    const missed = try questions(Flash, a, 4, 1000, 2, false);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 1003 }, &missed.from);
    try std.testing.expectEqualSlices(u32, &.{ 1003, 1006 }, missed.marks[1]);
    // With a rewind boundary, Req 2 learns one clean fork at 1299 (part - 1) and Req 3 resumes there.
    const resumed = try questions(Flash, a, 300, 1000, 300, true);
    try std.testing.expectEqualSlices(u32, &.{ 0, 299, 1299 }, &resumed.from);
    try std.testing.expectEqualSlices(u32, &.{ 1299, 1600 }, resumed.marks[1]);
    try std.testing.expectEqualSlices(u32, &.{1600}, resumed.marks[2]);
    try std.testing.expectEqualSlices(u32, &.{ 299, 1299, 1600, 1600, 1600 }, resumed.kept);
}

test "CUDA warm rules: a warm end stays usable only where a family declares it, and its own wait comes through" {
    const Both = struct {
        pub const warm_quiet: u64 = 7;
        pub const warm_usable = true;
    };
    const Ends = struct {
        pub const warm_quiet: u64 = 7;
    };
    try std.testing.expectEqual(@as(u64, 7), warmQuiet(Both));
    try std.testing.expectEqual(@as(u64, 7), warmQuiet(Ends));
    try std.testing.expectEqual(@as(u64, 0), warmQuiet(struct {}));
    // A family's wait and the rule that follows it come from one declaration: a nonzero wait is a waiting family.
    inline for (@import("cuda_families.zig").registry) |F| {
        try std.testing.expectEqual(warmQuiet(F) > 0, cacheRules(F).warm == .waits);
        try std.testing.expectEqual(@hasDecl(F, "request_starts_warm_quiet") and warmQuiet(F) > 0, storeRules(F, 2, 2048).warm == .waits);
        try std.testing.expectEqual(warmQuietAt(F, 1) > 0, storeRules(F, 1, 2048).warm == .waits);
        try std.testing.expectEqual(warmQuiet(F), warmQuietAt(F, 2)); // ranks: the shared wait, as on main
    }
    try std.testing.expect(cacheRules(Both).warm_usable);
    try std.testing.expect(!cacheRules(Ends).warm_usable);
}

test "CUDA warm rules: Muse NVFP4 keeps only prompt rows at reply end" {
    const mg = @import("muse_glimmer_cuda");
    const kv = @import("cuda_kv_pool.zig");
    const a = std.testing.allocator;
    const kept: kv.Kept = .{ .snaps = 0, .copied = 2 << 30, .snap_bytes = 0, .host = true };
    const opts: api.Open = .{ .dir = "", .model_type = mg.native.model_type };
    var weights: mg.weights.Weights = .{ .gpa = a, .config = undefined };
    var engine: mg.forward.Engine = undefined;
    engine.w = &weights;
    var target: mg.backend.MuseGlimmer = undefined;
    target.engine = &engine;

    for (std.enums.values(mg.config.Quant)) |quant| {
        weights.config.quant = quant;
        var h: struct { store: ?*api.prompt_cache.Store = null } = .{};
        try @import("cuda_host_store.zig").open(&h, mg.native, a, .{ .target = &target }, opts, a, std.testing.io, {}, null, kept, kept.copied, false);
        const store = h.store.?;
        defer kv.closeStore(a, store);
        try std.testing.expect(store.rules.any_endpoint);
        try std.testing.expectEqual(quant != .modelopt_nvfp4, store.rules.allow_decoded_reply);
        try std.testing.expect(store.rules.warm == .waits and store.rules.chunk_starts);
        try std.testing.expect(store.usable(174, &.{}) and store.usable(205, &.{}));
        try std.testing.expectEqual(kept.copied, store.budget);
    }
}

test "snap hooks: a family's spare, trim and reuses reach the prompt cache, and the Qwen entries declare all three" {
    const Snaps = @import("cuda_snaps.zig").Snaps;
    const Plain = struct {
        pub const snap_bytes = Held.bytes;
        pub const snap_save = Held.save;
        pub const snap_restore = Held.restore;
        pub const snap_drop = Held.drop;
    };
    const Pooled = struct {
        pub const snap_bytes = Held.bytes;
        pub const snap_save = Held.save;
        pub const snap_restore = Held.restore;
        pub const snap_drop = Held.drop;
        pub fn snap_spare(_: *anyopaque) u64 {
            return 7;
        }
        pub fn snap_trim(_: *anyopaque, _: u64) void {}
        pub fn snap_reuses(_: *anyopaque, _: u32) bool {
            return true;
        }
    };
    const plain = Snaps(Plain, null).vtable;
    try std.testing.expect(plain.spare == null and plain.trim == null and plain.reuses == null);
    const pooled = Snaps(Pooled, null).vtable;
    try std.testing.expect(pooled.spare.? == &Pooled.snap_spare and pooled.trim.? == &Pooled.snap_trim and pooled.reuses.? == &Pooled.snap_reuses);
    var qwen: usize = 0;
    inline for (@import("cuda_families.zig").registry) |F| if (comptime std.mem.startsWith(u8, F.model_type, "qwen3_5") or std.mem.eql(u8, F.model_type, "sensenova_loop")) {
        const v = Snaps(F, null).vtable;
        try std.testing.expect(v.spare != null and v.trim != null and v.reuses != null);
        qwen += 1;
    };
    try std.testing.expectEqual(@as(usize, 3), qwen); // dense, MoE and Loop entry points
}

test "snap hooks: a family on shared pages whose states may give pages back lists them, or no prompt of it can be forked" {
    const Snaps = @import("cuda_snaps.zig").Snaps;
    const glm = @import("glm_cuda");
    var glms: usize = 0;
    inline for (@import("cuda_families.zig").registry) |F| if (comptime @hasDecl(F, "share_attach")) {
        const v = Snaps(F, null).vtable;
        try std.testing.expect(v.reclaimable == null or v.pool_pages != null); // kv_fork/forks.zig `supported`
        if (comptime F == glm.native or F == glm.native_dsa) glms += @intFromBool(v.pool_pages != null);
    };
    try std.testing.expectEqual(@as(usize, 2), glms); // Flash, and the full model on its engine
}

test "request starts: snap_cut_invariant: message starts are on by default for invariant families, opt-in for the rest" {
    const snaps = @import("cuda_snaps.zig");
    // Nemotron/LFM-style: chunk-invariant, no switch; the step is prompt_rows or a declared snap_grid.
    const Nemotron = struct {
        pub const snap_cut_invariant = true;
        pub const prompt_rows: u32 = 2048;
    };
    const Lfm = struct {
        pub const snap_cut_invariant = true;
        pub const prompt_rows: u32 = 512;
    };
    const Planned = struct {
        pub const snap_cut_invariant = true;
        pub const snap_grid: u32 = 4096;
    };
    // Qwen/GLM-style: no invariant declaration, so the old opt-in contract holds.
    const Qwen = struct {
        pub const snap_grid: u32 = 4096;
        pub const request_starts = true;
        pub const request_starts_switch = "TF_SNAPS_TEST_QWEN_STARTS";
    };
    const Glm = struct {
        pub const snap_grid: u32 = 2048;
        pub const request_starts = true;
        pub const request_min_chunk: u32 = 256;
        pub const request_starts_switch = "TF_SNAPS_TEST_GLM_STARTS";
    };
    // Invariant families: starts on with no switch, every start, cache cuts at request starts.
    try std.testing.expectEqual(@as(u32, 2048), snaps.requestStep(Nemotron));
    try std.testing.expectEqual(@as(u32, 512), snaps.requestStep(Lfm));
    try std.testing.expectEqual(@as(u32, 4096), snaps.requestStep(Planned));
    try std.testing.expectEqual(@as(u32, 1), snaps.requestMinimum(Nemotron));
    try std.testing.expect(snaps.passRules(Nemotron, 2048).chunk_starts and snaps.passRules(Planned, 4096).chunk_starts);
    // Qwen/GLM: still off without their switch, 256 apart, cache ignores request starts.
    try std.testing.expectEqual(@as(u32, 0), snaps.requestStep(Qwen));
    try std.testing.expectEqual(@as(u32, 0), snaps.requestStep(Glm));
    try std.testing.expectEqual(@as(u32, 256), snaps.requestMinimum(Qwen));
    try std.testing.expect(!snaps.passRules(Qwen, 4096).chunk_starts and !snaps.passRules(Glm, 2048).chunk_starts);
    // A store under invariant rules keeps its state at the message start the server now sends.
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var store = api.prompt_cache.Store.init(std.testing.allocator, .{ .ptr = &Held.one, .vtable = &Held.vtable }, snaps.passRules(Planned, 4096), 1 << 30);
    defer store.deinit();
    const prompt = try a.alloc(u32, 12000);
    for (prompt, 0..) |*t, j| t.* = @intCast(j + 1);
    const marks = try store.marks(a, prompt, 0, 10000, &.{}, &.{6000}, &.{});
    try std.testing.expectEqualSlices(u32, &.{6000}, marks);
}
test "GLM warm turns: one rank warms by default, ranks and shared pages only on the request-start opt-in" {
    const snaps = @import("cuda_snaps.zig");
    const env = @import("sys").env;
    const Family = struct {
        pub const snap_grid: u32 = 2048;
        pub const request_starts = true;
        pub const request_starts_switch = "TF_GLM_WARM_TEST_STARTS";
        pub const request_starts_warm_quiet: u64 = 123;
    };
    defer _ = env.unsetenv(Family.request_starts_switch);
    for ([_]?[:0]const u8{ null, "0", "1" }) |v| {
        _ = if (v) |x| env.setenv(Family.request_starts_switch, x, 1) else env.unsetenv(Family.request_starts_switch);
        const on = v != null and std.mem.eql(u8, v.?, "1");
        try std.testing.expectEqual(if (on) @as(u64, 123) else 0, snaps.warmQuiet(Family));
        try std.testing.expectEqual(if (on) @as(u32, 1) else 256, snaps.requestMinimum(Family));
        try std.testing.expectEqual(on, snaps.cacheRules(Family).warm != .off);
    }
    const Ranked = struct { // GLM's shape: its own one-rank wait beside the request-start opt-in's cross-rank one
        pub const snap_grid: u32 = 2048;
        pub const request_starts = true;
        pub const request_starts_switch = "TF_GLM_WARM_TEST_STARTS";
        pub const request_starts_warm_quiet: u64 = 123;
        pub const warm_quiet: u64 = 456;
        pub const warm_usable = true;
    };
    for ([_]?[:0]const u8{ null, "0", "1" }) |v| {
        _ = if (v) |x| env.setenv(Ranked.request_starts_switch, x, 1) else env.unsetenv(Ranked.request_starts_switch);
        const on = v != null and std.mem.eql(u8, v.?, "1");
        try std.testing.expectEqual(if (on) @as(u64, 123) else 0, snaps.warmQuiet(Ranked));
        try std.testing.expectEqual(if (on) @as(u64, 123) else 456, snaps.warmQuietAt(Ranked, 1));
        try std.testing.expectEqual(if (on) @as(u64, 123) else 0, snaps.warmQuietAt(Ranked, 2));
        const one = snaps.storeRules(Ranked, 1, 2048);
        try std.testing.expect(one.warm == .waits and one.planned and one.grid == 2048);
        try std.testing.expectEqual(!on, one.warm_usable); // the opt-in's pass keeps its ends as on main
        const two = snaps.storeRules(Ranked, 2, 2048);
        try std.testing.expect((two.warm != .off) == on and !two.warm_usable); // ranks warm only opted in
        const shared = snaps.cacheRules(Ranked); // TF_KV_SHARE's pages read these: warm only opted in, as before
        try std.testing.expect((shared.warm != .off) == on and !shared.warm_usable);
        const metal = @import("snap_rules.zig").cacheRules(Ranked);
        try std.testing.expect(metal.warm == .off and !metal.warm_usable);
    }
    const Other = struct { // Nemotron's shape: its own quiet, warm whenever a cache is kept, its cuts its own
        pub const warm_quiet: u64 = 777;
    };
    try std.testing.expectEqual(@as(u64, 777), snaps.warmQuiet(Other));
    try std.testing.expectEqual(@as(u64, 150 * std.time.ns_per_ms), snaps.warmQuiet(@import("nemotron").native));
    const glm: [:0]const u8 = "TF_GLM_REQUEST_STARTS";
    const saved = if (@import("sys").getenv(glm)) |x| try std.testing.allocator.dupeSentinel(u8, x, 0) else null;
    defer if (saved) |x| {
        _ = env.setenv(glm, x, 1);
        std.testing.allocator.free(x);
    } else {
        _ = env.unsetenv(glm);
    };
    inline for (@import("cuda.zig").registry) |F| if (comptime std.mem.eql(u8, F.model_type, "glm5_next")) {
        _ = env.unsetenv(glm); // GLM's default: one rank warms on its grid; ranks and shared pages do not
        try std.testing.expect(snaps.warmQuiet(F) == 0 and snaps.cacheRules(F).warm == .off);
        try std.testing.expect(snaps.warmQuietAt(F, 1) == 150 * std.time.ns_per_ms and snaps.warmQuietAt(F, 2) == 0);
        const one = snaps.storeRules(F, 1, F.prompt_rows);
        try std.testing.expect(one.warm == .waits and one.warm_usable and one.planned and one.grid == F.snap_grid);
        try std.testing.expect(snaps.storeRules(F, 2, F.prompt_rows).warm == .off); // no cross-rank warm pass unasked
        try std.testing.expectEqual(@as(u32, 256), snaps.requestMinimum(F));
        _ = env.setenv(glm, "1", 1);
        try std.testing.expect(snaps.warmQuiet(F) == 150 * std.time.ns_per_ms and snaps.cacheRules(F).warm == .waits);
        try std.testing.expect(snaps.storeRules(F, 2, F.prompt_rows).warm == .waits); // the opt-in's ranks, as on main
        try std.testing.expectEqual(@as(u32, 256), snaps.requestMinimum(F)); // opted in, main's spacing too
    };
}

test "Qwen prompt rows: changing reported chunk cannot change planned cache marks, interior lookup or warm usability" {
    const F = @import("qwen35").native;
    const snaps = @import("cuda_snaps.zig");
    const pc = api.prompt_cache;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try a.alloc(u32, 32768);
    for (prompt, 0..) |*value, i| value.* = @intCast(i);
    const old = snaps.passRules(F, 8192);
    const corrected = snaps.passRules(F, 4096);
    try std.testing.expect(old.planned and corrected.planned and old.grid == 4096 and old.min_prompt == 0);
    var same = corrected;
    same.chunk = old.chunk;
    try std.testing.expectEqualDeep(old, same);
    var before = pc.Store.init(a, .{ .ptr = &Held.one, .vtable = &Held.vtable }, old, 1 << 30);
    defer before.deinit();
    var after = pc.Store.init(a, .{ .ptr = &Held.one, .vtable = &Held.vtable }, corrected, 1 << 30);
    defer after.deinit();
    const named = [_]u32{ 4096, 12288, 16384, 28672 };
    for ([_][]const u32{ &.{}, &named }) |starts| {
        for ([_]u32{ 0, 4095, 4096, 15000, 32768 }) |history| {
            try std.testing.expectEqualSlices(u32, try before.marks(a, prompt, 0, history, &.{}, starts, &.{}), try after.marks(a, prompt, 0, history, &.{}, starts, &.{}));
            const left = try before.lookupUser(a, prompt, @intCast(prompt.len), history, 0, 30000, &.{}, starts, &.{});
            const right = try after.lookupUser(a, prompt, @intCast(prompt.len), history, 0, 30000, &.{}, starts, &.{});
            try std.testing.expect(left.entry == null and right.entry == null);
            try std.testing.expectEqualDeep(left.miss, right.miss);
            try std.testing.expectEqualSlices(u32, left.marks, right.marks);
        }
        for ([_]u32{ 1, 4095, 4096, 6000, 8192, 12288, 32768 }) |at|
            try std.testing.expectEqual(before.usable(at, starts), after.usable(at, starts));
    }
}

test "CUDA warm rules: Qwen3.5 uses 15ms warm with cold-cut guard; qualified opt-in enables single-rank any_endpoint" {
    const qwen = @import("qwen35");
    const snaps = @import("cuda_snaps.zig");
    inline for (.{ qwen.native, qwen.native_moe, qwen.native_loop }) |F| {
        try std.testing.expectEqual(@as(u64, 15 * std.time.ns_per_ms), snaps.warmQuiet(F));
        const one = snaps.storeRules(F, 1, F.prompt_rows);
        try std.testing.expect(one.warm == .waits and one.warm_usable and !one.any_endpoint and one.planned and one.grid == F.snap_grid);
        const two = snaps.storeRules(F, 2, F.prompt_rows);
        try std.testing.expect(two.warm == .off and !two.any_endpoint);
    }
    const Qualified = struct {
        pub const warm_quiet: u64 = 15 * std.time.ns_per_ms;
        pub const warm_usable = false;
        pub const keep_reply = true;
        pub const any_endpoint_qualified = true;
        pub const snap_grid: u32 = 4096;
        pub const prompt_rows: u32 = 4096;
    };
    const q_one = snaps.storeRules(Qualified, 1, Qualified.prompt_rows);
    try std.testing.expect(q_one.warm == .waits and !q_one.warm_usable and q_one.any_endpoint);
    const q_two = snaps.storeRules(Qualified, 2, Qualified.prompt_rows);
    try std.testing.expect(q_two.warm == .off and !q_two.any_endpoint);
}

test "CUDA warm rules: ERNIE 5.5's thinking chat past half the budget resumes each turn at the last one's history" {
    const pc = api.prompt_cache;
    const Room = struct {
        fn bytes(_: *anyopaque, at: u32) u64 {
            return at;
        }
        fn needed(_: *anyopaque, _: *const pc.Entry) bool {
            return false;
        }
        const vtable: pc.Snapshots.VTable = .{ .bytes = bytes, .save = Held.save, .restore = Held.restore, .drop = Held.drop };
    };
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const think: u32 = 50_000;
    const ernie = @import("ernie5_5_cuda").native;
    for ([_]bool{ true, false }) |prefix| { // false: no such template named, so the kept state never makes way
        var rules = storeRules(ernie, 2, ernie.prompt_rows);
        try std.testing.expect(rules.reasoning_strip_preserves_prefix);
        rules.reasoning_strip_preserves_prefix = prefix;
        // room for two states at 5,000 and 8,000, not for two past 7,000
        var store = pc.Store.init(std.testing.allocator, .{ .ptr = &Held.one, .vtable = &Room.vtable }, rules, 14_000);
        defer store.deinit();
        store.reasoning_open_token = think;
        store.reservation_guard = .{ .ctx = &Held.one, .needed = Room.needed, .exact = true };
        defer store.reservation_guard = null;
        var last: u32 = 0;
        const turns = [_]u32{ 5_000, 8_000, 8_400, 8_800, 12_400 };
        for (turns) |history| { // each turn's history, then the template's opening of the reply
            const prompt = try a.alloc(u32, history + 5);
            // every message opens alike
            for (prompt, 0..) |*x, i| x.* = if (std.mem.indexOfScalar(u32, &turns, @intCast(i)) != null) 50_001 else @intCast(i + 1);
            prompt[history + 4] = think;
            const l = try store.lookupUser(a, prompt, @intCast(prompt.len), history, 0, 0, &.{}, &.{}, &.{});
            const from: u32 = if (l.entry) |e| e.at else 0;
            if (l.entry) |e| store.resumed(e, prompt, true);
            for (l.marks) |m| _ = store.keep(prompt, m, null, &.{}, &.{});
            try std.testing.expectEqual(if (!prefix and history > 8_000) 8_000 else last, from);
            last = history;
        }
    }
}
