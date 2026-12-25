//! XPU family facts through the lane-host API, with inert objects and no Level Zero calls.
const check = @import("draft_sources_check.zig").check;
const present = @import("draft_sources_check.zig").present;

comptime {
    _ = @import("xpu_flashnext.zig"); // its "flashnext drafter refusal:" test opens the POSIX loader: own step, not Windows
    _ = @import("xpu_sampled_topk_test.zig"); // and so do these
    _ = @import("xpu_dflash2_test.zig"); // its tests run under this file's "draft sources:" filter
    _ = @import("xpu_dflash2_depth_test.zig"); // the core depth sweep on the XPU adapter
    _ = @import("xpu_lane_logrows_test.zig");
    _ = @import("xpu_logrow.zig"); // the logprob row's own test
    _ = @import("xpu_dflash2_lone_test.zig");
    _ = @import("xpu_nem.zig"); // the MTP stream-admission host tests
    _ = @import("xpu_verify_sink_test.zig");
    _ = @import("xpu_inkling2_host.zig"); // its "inkling2 host:" test
}

test "draft sources: XPU Qwen27 copies and actual DFlash2 attachment" {
    var b: @import("xpu_lanes.zig").Lanes = undefined;
    b.drafter = null;
    b.block = 8;
    b.timed = 0;
    b.slots = 4;
    try check(b.facts(), null, true, false);
    b.drafter = present(@TypeOf(b.drafter.?));
    try check(b.facts(), .{ .kind = "DFlash2", .name = "example/draft" }, true, false);
    _ = &@TypeOf(b).backend; // the lane backend's operations compile on hosts without Level Zero
}

test "draft sources: XPU Qwen27 declares logprobs for the lanes, the lone driver and the wrapped drafter" {
    const std = @import("std");
    const native = @import("xpu.zig");
    const info = native.laneInfo(2, 4096, null);
    try std.testing.expect(info.logprobs and info.structures);
    try std.testing.expect(!info.prompt_logprobs); // prompt logprobs stay refused
    var b: @import("xpu_lanes.zig").Lanes = undefined;
    try std.testing.expect(native.loneDriver(&b).logprobs and native.loneDriver(&b).sampled);
    try std.testing.expect(b.backend().vtable.first_row != null);
    var w = try native.wrapDrafter(std.testing.allocator, b.backend(), .{ .ptr = &b, .vtable = undefined });
    defer w.deinit();
    try std.testing.expect(w.backend().vtable.first_row != null); // a drafted request keeps its first token's row
}

test "draft sources: XPU Nemotron follows the checkpoint head, with no copy window when absent" {
    const n = @import("nemotron_xpu");
    var e: n.Engine = undefined;
    var b: @import("xpu_lane.zig").Xpu(@import("xpu_nemotron.zig")) = undefined;
    b.e = &e;
    b.streams = 4;
    b.costs = @splat(.{ .width = 1, .ms = 0 });
    b.mtp_ms = 0;
    e.head = null;
    try check(b.facts(), null, false, false);
    e.head = present(@TypeOf(e.head.?));
    try check(b.facts(), null, true, true);
}

test "draft sources: XPU MTP sequence pricing covers newSeq's complete allocation list" {
    const std = @import("std");
    const n = @import("nemotron_xpu");
    var e: n.Engine = undefined;
    e.cfg = undefined;
    e.cfg.conv_kernel = 4;
    e.cfg.mamba_num_heads = 2;
    e.cfg.mamba_head_dim = 3;
    e.cfg.ssm_state_size = 5;
    e.cfg.n_groups = 7;
    e.cfg.num_key_value_heads = 11;
    e.cfg.head_dim = 13;
    e.cfg.hidden_size = 17;
    e.m = undefined;
    e.m.cap = 19;
    e.own = undefined;
    var cstate: [2]@import("xpu").rt.Buffer = undefined;
    var kc: [3]@import("xpu").rt.Buffer = undefined;
    e.own.cstate = &cstate;
    e.own.kc = &kc;
    const head: n.mtp.Mtp = undefined;
    e.head = head;

    const c = e.cfg;
    const conv = @as(u64, c.conv_kernel - 1) * c.convDim() * 2;
    const ssm = @as(u64, c.mamba_num_heads) * c.mamba_head_dim * c.ssm_state_size * 4;
    const kv = @as(u64, e.m.cap) * c.num_key_value_heads * c.head_dim * 2;
    const rows: u64 = n.win.max_rows;
    const mamba = 2 * conv + 2 * ssm + rows * (@as(u64, c.projDim()) + c.convDim()) * 2;
    const complete = cstate.len * mamba + 2 * kc.len * kv + 2 * kv + (rows + 1) * @as(u64, c.hidden_size) * 2;
    try std.testing.expectEqual(complete, e.sequenceBytes());
    e.head = null;
    try std.testing.expectEqual(complete - 2 * kv - (rows + 1) * @as(u64, c.hidden_size) * 2, e.sequenceBytes());
}

test "slide admission: XPU refuses every family before device access" {
    const native = @import("xpu.zig");
    for (native.families) |f| try @import("slide_open_test.zig").check(native.open, "XPU", &.{f.model_type});
    try @import("slide_open_test.zig").check(@import("xpu_nem.zig").open, "XPU", &.{ "nemotron_h", "gemma4" });
}

test "capability audit: XPU unknown-model refusal names every listed family" {
    const std = @import("std");
    const native = @import("xpu.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    try std.testing.expect(try native.open(a, std.testing.allocator, std.testing.io, .{ .dir = "does-not-exist", .model_type = "unknown-test-model" }, &problem) == null);
    try std.testing.expect(std.mem.indexOf(u8, problem, "unknown-test-model") != null);
    for (native.families) |f| try std.testing.expect(std.mem.indexOf(u8, problem, f.model_type) != null);
    if (@import("xpu_engine_options").gemma4) {
        try std.testing.expect(std.mem.indexOf(u8, problem, "Gemma 4 E4B (gemma4, MLX 4/64)") != null);
    } else {
        try std.testing.expect(std.mem.indexOf(u8, problem, "Gemma 4 E4B need DPAS") != null);
        try std.testing.expect(std.mem.indexOf(u8, problem, "(gemma4,") == null);
    }
}

test "lfm3 refusal: the XPU open refuses the ModelOpt NVFP4 export by name, before the driver or any weight" {
    const std = @import("std");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg = @import("lfm3_xpu");
    // config.json alone and no Level Zero here: an open that went on would fail at the driver with another problem
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg.fixtures.nvfp4 });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";
    const o: @import("engine_api").Open = .{ .dir = dir, .model_type = "lfm3", .context = 4096 };
    try std.testing.expect((try @import("xpu.zig").open(a, std.testing.allocator, io, o, &problem)) == null);
    try std.testing.expectEqualStrings(cfg.config.servedProblem(error.Lfm3ModeloptNvfp4NotOnXpu).?, problem);
    // the MLX export goes on to the driver: the refusal is the scheme's alone
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg.fixtures.text });
    try std.testing.expect((try @import("xpu.zig").open(a, std.testing.allocator, io, o, &problem)) == null);
    try std.testing.expect(!std.mem.eql(u8, cfg.config.servedProblem(error.Lfm3ModeloptNvfp4NotOnXpu).?, problem));
}

test "lfm3 refusal: the XPU open refuses the block FP8 export by name, before the driver or any weight" {
    const std = @import("std");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg = @import("lfm3_xpu");
    // config.json alone and no Level Zero here: an open that went on would fail at the driver with another problem
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg.fixtures.fp8 });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";
    const o: @import("engine_api").Open = .{ .dir = dir, .model_type = "lfm3", .context = 4096 };
    try std.testing.expect((try @import("xpu.zig").open(a, std.testing.allocator, io, o, &problem)) == null);
    try std.testing.expectEqualStrings(cfg.config.servedProblem(error.Lfm3Fp8BlockNotOnXpu).?, problem);
}

test "inkling2 refusal: a build without the engine refuses Inkling 2 Mini by name, before the driver or any weight" {
    const std = @import("std");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg = @import("inkling2_xpu");
    // config.json alone and no Level Zero here: an open that went on would fail at the driver with another problem
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg.fixtures.mini });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";
    const o: @import("engine_api").Open = .{ .dir = dir, .model_type = cfg.model_type, .context = 4096 };
    try std.testing.expect((try @import("xpu.zig").open(a, std.testing.allocator, io, o, &problem)) == null);
    try std.testing.expectEqualStrings(try cfg.refusal(a, cfg.fixtures.mini), problem);
    try std.testing.expect(std.mem.indexOf(u8, problem, "has no Inkling 2 Mini engine") != null);
    // a config the family refuses keeps its own reason, still ahead of the driver
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{" });
    try std.testing.expect((try @import("xpu.zig").open(a, std.testing.allocator, io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: config.json is not JSON", problem);
    // no config.json at all: still a refusal that names the file
    try tmp.dir.deleteFile(io, "config.json");
    try std.testing.expect((try @import("xpu.zig").open(a, std.testing.allocator, io, o, &problem)) == null);
    try std.testing.expect(std.mem.indexOf(u8, problem, "cannot read") != null);
}

test "inkling2 refusal: an allocation failure at any step still refuses, before the driver" {
    const std = @import("std");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg = @import("inkling2_xpu");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg.fixtures.mini });
    var dir_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer dir_arena.deinit();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", dir_arena.allocator());
    const o: @import("engine_api").Open = .{ .dir = dir, .model_type = cfg.model_type, .context = 4096 };
    // no allocation succeeds: the fixed refusal
    try std.testing.expectEqualStrings(cfg.unavailable, @import("xpu_inkling2.zig").refuse(std.testing.failing_allocator, io, o).?);
    // the n-th allocation fails: the row's refusal is never null, and the open never returns an engine
    var failed: usize = 0;
    for (0..24) |n| {
        var fail: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = n });
        var arena: std.heap.ArenaAllocator = .init(fail.allocator());
        defer arena.deinit();
        try std.testing.expect(@import("xpu_inkling2.zig").refuse(arena.allocator(), io, o) != null);
        var problem: []const u8 = "";
        if (@import("xpu.zig").open(arena.allocator(), std.testing.allocator, io, o, &problem)) |opened| {
            try std.testing.expect(opened == null);
        } else |_| {}
        if (fail.has_induced_failure) failed += 1;
    }
    try std.testing.expect(failed > 0);
}

test "nanbeige refusal: the XPU open refuses BF16, FP8, a context past 2048 and unbuilt options by name, before the driver" {
    const std = @import("std");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const nb = @import("nanbeige43_xpu");
    const spec = @import("xpu_nanbeige43.zig");
    const fp8 = try std.mem.replaceOwned(u8, a, nb.fixtures.bf16, "\"rope_scaling\": null", "\"quantization_config\": " ++
        "{\"quant_method\": \"fp8\", \"activation_scheme\": \"dynamic\", \"fmt\": \"e4m3\", \"weight_block_size\": [128, 128]}, \"rope_scaling\": null");
    const Open = @import("engine_api").Open;
    const Case = struct { config: []const u8, o: Open, says: []const u8 };
    const int4 = nb.fixtures.int4;
    // config.json alone and no Level Zero here: an open that went on would fail at the driver with another problem
    for ([_]Case{
        .{ .config = nb.fixtures.bf16, .o = .{ .dir = "", .model_type = "nanbeige" }, .says = spec.explain(error.NanbeigeXpuFormat).? },
        .{ .config = fp8, .o = .{ .dir = "", .model_type = "nanbeige", .context = 2048 }, .says = spec.explain(error.NanbeigeQuantization).? },
        .{ .config = int4, .o = .{ .dir = "", .model_type = "nanbeige", .context = 4096 }, .says = spec.explain(error.NanbeigeContext).? },
        .{ .config = int4, .o = .{ .dir = "", .model_type = "nanbeige", .context = 64 }, .says = spec.explain(error.NanbeigeContext).? },
        .{ .config = int4, .o = .{ .dir = "", .model_type = "nanbeige", .drafter = "d" }, .says = "--drafter is not supported" },
        .{ .config = int4, .o = .{ .dir = "", .model_type = "nanbeige", .learn = "d" }, .says = "keeps no prompt states on disk" },
        .{ .config = int4, .o = .{ .dir = "", .model_type = "nanbeige", .spill = .evicted }, .says = "keeps no prompt states on disk" },
        .{ .config = int4, .o = .{ .dir = "", .model_type = "nanbeige", .kv8 = true }, .says = "--kv-cache fp8 is not supported" },
        .{ .config = int4, .o = .{ .dir = "", .model_type = "nanbeige", .prompt_int8 = true }, .says = "--prompt-precision int8 is not supported" },
        .{ .config = int4, .o = .{ .dir = "", .model_type = "nanbeige", .lanes = 2, .lanes_fixed = true }, .says = "(--parallel 1)" },
    }) |k| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = k.config });
        var o = k.o;
        o.dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        var problem: []const u8 = "";
        try std.testing.expect((try @import("xpu.zig").open(a, std.testing.allocator, io, o, &problem)) == null);
        if (std.mem.indexOf(u8, problem, k.says) == null) {
            std.debug.print("refused with \"{s}\", expected it to name \"{s}\"\n", .{ problem, k.says });
            return error.TestUnexpectedResult;
        }
    }
    // the INT4 release at the tested context goes on to the driver: the refusals are the format's and context's alone
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = nb.fixtures.int4 });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";
    const o: Open = .{ .dir = dir, .model_type = "nanbeige", .context = 2048 };
    try std.testing.expect((try @import("xpu.zig").open(a, std.testing.allocator, io, o, &problem)) == null);
    for ([_]anyerror{ error.NanbeigeXpuFormat, error.NanbeigeQuantization, error.NanbeigeContext }) |e| try std.testing.expect(!std.mem.eql(u8, spec.explain(e).?, problem));
    try std.testing.expectEqual(@as(?[]const u8, null), spec.refuse(a, io, o));
}

test "draft sources: XPU verify gives each window row the logprob row of its own place in the block" {
    const std = @import("std");
    const lanes = @import("lanes");
    const gpa = std.testing.allocator;
    const Src = struct {
        buf: [8][10]f32 = undefined,
        pub fn rowLogits(src: *@This(), row: u32) ![]const f32 {
            @memset(&src.buf[row], 0);
            src.buf[row][row] = 9; // row n's best id is n
            return &src.buf[row];
        }
    };
    var src: Src = .{};
    var a = try lanes.Stream.init(gpa, .{ .id = "a", .prompt = &.{1}, .max_new = 4, .logprobs = 1 });
    defer a.deinit(gpa);
    var b = try lanes.Stream.init(gpa, .{ .id = "b", .prompt = &.{1}, .max_new = 4 }); // no logprobs
    defer b.deinit(gpa);
    var c = try lanes.Stream.init(gpa, .{ .id = "c", .prompt = &.{1}, .max_new = 4, .logprobs = 2 });
    defer c.deinit(gpa);
    const win = [_]lanes.backend.Window{
        .{ .stream = &a, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{} },
        .{ .stream = &b, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{} },
        .{ .stream = &c, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{} },
    };
    var sa = [_]u32{ 0, 1 };
    var sb = [_]u32{ 2, 3, 4 };
    var sc = [_]u32{ 5, 6 };
    var ra: [2]lanes.LogprobRow = undefined;
    var rc: [2]lanes.LogprobRow = undefined;
    const out = [_]lanes.backend.Verified{
        .{ .sampled = &sa, .drafts = &.{}, .rows = &ra },
        .{ .sampled = &sb, .drafts = &.{} },
        .{ .sampled = &sc, .drafts = &.{}, .rows = &rc },
    };
    try @import("xpu_logrow.zig").windowRows(&src, &win, &out, &.{ 2, 3, 2 });
    for (ra, 0..) |r, i| try std.testing.expectEqual(@as(u32, @intCast(i)), r.ids[0]);
    for (rc, 5..) |r, i| try std.testing.expectEqual(@as(u32, @intCast(i)), r.ids[0]); // after the others' 5 rows
    try std.testing.expectEqual(@as(u8, 1), ra[0].count);
    try std.testing.expectEqual(@as(u8, 2), rc[1].count);
    try std.testing.expectEqual(@as(u32, 6), rc[1].token);
}

test "draft sources: XPU Qwen27 keeps a raw completion's tail on its 64-row grid, and a repeat resumes there" {
    const std = @import("std");
    const api = @import("engine_api");
    const Fake = struct {
        at: u32 = 0,
        sum: u64 = 0,
        fn bytes(_: *anyopaque, _: u32) u64 {
            return 1 << 20;
        }
        fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
            const f: *@This() = @ptrCast(@alignCast(ptr));
            if (at != f.at) return error.NotAtMark;
            const kept = try std.testing.allocator.create([2]u64);
            kept.* = .{ f.at, f.sum };
            return kept;
        }
        fn restore(ptr: *anyopaque, _: ?*anyopaque, saved: api.prompt_cache.Saved) anyerror!void {
            const f: *@This() = @ptrCast(@alignCast(ptr));
            const kept: *[2]u64 = @ptrCast(@alignCast(saved));
            f.at, f.sum = .{ @intCast(kept[0]), kept[1] };
        }
        fn drop(_: *anyopaque, saved: api.prompt_cache.Saved) void {
            std.testing.allocator.destroy(@as(*[2]u64, @ptrCast(@alignCast(saved))));
        }
        fn pass(f: *@This(), store: *api.prompt_cache.Store, prompt: []const u32, plan: api.prompt_cache.Plan) u64 {
            if (plan.from == 0) f.* = .{};
            var next: usize = 0;
            for (prompt[plan.from..]) |t| {
                f.sum = f.sum *% 31 +% t;
                f.at += 1;
                if (next < plan.marks.len and plan.marks[next] == f.at) {
                    _ = store.keep(prompt, f.at, null, &.{}, &.{});
                    next += 1;
                }
            }
            return f.sum;
        }
    };
    var f: Fake = .{};
    var store = api.prompt_cache.Store.init(std.testing.allocator, .{ .ptr = &f, .vtable = &.{ .bytes = Fake.bytes, .save = Fake.save, .restore = Fake.restore, .drop = Fake.drop } }, @import("xpu.zig").cache_rules, 64 << 20);
    defer store.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const prompt = try arena.allocator().alloc(u32, 1000);
    for (prompt, 0..) |*t, i| t.* = @intCast(i + 1);
    // a completion names no history: the cache keeps the last 64-row start before its final token (999 -> 960)
    const first = try store.begin(arena.allocator(), prompt, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{960}, first.marks);
    const fresh = f.pass(&store, prompt, first);
    const again = try store.begin(arena.allocator(), prompt, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 960), again.from);
    try std.testing.expectEqual(fresh, f.pass(&store, prompt, again));
    // a chat names its history and keeps that mark alone
    const chat = try store.marks(arena.allocator(), prompt, 0, 700, &.{}, &.{}, &.{});
    try std.testing.expectEqualSlices(u32, &.{640}, chat);
}

test "lfm3 refusal: LFM3 and Nemotron refuse disk flags before allocating a host or opening a driver" {
    const std = @import("std");
    const api = @import("engine_api");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "lfm3", "nemotron_h" }) |family| {
        const cases = [_]api.Open{
            .{ .dir = "", .model_type = family, .learn = "disk", .learn_conversations = true },
            .{ .dir = "", .model_type = family, .learn = "shared" },
            .{ .dir = "", .model_type = family, .spill = .evicted },
            .{ .dir = "", .model_type = family, .learn = "disk", .learn_conversations = true, .spill = .finish },
        };
        // A RAM-only cache reaches host allocation, where the failing allocator stops the open before Level Zero.
        var ram = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        const memory: api.Open = .{ .dir = "", .model_type = family, .prompt_cache_gib = 1 };
        var why: []const u8 = "";
        try std.testing.expectError(error.OutOfMemory, @import("xpu.zig").open(arena.allocator(), ram.allocator(), std.testing.io, memory, &why));
        try std.testing.expect(ram.has_induced_failure);
        for (cases) |o| {
            var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
            var problem: []const u8 = "";
            const opened = try @import("xpu.zig").open(arena.allocator(), fail.allocator(), std.testing.io, o, &problem);
            try std.testing.expect(opened == null and !fail.has_induced_failure);
            for ([_][]const u8{ family, "--prompt-cache-disk", "--learn", "--spill-gib" }) |text|
                try std.testing.expect(std.mem.indexOf(u8, problem, text) != null);
        }
    }
}

test "lfm3 refusal: both XPU prefill paths allow the final reply token to fill the window" {
    const std = @import("std");
    const lanes = @import("lanes");
    const spec = @import("xpu_lfm3.zig");
    const Xpu = @import("xpu_lane.zig").Xpu(spec);
    const ids: [17]u32 = @splat(1);
    var e: spec.Engine = undefined;
    e.max_len = 16;
    for ([_]u32{ 1, 4 }) |reply| {
        for ([_]usize{ 15, 16, 17 }) |total| {
            var s = try lanes.Stream.init(std.testing.allocator, .{ .id = "edge", .prompt = ids[0 .. total - reply], .max_new = reply });
            defer s.deinit(std.testing.allocator);
            for ([_]bool{ false, true }) |step| {
                // A valid request reaches the lane map's first allocation. Stop there, before any device call.
                var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
                var b: Xpu = .{ .gpa = fail.allocator(), .e = &e, .logits = &.{} };
                const be = b.backend();
                const expected = if (total <= e.max_len) error.OutOfMemory else error.PromptTooLong;
                if (step)
                    try std.testing.expectError(expected, be.vtable.prefill_step.?(be.ptr, &s, 1))
                else
                    try std.testing.expectError(expected, be.prefill(&s));
                try std.testing.expectEqual(total <= e.max_len, fail.has_induced_failure);
                try std.testing.expectEqual(0, b.lane_of.count());
            }
        }
    }
}

test "lfm3 refusal: a prompt needs room for a reply and other engines keep their reserved row" {
    const t = @import("std").testing;
    const checkLength = @import("xpu_lane_prompt.zig").checkLength;
    const lfm = @import("xpu_lfm3.zig");
    const nem = @import("xpu_nemotron.zig");
    try t.expectError(error.PromptTooLong, checkLength(lfm, 0, 1, 16));
    try t.expectError(error.PromptTooLong, checkLength(lfm, 16, 0, 16));
    try t.expectError(error.PromptTooLong, checkLength(lfm, 17, 1, 16));
    try checkLength(nem, 14, 1, 16);
    try t.expectError(error.PromptTooLong, checkLength(nem, 15, 1, 16));
}

test "inkling2 refusal: each flag the Intel GPU engine does not serve is named, ahead of the checkpoint" {
    const std = @import("std");
    const api = @import("engine_api");
    const row = @import("xpu_inkling2.zig");
    const base: api.Open = .{ .dir = "/nonexistent", .model_type = "inkling2_loop" };
    try std.testing.expect(row.flagRefusal(base) == null);
    var drafting = base;
    drafting.drafter = "/x"; // the DSpark drafter is served: the open reads its checkpoint, not the flag
    try std.testing.expect(row.flagRefusal(drafting) == null);
    inline for (.{
        .{ "kv8", true, "--kv-cache fp8" },
        .{ "prompt_int8", true, "--prompt-precision int8" },
        .{ "tp", @as(u32, 2), "tensor parallelism" },
        .{ "learn", @as(?[]const u8, "/x"), "--learn" },
        .{ "speed_up", @as(?[]const u8, "x"), "--speed-up" },
        .{ "loops", @as(?u32, 2), "--loops" },
        .{ "mtp_drafts", @as(?u32, 2), "draft controls" },
        .{ "cfg_enabled", true, "classifier-free guidance" },
    }) |c| {
        var o = base;
        @field(o, c[0]) = c[1];
        const why = row.flagRefusal(o).?;
        try std.testing.expect(std.mem.startsWith(u8, why, "inkling2_loop: "));
        try std.testing.expect(std.mem.indexOf(u8, why, c[2]) != null);
        try std.testing.expectEqualStrings(why, row.refuse(std.testing.failing_allocator, std.testing.io, o).?);
    }
}
