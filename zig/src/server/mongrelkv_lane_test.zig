//! LaneHost MongrelKV hydration isolation, prefix-wait bypass (h.prefix.ns > 0), and disabled-drafts tests.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const json = @import("json");
const mk = @import("mongrelkv");
const server = @import("server.zig");
const chat = @import("chat.zig");
const errors = @import("errors.zig");
const http_test = @import("mongrelkv_http_test.zig");
const pc = api.prompt_cache;
const testing = std.testing;

const MockCtrl = struct {
    gpa: std.mem.Allocator,
    staged_calls: u32 = 0,
    dropped_calls: u32 = 0,
    fail_stage: bool = false,
    fn of(ctx: *anyopaque) *@This() {
        return @ptrCast(@alignCast(ctx));
    }
    fn stage(ctx: *anyopaque, page: *const mk.StagedPage) anyerror!api.MemorySnapHandle {
        const self = of(ctx);
        self.staged_calls += 1;
        if (self.fail_stage) return error.GeometryMismatch;
        const kept = try self.gpa.create(std.ArrayList(u32));
        kept.* = .empty;
        for (0..page.n_tokens) |i| try kept.append(self.gpa, @intCast((i + 1) % lanes.fake.vocab));
        return .{ .saved = kept, .at = page.n_tokens };
    }
    fn drop(ctx: *anyopaque, saved: *anyopaque) void {
        const self = of(ctx);
        self.dropped_calls += 1;
        const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        kept.deinit(self.gpa);
        self.gpa.destroy(kept);
    }
    fn controller(self: *@This()) api.MongrelKvController {
        return .{ .ctx = self, .arch = .gemma4, .stageAndBuild = stage, .dropSnap = drop };
    }
};

const Collect = struct {
    done: std.atomic.Value(bool) = .init(false),
    reason: ?api.Reason = null,
    prefilled: ?u32 = null,
    tokens: u32 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    msg_buf: [192]u8 = @splat(0),
    msg_len: usize = 0,
    fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        switch (ev.*) {
            .prefilled => |c| s.prefilled = c,
            .tokens => |ts| s.tokens += @intCast(ts.len),
            .finished => |f| {
                s.reason = f.reason;
                s.drafted = f.stats.drafted;
                s.accepted = f.stats.accepted;
                const n = @min(f.message.len, s.msg_buf.len);
                @memcpy(s.msg_buf[0..n], f.message[0..n]);
                s.msg_len = n;
                s.done.store(true, .release);
            },
            else => {},
        }
    }
    fn msg(s: *const @This()) []const u8 {
        return s.msg_buf[0..s.msg_len];
    }
    fn wait(s: *@This()) void {
        while (!s.done.load(.acquire)) std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
};

const Snaps = struct {
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return f.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.BackendRestores;
    }
    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        f.drop(saved);
    }
};

fn dummyStagedPage() mk.StagedPage {
    return .{
        .format = .mkkv,
        .payload = .{ .mkkv = .{ .n_tokens = 4, .is_sparse_global_only = true } },
        .n_tokens = 4,
        .is_sparse_global_only = true,
    };
}

test "mongrelkv: LaneHost atomic hydration, cache isolation, and fail-closed restore without fallback" {
    const gpa = testing.allocator;
    const staged = dummyStagedPage();

    var fake_be: lanes.fake.Fake = .{ .gpa = gpa };
    defer fake_be.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var lane_cfg = try lanes.Config.init(gpa, .{}, 1, 0);
    defer lane_cfg.deinit(gpa);
    var core_eng = lanes.Engine.init(gpa, &lane_cfg, fake_be.backend(), clk.clock());
    defer core_eng.deinit();

    var ctrl: MockCtrl = .{ .gpa = gpa };
    var host = api.LaneHost.init(gpa, testing.io, &core_eng, .{
        .context_window = 256,
        .prompt_cache = true,
        .cache_salt = true,
        .mongrel_kv_arch = .gemma4,
    });
    host.mem_ops.mongrel_kv = ctrl.controller();
    try host.start();
    defer host.stop();

    const prompt = [_]u32{ 1, 2, 3 };
    const req1: api.Request = .{
        .prompt = &prompt,
        .max_tokens = 2,
        .drafts = false,
        .mongrel_kv = &staged,
        .mongrel_kv_disable_cache_write = true,
    };

    var c1: Collect = .{};
    try host.engine().submit(1, &req1, .{ .ctx = &c1, .event = Collect.event });
    c1.wait();
    try testing.expectEqual(@as(u32, 1), ctrl.staged_calls);
    try testing.expectEqual(@as(u32, 1), ctrl.dropped_calls);
    try testing.expectEqual(@as(?u32, 0), c1.prefilled);
    try testing.expect(c1.reason == .length or c1.reason == .stop);

    // Backend restore refusal fails closed with zero tokens emitted, zero fallback, and mongrel_kv reason.
    fake_be.refuse_restores = true;
    var c_refuse: Collect = .{};
    try host.engine().submit(2, &req1, .{ .ctx = &c_refuse, .event = Collect.event });
    c_refuse.wait();
    try testing.expectEqual(@as(?api.Reason, .failed), c_refuse.reason);
    try testing.expectEqual(@as(u32, 0), c_refuse.tokens);
    try testing.expect(std.mem.startsWith(u8, c_refuse.msg(), "mongrel_kv:"));
    try testing.expectEqual(@as(u32, 2), ctrl.staged_calls);
    try testing.expectEqual(@as(u32, 2), ctrl.dropped_calls);
    fake_be.refuse_restores = false;

    // Failed phase-1 staging fails closed with zero tokens emitted and zero fallback.
    ctrl.fail_stage = true;
    var c2: Collect = .{};
    try host.engine().submit(3, &req1, .{ .ctx = &c2, .event = Collect.event });
    c2.wait();
    try testing.expectEqual(@as(?api.Reason, .failed), c2.reason);
    try testing.expectEqual(@as(u32, 0), c2.tokens);
    try testing.expectEqual(@as(u32, 3), ctrl.staged_calls);
}

test "mongrelkv: LaneHost with h.prefix.ns > 0 never stalls or joins shared prefix-wait ledger" {
    const gpa = testing.allocator;
    const staged = dummyStagedPage();

    var fake_be: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4 };
    defer fake_be.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var lane_cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 2, 0);
    defer lane_cfg.deinit(gpa);
    var core_eng = lanes.Engine.init(gpa, &lane_cfg, fake_be.stepped(), clk.clock());
    defer core_eng.deinit();

    var store = pc.Store.init(gpa, .{ .ptr = &fake_be, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_gap = 4, .min_prompt = 0 }, 1 << 20);
    defer store.deinit();

    var ctrl: MockCtrl = .{ .gpa = gpa };
    var host = api.LaneHost.init(gpa, testing.io, &core_eng, .{
        .lanes = 2,
        .context_window = 256,
        .prompt_cache = true,
        .cache_salt = true,
        .mongrel_kv_arch = .gemma4,
    });
    host.cache = &store;
    host.prefix.ns = 500 * std.time.ns_per_ms;
    host.prefix.tree_enabled = true;
    host.mem_ops.mongrel_kv = ctrl.controller();
    try host.start();
    defer host.stop();

    // Concurrent standard + MongrelKV requests sharing identical tokens never wait on or pollute prefix waits.
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8 };
    const req_std: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 8, .drafts = false };
    const req_mk: api.Request = .{
        .prompt = &prompt,
        .max_tokens = 2,
        .drafts = false,
        .mongrel_kv = &staged,
        .mongrel_kv_disable_cache_write = true,
    };

    var c_std: Collect = .{};
    var c_mk: Collect = .{};
    try host.engine().submit(10, &req_std, .{ .ctx = &c_std, .event = Collect.event });
    try host.engine().submit(11, &req_mk, .{ .ctx = &c_mk, .event = Collect.event });
    c_std.wait();
    c_mk.wait();

    try testing.expect(c_std.reason == .length or c_std.reason == .stop);
    try testing.expect(c_mk.reason == .length or c_mk.reason == .stop);
    try testing.expectEqual(@as(?u32, 0), c_mk.prefilled);
    try testing.expectEqual(@as(u64, 0), host.prefix.waits);
    try testing.expectEqual(@as(u64, 0), host.prefix.joins);
    try testing.expectEqual(@as(u32, 1), ctrl.staged_calls);
    try testing.expectEqual(@as(u32, 1), ctrl.dropped_calls);
}

test "mongrelkv: speculative drafts stay disabled on MongrelKV chats even when use_drafts and draft=true" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var fe: http_test.FakeEngine = .{ .arch = .gemma4 };
    var secret = @import("ids.zig").Key.of("test-secret");
    var srv = try server.Server.init(gpa, testing.io, fe.engine(), http_test.FakeText.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .use_drafts = true,
        .tool_id_key = &secret,
    }, null);
    defer srv.deinit();

    const NeverGone = struct {
        pub fn check(_: @This()) bool {
            return false;
        }
    };
    const body_val = (try json.parse(a, "{\"model\":\"m\",\"draft\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")).ok;
    const msgs = body_val.get("messages").?;

    // Control: standard chat with use_drafts=true and draft=true keeps drafts enabled.
    var cx_std: errors.Cx = .{ .a = a };
    const p_std = try chat.prepare(srv, &cx_std, .{
        .fields = body_val,
        .messages = msgs,
        .max_tokens = 8,
    }, NeverGone{});
    try testing.expect(p_std.request.drafts);

    // MongrelKV chat forces drafts=false and draft_patterns=null even when server and request enable drafts.
    const staged = dummyStagedPage();
    var cx_mk: errors.Cx = .{ .a = a };
    const p_mk = try chat.prepare(srv, &cx_mk, .{
        .fields = body_val,
        .messages = msgs,
        .max_tokens = 8,
        .mongrel_kv = &staged,
        .mongrel_kv_disable_cache_write = true,
    }, NeverGone{});
    try testing.expect(!p_mk.request.drafts);
    try testing.expect(p_mk.request.draft_patterns == null);
    try testing.expectEqual(@as(usize, 0), p_mk.warm_prefix.prompt_ids.len);

    // End-to-end LaneHost verification: a drafted engine executes MongrelKV requests with zero drafted tokens.
    var fake_be: lanes.fake.Fake = .{ .gpa = gpa };
    defer fake_be.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var lane_cfg = try lanes.Config.init(gpa, .{}, 1, 4);
    defer lane_cfg.deinit(gpa);
    var core_eng = lanes.Engine.init(gpa, &lane_cfg, fake_be.backend(), clk.clock());
    defer core_eng.deinit();

    var ctrl: MockCtrl = .{ .gpa = gpa };
    var host = api.LaneHost.init(gpa, testing.io, &core_eng, .{
        .context_window = 256,
        .mongrel_kv_arch = .gemma4,
    });
    host.mem_ops.mongrel_kv = ctrl.controller();
    try host.start();
    defer host.stop();

    var c_run: Collect = .{};
    try host.engine().submit(20, &p_mk.request, .{ .ctx = &c_run, .event = Collect.event });
    c_run.wait();
    try testing.expect(c_run.reason == .length or c_run.reason == .stop);
    try testing.expectEqual(@as(u64, 0), c_run.drafted);
    try testing.expectEqual(@as(u64, 0), c_run.accepted);
}

test "mongrelkv: concurrent requests under batched and packed prefill fail closed on restore refusal" {
    const gpa = testing.allocator;
    const staged = dummyStagedPage();
    const prompt = [_]u32{ 1, 2, 3 };
    const req: api.Request = .{
        .prompt = &prompt,
        .max_tokens = 2,
        .drafts = false,
        .mongrel_kv = &staged,
        .mongrel_kv_disable_cache_write = true,
    };

    for ([_]bool{ false, true }) |packed_on| {
        var fake_be: lanes.fake.Fake = .{ .gpa = gpa, .refuse_restores = true };
        defer fake_be.deinit();
        var be = fake_be.batched();
        var vt = be.vtable.*;
        vt.many_resumed = true;
        be.vtable = &vt;
        var clk: lanes.fake.FixedClock = .{};
        var lane_cfg = try lanes.Config.init(gpa, .{ .exact_width = 8 }, 2, 0);
        defer lane_cfg.deinit(gpa);
        var core_eng = lanes.Engine.init(gpa, &lane_cfg, be, clk.clock());
        defer core_eng.deinit();

        var ctrl: MockCtrl = .{ .gpa = gpa };
        var host = api.LaneHost.init(gpa, testing.io, &core_eng, .{
            .lanes = 2,
            .context_window = 256,
            .mongrel_kv_arch = .gemma4,
        });
        host.mem_ops.mongrel_kv = ctrl.controller();
        if (packed_on) host.packed_prefill.enable(.{ .allow_resumed = true }, .{});
        try host.start();
        defer host.stop();

        var c1: Collect = .{};
        var c2: Collect = .{};
        try host.engine().submit(30, &req, .{ .ctx = &c1, .event = Collect.event });
        try host.engine().submit(31, &req, .{ .ctx = &c2, .event = Collect.event });
        c1.wait();
        c2.wait();
        try testing.expectEqual(@as(?api.Reason, .failed), c1.reason);
        try testing.expectEqual(@as(?api.Reason, .failed), c2.reason);
        try testing.expectEqual(@as(u32, 0), c1.tokens);
        try testing.expectEqual(@as(u32, 0), c2.tokens);
        try testing.expect(std.mem.startsWith(u8, c1.msg(), "mongrel_kv:"));
        try testing.expect(std.mem.startsWith(u8, c2.msg(), "mongrel_kv:"));
        try testing.expectEqual(@as(u32, 2), ctrl.staged_calls);
        try testing.expectEqual(@as(u32, 2), ctrl.dropped_calls);
    }
}

test "mongrelkv: context boundary admits total_len == ctx_win - 1 and enforces pos_offset" {
    const gpa = testing.allocator;
    var fake_be: lanes.fake.Fake = .{ .gpa = gpa };
    defer fake_be.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var lane_cfg = try lanes.Config.init(gpa, .{}, 1, 0);
    defer lane_cfg.deinit(gpa);
    var core_eng = lanes.Engine.init(gpa, &lane_cfg, fake_be.backend(), clk.clock());
    defer core_eng.deinit();

    var ctrl: MockCtrl = .{ .gpa = gpa };
    var host = api.LaneHost.init(gpa, testing.io, &core_eng, .{
        .context_window = 8,
        .mongrel_kv_arch = .gemma4,
    });
    host.mem_ops.mongrel_kv = ctrl.controller();
    try host.start();
    defer host.stop();

    const prompt = [_]u32{ 1, 2, 3 };
    const staged_fit = dummyStagedPage(); // n_tokens=4, pos_offset=0 -> total=7 == ctx_win-1
    const req_fit: api.Request = .{ .prompt = &prompt, .max_tokens = 1, .drafts = false, .mongrel_kv = &staged_fit };
    var c_fit: Collect = .{};
    try host.engine().submit(40, &req_fit, .{ .ctx = &c_fit, .event = Collect.event });
    c_fit.wait();
    try testing.expect(c_fit.reason == .length or c_fit.reason == .stop);
    try testing.expectEqual(@as(u32, 1), c_fit.tokens);

    var staged_off = dummyStagedPage();
    staged_off.pos_offset = 1; // pos_offset(1) + n_tokens(4) + prompt(3) == 8 == ctx_win -> refused
    const req_off: api.Request = .{ .prompt = &prompt, .max_tokens = 1, .drafts = false, .mongrel_kv = &staged_off };
    var c_off: Collect = .{};
    try host.engine().submit(41, &req_off, .{ .ctx = &c_off, .event = Collect.event });
    c_off.wait();
    try testing.expectEqual(@as(?api.Reason, .failed), c_off.reason);
    try testing.expectEqual(@as(u32, 0), c_off.tokens);
}

test "mongrelkv: ledger admission prices hydrated prefix and remote prefill skips MongrelKV" {
    const gpa = testing.allocator;
    const Pricing = struct {
        seen_prompt: u32 = 0,
        fn cost(ctx: *anyopaque, prompt_len: u32, max_tokens: u32) u64 {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.seen_prompt = prompt_len;
            return (@as(u64, prompt_len) + max_tokens) * 100;
        }
    };
    const RemoteMock = struct {
        wants_calls: u32 = 0,
        running: std.atomic.Value(u32) = .init(0),
        fn wants(ptr: *anyopaque, _: u64, _: u64) bool {
            const m: *@This() = @ptrCast(@alignCast(ptr));
            m.wants_calls += 1;
            return false;
        }
        fn fill(_: *anyopaque, _: []const u32, _: u64) anyerror!?api.LaneHost.Remote.Filled {
            return null;
        }
        fn drop(_: *anyopaque, _: pc.Saved) void {}
    };

    var fake_be: lanes.fake.Fake = .{ .gpa = gpa };
    defer fake_be.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var lane_cfg = try lanes.Config.init(gpa, .{}, 1, 0);
    defer lane_cfg.deinit(gpa);
    var core_eng = lanes.Engine.init(gpa, &lane_cfg, fake_be.backend(), clk.clock());
    defer core_eng.deinit();

    var pricing: Pricing = .{};
    var remote: RemoteMock = .{};
    var ctrl: MockCtrl = .{ .gpa = gpa };
    var host = api.LaneHost.init(gpa, testing.io, &core_eng, .{
        .context_window = 256,
        .mongrel_kv_arch = .gemma4,
        .ledger = .{ .total = 1000, .ctx = &pricing, .cost = Pricing.cost },
    });
    host.mem_ops.mongrel_kv = ctrl.controller();
    host.handoff.remote = .{ .ptr = &remote, .wants = RemoteMock.wants, .fill = RemoteMock.fill, .drop = RemoteMock.drop, .running = &remote.running };
    try host.start();
    defer host.stop();

    // Oversized hydrated prefix (effective=13, max_tokens=2 -> cost=1500 > 1000) fails at admission before staging.
    var big_page = dummyStagedPage();
    big_page.pos_offset = 2;
    big_page.n_tokens = 8;
    const prompt = [_]u32{ 1, 2, 3 };
    const req_big: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .drafts = false, .mongrel_kv = &big_page };
    try testing.expectEqual(@as(u32, 13), req_big.effectivePromptLen());
    var c_big: Collect = .{};
    try host.engine().submit(50, &req_big, .{ .ctx = &c_big, .event = Collect.event });
    c_big.wait();
    try testing.expectEqual(@as(?api.Reason, .failed), c_big.reason);
    try testing.expectEqual(@as(u32, 0), ctrl.staged_calls);
    try testing.expectEqual(@as(u32, 13), pricing.seen_prompt);
    try testing.expectEqual(@as(u32, 0), remote.wants_calls);

    // Fitting hydrated prefix (effective=7, max_tokens=2 -> cost=900 <= 1000) succeeds without touching remote prefill.
    const fit_page = dummyStagedPage();
    const req_fit: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .drafts = false, .mongrel_kv = &fit_page };
    var c_fit: Collect = .{};
    try host.engine().submit(51, &req_fit, .{ .ctx = &c_fit, .event = Collect.event });
    c_fit.wait();
    try testing.expect(c_fit.reason == .length or c_fit.reason == .stop);
    try testing.expectEqual(@as(u32, 7), pricing.seen_prompt);
    try testing.expectEqual(@as(u32, 1), ctrl.staged_calls);
    try testing.expectEqual(@as(u32, 0), remote.wants_calls);
}

test "mongrelkv: lone-backend MemoryRestoreFailed fails closed via dropFailed without unfold" {
    const gpa = testing.allocator;
    const staged = dummyStagedPage();

    const Unrestorable = struct {
        var base: *const lanes.backend.Backend.VTable = undefined;
        var vt: lanes.backend.Backend.VTable = undefined;
        var restore_attempts: u32 = 0;
        var fed_placeholders: bool = false;
        fn prefill(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            if (s.reuse.saved != null and restore_attempts == 0) {
                restore_attempts += 1;
                s.reuse_failed = true;
                try lanes.memory_restore.refuseFallback(s);
                s.reuse = .{};
            }
            if (s.prompt().len > 0 and s.prompt()[0] == 0) fed_placeholders = true;
            return base.prefill(ptr, s);
        }
        fn install(core: *lanes.Engine) void {
            restore_attempts = 0;
            fed_placeholders = false;
            base = core.backend.vtable;
            vt = base.*;
            vt.prefill = prefill;
            core.backend.vtable = &vt;
        }
    };
    const LoneStub = struct {
        calls: u32 = 0,
        fn run(ctx: *anyopaque, _: *lanes.Stream, _: api.LoneHooks) anyerror!bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            return error.MemoryRestoreFailed;
        }
    };

    var fake_be: lanes.fake.Fake = .{ .gpa = gpa };
    defer fake_be.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var lane_cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer lane_cfg.deinit(gpa);
    var core_eng = lanes.Engine.init(gpa, &lane_cfg, fake_be.backend(), clk.clock());
    defer core_eng.deinit();
    Unrestorable.install(&core_eng);

    var ctrl: MockCtrl = .{ .gpa = gpa };
    var lone_stub: LoneStub = .{};
    var host = api.LaneHost.init(gpa, testing.io, &core_eng, .{
        .lanes = 2,
        .context_window = 256,
        .mongrel_kv_arch = .gemma4,
    });
    host.mem_ops.mongrel_kv = ctrl.controller();
    host.lone = .{ .ctx = &lone_stub, .run = LoneStub.run, .plain = true };
    try host.start();
    defer host.stop();

    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    const req: api.Request = .{
        .prompt = &prompt,
        .max_tokens = 12,
        .drafts = false,
        .mongrel_kv = &staged,
        .mongrel_kv_disable_cache_write = true,
    };
    var got: Collect = .{};
    try host.engine().submit(60, &req, .{ .ctx = &got, .event = Collect.event });
    got.wait();

    try testing.expectEqual(@as(?api.Reason, .failed), got.reason);
    try testing.expect(std.mem.startsWith(u8, got.msg(), "mongrel_kv:"));
    try testing.expectEqual(@as(u32, 0), got.tokens);
    try testing.expectEqual(@as(u32, 1), Unrestorable.restore_attempts);
    try testing.expect(!Unrestorable.fed_placeholders);
    try testing.expectEqual(@as(u32, 0), lone_stub.calls);
    try testing.expectEqual(@as(u32, 1), ctrl.staged_calls);
    try testing.expectEqual(@as(u32, 1), ctrl.dropped_calls);
}

test {
    _ = @import("mongrelkv_wave2_lane_test.zig");
}
