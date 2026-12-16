//! Host regressions for tree_steps bounds/TG slots, drafter absorbContiguous chunking, and const-page exhaustion.
const std = @import("std");
const tree_steps = @import("tree_steps.zig");
const drafter_runtime = @import("drafter_runtime.zig");
const drafter_chunk = @import("drafter_chunk.zig");
const cache_mod = @import("metal_encode_cache.zig");
const fake = @import("const_pages_host_test.zig");
const verify_exec = @import("verify_tree_exec.zig");
const lifecycle = @import("metal4_lifecycle.zig");
const owner_life = @import("owner_lifecycle.zig");
const t = std.testing;

test {
    _ = @import("commit_keep_stage.zig");
}

test "tree_steps: valid linear and branching trees encode DFS order, save/restore slots, and exact max_slots" {
    // 5-node branching tree: 0 -> {1, 2}, 1 -> {3, 4} (needs 2 nested TG slots).
    const parents = [_]i32{ -1, 0, 0, 1, 1 };
    var steps: [5]u32 = @splat(0);
    const max_slots = try tree_steps.compileTreeSteps(&parents, &steps);
    try t.expectEqual(@as(u32, 2), max_slots);

    // DFS order visits 0 (save 1), 1 (save 2), 3, 4 (restore 2), 2 (restore 1).
    try t.expectEqual(@as(u32, 0), steps[0] & 0xffff);
    try t.expectEqual(@as(u32, 1), steps[0] >> 24);
    try t.expectEqual(@as(u32, 1), steps[1] & 0xffff);
    try t.expectEqual(@as(u32, 2), steps[1] >> 24);
    try t.expectEqual(@as(u32, 3), steps[2] & 0xffff);
    try t.expectEqual(@as(u32, 4), steps[3] & 0xffff);
    try t.expectEqual(@as(u32, 2), (steps[3] >> 16) & 0xff);
    try t.expectEqual(@as(u32, 2), steps[4] & 0xffff);
    try t.expectEqual(@as(u32, 1), (steps[4] >> 16) & 0xff);

    // Boundary: exact 128-node chain succeeds with 0 TG slots.
    var chain_parents: [tree_steps.max_rows]i32 = undefined;
    chain_parents[0] = -1;
    for (1..chain_parents.len) |i| chain_parents[i] = @intCast(i - 1);
    var chain_steps: [tree_steps.max_rows]u32 = undefined;
    try t.expectEqual(@as(u32, 0), try tree_steps.compileTreeSteps(&chain_parents, &chain_steps));
    for (chain_steps, 0..) |s, i| try t.expectEqual(@as(u32, @intCast(i)), s);
}

test "tree_steps planted fault 1: unbounded parents.len, undersized steps_out, and invalid parent links fail closed" {
    var big_parents: [tree_steps.max_rows + 1]i32 = undefined;
    big_parents[0] = -1;
    for (1..big_parents.len) |i| big_parents[i] = @intCast(i - 1);
    var big_steps: [tree_steps.max_rows + 1]u32 = undefined;

    try t.expectError(error.EmptyTree, tree_steps.compileTreeSteps(&.{}, &big_steps));
    try t.expectError(error.TreeTooLarge, tree_steps.compileTreeSteps(&big_parents, &big_steps));
    try t.expectError(error.StepsTooSmall, tree_steps.compileTreeSteps(big_parents[0..8], big_steps[0..7]));

    // Bad root parent, negative non-root parent, self-parent, and forward parent all refuse.
    const bad_root = [_]i32{ 0, 0 };
    const bad_neg = [_]i32{ -1, -2 };
    const bad_self = [_]i32{ -1, 1 };
    const bad_fwd = [_]i32{ -1, 2, 0 };
    try t.expectError(error.BadParent, tree_steps.compileTreeSteps(&bad_root, big_steps[0..2]));
    try t.expectError(error.BadParent, tree_steps.compileTreeSteps(&bad_neg, big_steps[0..2]));
    try t.expectError(error.BadParent, tree_steps.compileTreeSteps(&bad_self, big_steps[0..2]));
    try t.expectError(error.BadParent, tree_steps.compileTreeSteps(&bad_fwd, big_steps[0..3]));
}

test "tree_steps planted fault 2: exhausting 8 TG slots fails closed with TooManyBranchSlots instead of save_slot=0" {
    // 8 nested left-spine branch points (17 nodes): exact maximum 8 TG slots succeeds.
    var ok_parents: [17]i32 = undefined;
    ok_parents[0] = -1;
    for (0..8) |lvl| {
        const parent: i32 = @intCast(if (lvl == 0) 0 else 2 * lvl - 1);
        ok_parents[2 * lvl + 1] = parent;
        ok_parents[2 * lvl + 2] = parent;
    }
    var ok_steps: [17]u32 = undefined;
    try t.expectEqual(@as(u32, tree_steps.slot_limit), try tree_steps.compileTreeSteps(&ok_parents, &ok_steps));

    // 9 nested left-spine branch points (19 nodes): requires 9 simultaneous TG slots -> must fail closed.
    var deep_parents: [19]i32 = undefined;
    deep_parents[0] = -1;
    for (0..9) |lvl| {
        const parent: i32 = @intCast(if (lvl == 0) 0 else 2 * lvl - 1);
        deep_parents[2 * lvl + 1] = parent;
        deep_parents[2 * lvl + 2] = parent;
    }
    var deep_steps: [19]u32 = undefined;
    try t.expectError(error.TooManyBranchSlots, tree_steps.compileTreeSteps(&deep_parents, &deep_steps));
}

test "drafter_runtime planted fault 3: absorbContiguous chunks past 128 rows safely and rejects u32 overflow" {
    const Recorder = struct {
        calls: usize = 0,
        max_chunk: usize = 0,
        expected: u32 = 0,
        mismatch: bool = false,

        fn sink(self: *@This(), rows: []const u32) void {
            self.calls += 1;
            self.max_chunk = @max(self.max_chunk, rows.len);
            for (rows) |r| {
                if (r != self.expected) self.mismatch = true;
                self.expected += 1;
            }
        }
    };

    for ([_]usize{ 0, 1, 127, 128, 129, 256, 300, 1024 }) |count| {
        var rec: Recorder = .{};
        try drafter_runtime.checkAbsorbCount(count);
        drafter_chunk.absorbContiguous(&rec, Recorder.sink, count);
        try t.expect(!rec.mismatch);
        try t.expectEqual(@as(u32, @intCast(count)), rec.expected);
        try t.expect(rec.max_chunk <= drafter_chunk.max_chunk_rows);
        if (count > drafter_chunk.max_chunk_rows) try t.expect(rec.calls >= 2);
    }

    const too_large: usize = @as(usize, std.math.maxInt(u32)) + 1;
    try t.expectError(error.CountOverflow, drafter_runtime.checkAbsorbCount(too_large));
    try drafter_runtime.checkAbsorbCount(std.math.maxInt(u32));
}

test "metal_encode_cache planted fault 4: stageConstant returns ConstantPagesExhausted without panicking" {
    var owner: fake.FakeOwner = .{};
    var pages = try fake.pagesOf(&owner, 128);
    defer pages.deinit();
    var enc = cache_mod.EncoderCache{};

    // Fill all max_const_pages (16) x 2 slots/page = 32 unique 48-byte payloads.
    var first_payload: [48]u8 = undefined;
    var first_addr: u64 = 0;
    for (0..cache_mod.max_const_pages * 2) |i| {
        var payload: [48]u8 = @splat(@intCast(i + 1));
        payload[0] = @truncate(i);
        const st = try enc.stageConstant(&pages, &owner, &payload);
        try t.expect(!st.hit);
        if (i == 0) {
            first_payload = payload;
            first_addr = st.addr;
        }
    }

    // Next distinct payload must return error.ConstantPagesExhausted cleanly (no @panic, no overwrite).
    const overflow_payload: [48]u8 = @splat(0xfe);
    try t.expectError(error.ConstantPagesExhausted, enc.stageConstant(&pages, &owner, &overflow_payload));
    try t.expectEqualSlices(u8, &first_payload, fake.readAt(&pages, first_addr, 48));

    // Oversized payload larger than page size also returns ConstantPagesExhausted.
    const huge: [129]u8 = @splat(0xab);
    try t.expectError(error.ConstantPagesExhausted, enc.stageConstant(&pages, &owner, &huge));

    // Recycling on an idle GPU restores staging cleanly without extra allocations.
    const pages_before = owner.made;
    pages.recycle();
    var fresh = cache_mod.EncoderCache{};
    const recovered = try fresh.stageConstant(&pages, &owner, &overflow_payload);
    try t.expect(!recovered.hit);
    try t.expectEqual(pages_before, owner.made);
    try t.expectEqualSlices(u8, &overflow_payload, fake.readAt(&pages, recovered.addr, 48));

    // Allocation failure on second page also returns ConstantPagesExhausted cleanly.
    var dry_owner: fake.FakeOwner = .{};
    var dry_pages = try fake.pagesOf(&dry_owner, 128);
    defer dry_pages.deinit();
    dry_owner.fail = true;
    var dry_enc = cache_mod.EncoderCache{};
    const p_a: [48]u8 = @splat(1);
    const p_b: [48]u8 = @splat(2);
    const p_c: [48]u8 = @splat(3);
    _ = try dry_enc.stageConstant(&dry_pages, &dry_owner, &p_a);
    _ = try dry_enc.stageConstant(&dry_pages, &dry_owner, &p_b);
    try t.expectError(error.ConstantPagesExhausted, dry_enc.stageConstant(&dry_pages, &dry_owner, &p_c));
}

fn FakeBufView(comptime T: type, comptime cap: usize) type {
    return struct {
        data: [cap]T = undefined,
        pub fn slice(self: *@This(), comptime U: type, n: u32) []U {
            comptime std.debug.assert(U == T);
            return self.data[0..n];
        }
    };
}

const FakeVerifyModel = struct {
    verify_rows: u32 = 128,
    pos: u32 = 10,
    max_context: u32 = 4096,
    tokens_buf: FakeBufView(u32, 128) = .{},
    positions_buf: FakeBufView(u32, 128) = .{},
    kv_slots_buf: FakeBufView(u32, 128) = .{},
    seq_lens_buf: FakeBufView(u32, 128) = .{},
    tree_masks_buf: FakeBufView([4]u32, 128) = .{},
    conv_windows_buf: FakeBufView([4]u32, 128) = .{},
    scan_steps_buf: FakeBufView(u32, 128) = .{},
    out_tok_buf: FakeBufView(u32, 128) = .{},
    forward_calls: usize = 0,
    last_rows: u32 = 0,
    last_is_tree: bool = false,
    last_slots: u32 = 0,

    fn fillSentinels(self: *@This()) void {
        @memset(&self.tokens_buf.data, 0xdead_beef);
        @memset(&self.positions_buf.data, 0xdead_beef);
        @memset(&self.kv_slots_buf.data, 0xdead_beef);
        @memset(&self.seq_lens_buf.data, 0xdead_beef);
        @memset(&self.tree_masks_buf.data, .{ 0xdead_beef, 0xdead_beef, 0xdead_beef, 0xdead_beef });
        @memset(&self.conv_windows_buf.data, .{ 0xdead_beef, 0xdead_beef, 0xdead_beef, 0xdead_beef });
        @memset(&self.scan_steps_buf.data, 0xdead_beef);
        @memset(&self.out_tok_buf.data, 0xcafe_babe);
    }

    fn expectUntouched(self: *const @This()) !void {
        for (self.tokens_buf.data) |v| try t.expectEqual(@as(u32, 0xdead_beef), v);
        for (self.positions_buf.data) |v| try t.expectEqual(@as(u32, 0xdead_beef), v);
        for (self.kv_slots_buf.data) |v| try t.expectEqual(@as(u32, 0xdead_beef), v);
        for (self.seq_lens_buf.data) |v| try t.expectEqual(@as(u32, 0xdead_beef), v);
        for (self.tree_masks_buf.data) |v| try t.expectEqual([4]u32{ 0xdead_beef, 0xdead_beef, 0xdead_beef, 0xdead_beef }, v);
        for (self.conv_windows_buf.data) |v| try t.expectEqual([4]u32{ 0xdead_beef, 0xdead_beef, 0xdead_beef, 0xdead_beef }, v);
        for (self.scan_steps_buf.data) |v| try t.expectEqual(@as(u32, 0xdead_beef), v);
        try t.expectEqual(@as(usize, 0), self.forward_calls);
    }

    pub fn executeForward(
        self: *@This(),
        rows: u32,
        _: bool,
        _: bool,
        _: bool,
        _: bool,
        is_tree: bool,
        slots_needed: u32,
        _: f64,
    ) !void {
        self.forward_calls += 1;
        self.last_rows = rows;
        self.last_is_tree = is_tree;
        self.last_slots = slots_needed;
        for (0..rows) |r| self.out_tok_buf.data[r] = 1000 + @as(u32, @intCast(r));
    }
};

test "verifyTree caller preflight refuses invalid topology before staging or GPU dispatch" {
    var m: FakeVerifyModel = .{};
    const toks3 = [_]u32{ 11, 22, 33 };
    const bad_cases = [_][]const i32{
        &.{ 0, 0, 1 },
        &.{ -1, -2, 0 },
        &.{ -1, 1, 0 },
        &.{ -1, 2, 1 },
        &.{ -1, 128, 0 },
    };
    for ([_]bool{ true, false }) |is_tree| {
        for (bad_cases) |parents| {
            m.fillSentinels();
            m.forward_calls = 0;
            try t.expectError(error.BadParent, verify_exec.verifyTree(&m, &toks3, parents, is_tree, 0.0));
            try m.expectUntouched();
        }
    }

    var deep_toks: [19]u32 = undefined;
    var deep_parents: [19]i32 = undefined;
    deep_parents[0] = -1;
    for (0..19) |i| deep_toks[i] = @intCast(i + 1);
    for (0..9) |lvl| {
        const parent: i32 = @intCast(if (lvl == 0) 0 else 2 * lvl - 1);
        deep_parents[2 * lvl + 1] = parent;
        deep_parents[2 * lvl + 2] = parent;
    }
    m.fillSentinels();
    m.forward_calls = 0;
    try t.expectError(error.TooManyBranchSlots, verify_exec.verifyTree(&m, &deep_toks, &deep_parents, true, 0.0));
    try m.expectUntouched();

    const ok_toks = [_]u32{ 7, 8, 9, 10, 11 };
    const ok_parents = [_]i32{ -1, 0, 0, 1, 1 };
    m.fillSentinels();
    m.forward_calls = 0;
    const out = try verify_exec.verifyTree(&m, &ok_toks, &ok_parents, true, 0.0);
    try t.expectEqual(@as(usize, 1), m.forward_calls);
    try t.expectEqual(@as(u32, 5), m.last_rows);
    try t.expectEqual(@as(u32, 2), m.last_slots);
    try t.expectEqual(@as(u32, 10), m.positions_buf.data[0]);
    try t.expectEqual(@as(u32, 11), m.positions_buf.data[1]);
    try t.expectEqual(@as(u32, 11), m.positions_buf.data[2]);
    try t.expectEqual(@as(u32, 12), m.positions_buf.data[3]);
    try t.expectEqual(@as(u32, 0b01011), m.tree_masks_buf.data[3][0]);
    try t.expectEqual([4]u32{ 2, 3, 4, 6 }, m.conv_windows_buf.data[3]);
    try t.expectEqual(@as(u32, 1004), out[4]);
}

const TraceEvent = enum { dispatch, commit, wait_ok, wait_timeout, reset_allocator };

const RecordingHooks = struct {
    allow_wait: bool = true,
    events: [32]TraceEvent = undefined,
    event_len: usize = 0,
    waited_values: [8]u64 = undefined,
    wait_count: usize = 0,

    fn push(self: *@This(), ev: TraceEvent) void {
        if (self.event_len < self.events.len) {
            self.events[self.event_len] = ev;
            self.event_len += 1;
        }
    }

    pub fn resetAllocator(self: *@This()) void {
        self.push(.reset_allocator);
    }

    pub fn waitForTick(self: *@This(), tick: u64, _: u64) bool {
        if (!self.allow_wait) {
            self.push(.wait_timeout);
            return false;
        }
        if (self.wait_count < self.waited_values.len) {
            self.waited_values[self.wait_count] = tick;
            self.wait_count += 1;
        }
        self.push(.wait_ok);
        return true;
    }
};

test "metal4 lifecycle drains committed work before surfacing sticky stage_error and recovers cleanly" {
    var owner: fake.FakeOwner = .{};
    var hooks: RecordingHooks = .{};
    var life: lifecycle.State(fake.FakeBuf) = .{};
    life.constants = try fake.pagesOf(&owner, 128);
    owner.fail = true;

    life.prepareCommandBuffer(&hooks);
    var enc = cache_mod.EncoderCache{};
    const p1: [48]u8 = @splat(0x11);
    const p2: [48]u8 = @splat(0x22);
    const p3: [48]u8 = @splat(0x33);

    try t.expect(life.stageConstant(&enc, &owner, 0, &p1) != null);
    if (life.allowsDispatch()) hooks.push(.dispatch);
    try t.expect(life.stageConstant(&enc, &owner, 1, &p2) != null);
    try t.expect(life.stageConstant(&enc, &owner, 2, &p3) == null);
    try t.expect(life.isPoisoned());
    if (life.allowsDispatch()) hooks.push(.dispatch);
    const committed_tick = life.recordCommit();
    hooks.push(.commit);

    try t.expectEqual(@as(u64, 1), committed_tick);
    try t.expectError(error.ConstantPagesExhausted, life.waitIdleWithin(&hooks, 30_000));
    try t.expect(!life.hasPendingWork());
    try t.expect(life.isPoisoned());
    try t.expectEqual(@as(usize, 1), hooks.wait_count);
    try t.expectEqual(@as(u64, 1), hooks.waited_values[0]);
    const want_events = [_]TraceEvent{ .reset_allocator, .dispatch, .commit, .wait_ok };
    try t.expectEqualSlices(TraceEvent, &want_events, hooks.events[0..hooks.event_len]);

    // Poisoned context must stay unusable across subsequent begin/dispatch/wait until explicit recovery.
    life.prepareCommandBuffer(&hooks);
    try t.expect(!life.allowsDispatch());
    try t.expectError(error.ConstantPagesExhausted, life.waitIdleWithin(&hooks, 30_000));
    try t.expectEqual(@as(usize, want_events.len), hooks.event_len);

    // Explicit recovery recycles constants and unlatches once GPU is idle.
    try life.recover(&hooks, 30_000);
    try t.expect(!life.isPoisoned());
    var enc2 = cache_mod.EncoderCache{};
    try t.expect(life.stageConstant(&enc2, &owner, 0, &p3) != null);
    try t.expect(life.allowsDispatch());
    try t.expect(life.teardownConstants(&hooks, 30_000));
}

test "metal4 lifecycle retains stage_error and live constant pages on GPU wait timeout" {
    var owner: fake.FakeOwner = .{};
    var hooks: RecordingHooks = .{ .allow_wait = false };
    var life: lifecycle.State(fake.FakeBuf) = .{};
    life.constants = try fake.pagesOf(&owner, 128);
    owner.fail = true;

    var enc = cache_mod.EncoderCache{};
    const p1: [48]u8 = @splat(0x41);
    const p2: [48]u8 = @splat(0x42);
    const p3: [48]u8 = @splat(0x43);
    try t.expect(life.stageConstant(&enc, &owner, 0, &p1) != null);
    try t.expect(life.stageConstant(&enc, &owner, 1, &p2) != null);
    try t.expect(life.stageConstant(&enc, &owner, 2, &p3) == null);
    _ = life.recordCommit();

    try t.expectError(error.GpuTimeout, life.waitIdleWithin(&hooks, 50));
    try t.expect(life.hasPendingWork());
    try t.expect(life.isPoisoned());
    try t.expectError(error.GpuTimeout, life.recover(&hooks, 50));
    try t.expect(!life.teardownConstants(&hooks, 50));
    try t.expect(life.constants.pages[0] != null);

    hooks.allow_wait = true;
    try life.recover(&hooks, 50);
    try t.expect(!life.hasPendingWork());
    try t.expect(!life.isPoisoned());
    try t.expect(life.teardownConstants(&hooks, 50));
    try t.expect(life.constants.pages[0] == null);
}

const FakeDeinit = struct {
    freed: usize = 0,
    pub fn deinit(self: *@This()) void {
        self.freed += 1;
    }
};

const FakeSharedBuf = struct {
    ptr: [*]u8,
    len: usize,
};

const FakeOwnerContext = struct {
    life: lifecycle.State(fake.FakeBuf) = .{},
    hooks: RecordingHooks = .{},
    handles_released: usize = 0,

    const CtxHooks = struct {
        self: *FakeOwnerContext,
        pub fn resetAllocator(h: @This()) void {
            h.self.hooks.resetAllocator();
        }
        pub fn waitForTick(h: @This(), tick: u64, timeout_ms: u64) bool {
            return h.self.hooks.waitForTick(tick, timeout_ms);
        }
        pub fn releaseHandles(h: @This()) void {
            h.self.handles_released += 1;
        }
    };

    pub fn ensureDrained(self: *@This(), timeout_ms: u64) bool {
        return self.life.ensureDrained(CtxHooks{ .self = self }, timeout_ms);
    }

    pub fn canReset(self: *const @This()) bool {
        return self.life.canReset();
    }

    pub fn deinit(self: *@This()) void {
        _ = owner_life.deinitContext(&self.life, CtxHooks{ .self = self }, 50);
    }
};

const FakeOwnerModel = struct {
    const Arch = enum { qwen, nemotron_h };
    const Cfg = struct { arch: Arch = .nemotron_h, is_lfm: bool = true };

    ctx: *FakeOwnerContext,
    c: Cfg = .{},
    gdn_state_buf: FakeSharedBuf,
    gdn_hist_buf: FakeSharedBuf,
    gdn_hist_alt_buf: FakeSharedBuf,
    mamba_state_buf: FakeSharedBuf,
    mamba_hist_buf: FakeSharedBuf,
    mamba_hist_alt_buf: FakeSharedBuf,
    lfm_hist_buf: FakeSharedBuf,
    pos: u32 = 42,
    reset_owed: bool = false,
    scratch_freed: usize = 0,
    fence: FakeDeinit = .{},
    p: FakeDeinit = .{},
    w: FakeDeinit = .{},

    pub fn freeScratch(self: *@This()) void {
        self.scratch_freed += 1;
    }

    pub fn deinit(self: *@This()) void {
        _ = owner_life.deinitModel(self, 50);
    }
};

const FakeEngineOwner = struct {
    const FakeAlloc = struct {
        destroyed: usize = 0,
        pub fn destroy(self: *@This(), _: anytype) void {
            self.destroyed += 1;
        }
    };

    a: FakeAlloc = .{},
    ctx: *FakeOwnerContext,
    vision: ?FakeDeinit = .{},
    fork_engine: ?FakeDeinit = .{},
    dflash_dec: ?FakeDeinit = .{},
    dflash: ?FakeDeinit = .{},
    ergo_dspark: ?FakeDeinit = .{},
    cross_dec: ?FakeDeinit = .{},
    cross_model: ?FakeDeinit = .{},
    copy_dec: FakeDeinit = .{},
    model: *FakeOwnerModel,
    tok: FakeDeinit = .{},
};

test "owner lifecycle blocks reset, Model.deinit, mlxtf_free, and Context.deinit until GPU drain completes" {
    var page_owner: fake.FakeOwner = .{};
    var ctx: FakeOwnerContext = .{ .hooks = .{ .allow_wait = false } };
    ctx.life.constants = try fake.pagesOf(&page_owner, 128);
    page_owner.fail = true;

    var gdn_s: [8]u8 = @splat(0x5a);
    var gdn_h: [8]u8 = @splat(0x5b);
    var gdn_ha: [8]u8 = @splat(0x5c);
    var m_s: [8]u8 = @splat(0x5d);
    var m_h: [8]u8 = @splat(0x5e);
    var m_ha: [8]u8 = @splat(0x5f);
    var lfm_h: [8]u8 = @splat(0x60);

    var model: FakeOwnerModel = .{
        .ctx = &ctx,
        .gdn_state_buf = .{ .ptr = &gdn_s, .len = gdn_s.len },
        .gdn_hist_buf = .{ .ptr = &gdn_h, .len = gdn_h.len },
        .gdn_hist_alt_buf = .{ .ptr = &gdn_ha, .len = gdn_ha.len },
        .mamba_state_buf = .{ .ptr = &m_s, .len = m_s.len },
        .mamba_hist_buf = .{ .ptr = &m_h, .len = m_h.len },
        .mamba_hist_alt_buf = .{ .ptr = &m_ha, .len = m_ha.len },
        .lfm_hist_buf = .{ .ptr = &lfm_h, .len = lfm_h.len },
    };
    var engine: FakeEngineOwner = .{ .ctx = &ctx, .model = &model };

    var enc = cache_mod.EncoderCache{};
    const p1: [48]u8 = @splat(0x11);
    const p2: [48]u8 = @splat(0x22);
    const p3: [48]u8 = @splat(0x33);
    try t.expect(ctx.life.stageConstant(&enc, &page_owner, 0, &p1) != null);
    try t.expect(ctx.life.stageConstant(&enc, &page_owner, 1, &p2) != null);
    try t.expect(ctx.life.stageConstant(&enc, &page_owner, 2, &p3) == null);
    _ = ctx.life.recordCommit();

    try t.expectError(error.GpuTimeout, ctx.life.waitIdleWithin(&ctx.hooks, 50));
    try t.expect(!owner_life.resetModel(&model));
    try t.expectEqual(@as(u32, 42), model.pos);
    try t.expectEqual(@as(u8, 0x5a), gdn_s[0]);
    try t.expectEqual(@as(u8, 0x5d), m_s[0]);
    try t.expectEqual(@as(u8, 0x60), lfm_h[0]);

    try t.expect(!owner_life.deinitModel(&model, 50));
    try t.expect(!owner_life.deinitEngine(&engine, 50));
    try t.expect(!owner_life.deinitContext(&ctx.life, FakeOwnerContext.CtxHooks{ .self = &ctx }, 50));
    try t.expectEqual(@as(usize, 0), model.scratch_freed);
    try t.expectEqual(@as(usize, 0), model.fence.freed);
    try t.expectEqual(@as(usize, 0), model.p.freed);
    try t.expectEqual(@as(usize, 0), model.w.freed);
    try t.expectEqual(@as(usize, 0), engine.vision.?.freed);
    try t.expectEqual(@as(usize, 0), engine.a.destroyed);
    try t.expectEqual(@as(usize, 0), ctx.handles_released);
    try t.expect(ctx.life.constants.pages[0] != null);

    // Once GPU drains, waitIdle returns sticky stage_error: reset stays blocked while teardown succeeds.
    ctx.hooks.allow_wait = true;
    try t.expectError(error.ConstantPagesExhausted, ctx.life.waitIdleWithin(&ctx.hooks, 50));
    try t.expect(!ctx.life.hasPendingWork());
    try t.expect(ctx.life.isPoisoned());
    try t.expect(!owner_life.resetModel(&model));
    try t.expectEqual(@as(u32, 42), model.pos);

    try t.expect(owner_life.deinitEngine(&engine, 50));
    try t.expectEqual(@as(usize, 1), model.scratch_freed);
    try t.expectEqual(@as(usize, 1), model.fence.freed);
    try t.expectEqual(@as(usize, 1), model.p.freed);
    try t.expectEqual(@as(usize, 1), model.w.freed);
    try t.expectEqual(@as(usize, 1), engine.vision.?.freed);
    try t.expectEqual(@as(usize, 1), engine.tok.freed);
    try t.expectEqual(@as(usize, 1), engine.a.destroyed);
    try t.expectEqual(@as(usize, 1), ctx.handles_released);
    try t.expect(ctx.life.constants.pages[0] == null);

    // Separate recovery path: after explicit recover(), resetModel succeeds and zeroes shared state.
    page_owner.fail = false;
    ctx.life.constants = try fake.pagesOf(&page_owner, 128);
    try ctx.life.recover(&ctx.hooks, 50);
    try t.expect(owner_life.resetModel(&model));
    try t.expectEqual(@as(u32, 0), model.pos);
    try t.expectEqual(@as(u8, 0), gdn_s[0]);
    try t.expectEqual(@as(u8, 0), m_s[0]);
    try t.expectEqual(@as(u8, 0), lfm_h[0]);
    try t.expect(ctx.life.teardownConstants(&ctx.hooks, 50));
}
