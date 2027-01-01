//! Wave 2 LaneHost Issue 4 tests: salted prefix reuse, partial-overlap slice-injection, and tenant isolation.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const mk = @import("mongrelkv");
const pc = api.prompt_cache;
const testing = std.testing;

const Collect = struct {
    done: std.atomic.Value(bool) = .init(false),
    reason: ?api.Reason = null,
    fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        if (ev.* == .finished) {
            s.reason = ev.finished.reason;
            s.done.store(true, .release);
        }
    }
    fn wait(s: *@This()) void {
        while (!s.done.load(.acquire)) std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
};

const SliceCtrl = struct {
    gpa: std.mem.Allocator,
    staged_calls: u32 = 0,
    slice_calls: u32 = 0,
    last_src_start: u32 = 0,
    last_load_tokens: u32 = 0,
    last_delta_pos: i64 = 0,
    dropped_calls: u32 = 0,
    fn of(ctx: *anyopaque) *@This() {
        return @ptrCast(@alignCast(ctx));
    }
    fn stage(ctx: *anyopaque, page: *const mk.StagedPage) anyerror!api.MemorySnapHandle {
        const self = of(ctx);
        self.staged_calls += 1;
        const end_pos = page.pos_offset + page.n_tokens;
        const kept = try self.gpa.create(std.ArrayList(u32));
        kept.* = .empty;
        for (0..end_pos) |i| try kept.append(self.gpa, @intCast((i + 1) % lanes.fake.vocab));
        return .{ .saved = kept, .at = end_pos };
    }
    fn stageSlice(
        ctx: *anyopaque,
        _: *const mk.StagedPage,
        base_saved: *anyopaque,
        plan: mk.MkkvOverlapPlan,
    ) anyerror!api.MemorySnapHandle {
        const self = of(ctx);
        const base: *const std.ArrayList(u32) = @ptrCast(@alignCast(base_saved));
        if (base.items.len != plan.dst_token_start) return error.GeometryMismatch;
        self.slice_calls += 1;
        self.last_src_start = plan.src_token_start;
        self.last_load_tokens = plan.load_tokens;
        self.last_delta_pos = plan.delta_pos;
        const kept = try self.gpa.create(std.ArrayList(u32));
        kept.* = .empty;
        for (0..plan.end_token) |i| try kept.append(self.gpa, @intCast((i + 1) % lanes.fake.vocab));
        return .{ .saved = kept, .at = plan.end_token };
    }
    fn drop(ctx: *anyopaque, saved: *anyopaque) void {
        const self = of(ctx);
        self.dropped_calls += 1;
        const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        kept.deinit(self.gpa);
        self.gpa.destroy(kept);
    }
    fn controller(self: *@This()) api.MongrelKvController {
        return .{
            .ctx = self,
            .arch = .gemma4,
            .stageAndBuild = stage,
            .stageAndBuildSlice = stageSlice,
            .dropSnap = drop,
        };
    }
};

const FakeSnaps = struct {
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

test "mongrelkv: Issue 4 isolated salted prefix reuse, partial-overlap slice-injection, and tenant isolation" {
    const gpa = testing.allocator;

    var fake_be: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4 };
    defer fake_be.deinit();
    var clk: lanes.fake.FixedClock = .{};
    var lane_cfg = try lanes.Config.init(gpa, .{ .exact_width = 8 }, 2, 0);
    defer lane_cfg.deinit(gpa);
    var core_eng = lanes.Engine.init(gpa, &lane_cfg, fake_be.stepped(), clk.clock());
    defer core_eng.deinit();

    var store = pc.Store.init(gpa, .{ .ptr = &fake_be, .vtable = &.{
        .bytes = FakeSnaps.bytes,
        .save = FakeSnaps.save,
        .restore = FakeSnaps.restore,
        .drop = FakeSnaps.drop,
    } }, .{ .min_gap = 4, .min_prompt = 0 }, 1 << 20);
    defer store.deinit();

    var ctrl: SliceCtrl = .{ .gpa = gpa };
    var host = api.LaneHost.init(gpa, testing.io, &core_eng, .{
        .lanes = 2,
        .context_window = 256,
        .prompt_cache = true,
        .cache_salt = true,
        .mongrel_kv_arch = .gemma4,
    });
    host.cache = &store;
    host.mem_ops.mongrel_kv = ctrl.controller();
    try host.start();
    defer host.stop();

    // Complete pure-attention MKKV page (pos_offset=0, n_tokens=8), tenant A salted.
    var page_a: mk.StagedPage = .{
        .format = .mkkv,
        .payload = .{ .mkkv = .{ .n_tokens = 8, .is_sparse_global_only = false, .has_local_swa_layers = false } },
        .n_tokens = 8,
        .pos_offset = 0,
        .captured_token_origin = 0,
        .is_sparse_global_only = false,
        .cache_salt = @splat('a'),
    };
    const prompt_t1 = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    const key_a_full = [_]u32{ 0x8000_00AA, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17 };
    const req_a1: api.Request = .{
        .prompt = &prompt_t1,
        .cache_key = &key_a_full,
        .history_len = 12,
        .salted = true,
        .cache_salt = 0xAA,
        .max_tokens = 2,
        .drafts = false,
        .mongrel_kv = &page_a,
        .mongrel_kv_disable_cache_write = false,
    };
    var c1: Collect = .{};
    try host.engine().submit(70, &req_a1, .{ .ctx = &c1, .event = Collect.event });
    c1.wait();
    try testing.expect(c1.reason == .length or c1.reason == .stop);
    try testing.expectEqual(@as(u32, 1), ctrl.staged_calls);
    try testing.expectEqual(@as(u32, 0), ctrl.slice_calls);

    // Partial-overlap MKKV page for tenant A: pos_offset=4, origin=4 (delta_pos=0) over cached prefix.
    var page_overlap = page_a;
    page_overlap.pos_offset = 4;
    page_overlap.captured_token_origin = 4;
    page_overlap.n_tokens = 16;
    page_overlap.payload.mkkv.n_tokens = 16;
    const key_a_overlap = [_]u32{
        0x8000_00AA, 1,  2,  3,  4,  5,  6,  7,  10, 11, 12,
        13,          14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    };
    const prompt_t2 = [_]u32{ 22, 23 };
    const req_a2: api.Request = .{
        .prompt = &prompt_t2,
        .cache_key = &key_a_overlap,
        .salted = true,
        .cache_salt = 0xAA,
        .max_tokens = 2,
        .drafts = false,
        .mongrel_kv = &page_overlap,
        .mongrel_kv_disable_cache_write = false,
    };
    var c2: Collect = .{};
    try host.engine().submit(71, &req_a2, .{ .ctx = &c2, .event = Collect.event });
    c2.wait();
    try testing.expect(c2.reason == .length or c2.reason == .stop);
    try testing.expectEqual(@as(u32, 1), ctrl.slice_calls);
    try testing.expectEqual(@as(u32, 1), ctrl.staged_calls);
    try testing.expectEqual(@as(i64, 0), ctrl.last_delta_pos);
    try testing.expect(ctrl.last_src_start > 0 and ctrl.last_load_tokens > 0);
    try testing.expectEqual(@as(u32, 16), ctrl.last_src_start + ctrl.last_load_tokens);

    // Non-zero delta_pos (pos_offset=4, origin=2) fails closed during overlap planning.
    var page_shifted = page_overlap;
    page_shifted.captured_token_origin = 2;
    const req_shifted: api.Request = .{
        .prompt = &prompt_t2,
        .cache_key = &key_a_overlap,
        .salted = true,
        .cache_salt = 0xAA,
        .max_tokens = 2,
        .drafts = false,
        .mongrel_kv = &page_shifted,
        .mongrel_kv_disable_cache_write = false,
    };
    var c_shift: Collect = .{};
    try host.engine().submit(73, &req_shifted, .{ .ctx = &c_shift, .event = Collect.event });
    c_shift.wait();
    try testing.expectEqual(api.Reason.failed, c_shift.reason.?);

    // Different tenant B (salt 0xBB) with identical tokens must not reuse tenant A's cached prefix.
    var key_b = key_a_overlap;
    key_b[0] = 0x8000_00BB;
    const req_b: api.Request = .{
        .prompt = &prompt_t2,
        .cache_key = &key_b,
        .salted = true,
        .cache_salt = 0xBB,
        .max_tokens = 2,
        .drafts = false,
        .mongrel_kv = &page_overlap,
        .mongrel_kv_disable_cache_write = false,
    };
    var c3: Collect = .{};
    try host.engine().submit(72, &req_b, .{ .ctx = &c3, .event = Collect.event });
    c3.wait();
    try testing.expect(c3.reason == .length or c3.reason == .stop);
    try testing.expectEqual(@as(u32, 1), ctrl.slice_calls);
    try testing.expectEqual(@as(u32, 2), ctrl.staged_calls);
}
