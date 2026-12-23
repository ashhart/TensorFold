//! Failure-injection host tests proving shared side-stream work is always joined or drained on error exits.
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const shape = @import("cuda_shape.zig");

const S = shape.flashnext;
const batch = @import("cuda_batch.zig").NS(S);
const moe_native = @import("cuda_moe_native.zig").NS(S);
const parts = @import("cuda_batch_state.zig").NS(S);
const side_mod = @import("cuda_batch_side.zig").NS(S);
const mixed = @import("cuda_mixed_experts.zig").NS(S);
const wt = @import("cuda_prompt_wt.zig").NS(S);
const load = @import("cuda_prompt_load.zig").NS(S);

const main_stream_ptr: usize = 0x1010;
const side_stream_ptr: usize = 0x1020;
const fork_event_ptr: usize = 0x2010;
const join_event_ptr: usize = 0x2020;

const Hook = struct {
    var side_launches: usize = 0;
    var side_pending: bool = false;
    var fork_recorded: usize = 0;
    var join_recorded: usize = 0;
    var join_recorded_at: usize = 0;
    var main_join_waits: usize = 0;
    var main_joined_at: usize = 0;
    var side_syncs: usize = 0;
    var main_syncs: usize = 0;
    var fail_topk: bool = false;
    var fail_side_launch_at: ?usize = null;
    var fail_routed_launch: bool = false;
    var fail_join_record: bool = false;
    var fail_join_wait: bool = false;

    fn reset() void {
        side_launches = 0;
        side_pending = false;
        fork_recorded = 0;
        join_recorded = 0;
        join_recorded_at = 0;
        main_join_waits = 0;
        main_joined_at = 0;
        side_syncs = 0;
        main_syncs = 0;
        fail_topk = false;
        fail_side_launch_at = null;
        fail_routed_launch = false;
        fail_join_record = false;
        fail_join_wait = false;
    }

    fn captureStatus(_: abi.Stream, out: *abi.CaptureStatus) callconv(.c) abi.Result {
        out.* = .none;
        return 0;
    }

    fn eventRecord(ev: abi.Event, st: abi.Stream) callconv(.c) abi.Result {
        const eid = @intFromPtr(ev.?);
        const sid = @intFromPtr(st.?);
        if (eid == fork_event_ptr and sid == main_stream_ptr) {
            fork_recorded += 1;
            return 0;
        }
        if (eid == join_event_ptr and sid == side_stream_ptr) {
            if (fail_join_record) return abi.error_not_ready;
            join_recorded += 1;
            join_recorded_at = side_launches;
            return 0;
        }
        return 0;
    }

    fn streamWaitEvent(st: abi.Stream, ev: abi.Event, _: c_uint) callconv(.c) abi.Result {
        const sid = @intFromPtr(st.?);
        const eid = @intFromPtr(ev.?);
        if (sid == main_stream_ptr and eid == join_event_ptr) {
            if (fail_join_wait) return abi.error_not_ready;
            main_join_waits += 1;
            main_joined_at = join_recorded_at;
            return 0;
        }
        return 0;
    }

    fn launchKernel(
        _: abi.Function,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        st: abi.Stream,
        _: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) abi.Result {
        const sid = @intFromPtr(st.?);
        if (sid == side_stream_ptr) {
            const next = side_launches + 1;
            if (fail_side_launch_at) |target| if (next == target) return abi.error_not_ready;
            side_launches = next;
            side_pending = true;
            return 0;
        }
        if (sid == main_stream_ptr and fail_routed_launch) return abi.error_not_ready;
        return 0;
    }

    fn streamSync(st: abi.Stream) callconv(.c) abi.Result {
        const sid = @intFromPtr(st.?);
        if (sid == side_stream_ptr) {
            side_syncs += 1;
            side_pending = false;
            return 0;
        }
        if (sid == main_stream_ptr) {
            main_syncs += 1;
            if (main_join_waits > 0 and main_joined_at == side_launches) side_pending = false;
            return 0;
        }
        return 0;
    }

    fn ctxSync() callconv(.c) abi.Result {
        side_pending = false;
        return 0;
    }

    fn errorName(_: abi.Result, out: *?[*:0]const u8) callconv(.c) abi.Result {
        out.* = "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES";
        return 0;
    }

    fn errorString(_: abi.Result, out: *?[*:0]const u8) callconv(.c) abi.Result {
        out.* = "injected";
        return 0;
    }
};

const FakeGlue = struct {
    d: *const cuda.Driver,

    pub fn sharedSwiGLU(self: FakeGlue, st: cuda.Stream, _: u64, _: u64, _: u64, _: usize, _: usize) !void {
        var a: cuda.Args = .{};
        try cuda.launch.launch(.{ .d = self.d, .handle = @ptrFromInt(0x301) }, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, st, &a);
    }

    pub fn sharedScatter(self: FakeGlue, st: cuda.Stream, _: u64, _: u64, _: usize, _: usize, _: usize) !void {
        var a: cuda.Args = .{};
        try cuda.launch.launch(.{ .d = self.d, .handle = @ptrFromInt(0x302) }, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, st, &a);
    }
};

const FakeTri = struct {
    d: *const cuda.Driver,
    own: ?FakeGlue,

    pub fn routerMany(_: FakeTri, _: u64, _: u64, _: u64, _: usize, _: usize) !void {}

    pub fn topkMany(self: FakeTri, _: u64, _: u64, _: u64, _: usize, _: usize) !void {
        if (Hook.fail_topk) return self.d.result(701);
    }
};

const Rig = struct {
    d: cuda.Driver,
    k: parts.Kernels,
    s: parts.Scratch,
    lw: load.Layer,

    fn init(r: *Rig) void {
        const f = struct {
            fn of(d: *const cuda.Driver, id: usize) cuda.Function {
                return .{ .d = d, .handle = @ptrFromInt(id) };
            }
        }.of;
        @memset(std.mem.asBytes(&r.d), 0);
        r.d.api.cuStreamIsCapturing = Hook.captureStatus;
        r.d.api.cuEventRecord = Hook.eventRecord;
        r.d.api.cuStreamWaitEvent = Hook.streamWaitEvent;
        r.d.api.cuLaunchKernel = Hook.launchKernel;
        r.d.api.cuStreamSynchronize = Hook.streamSync;
        r.d.api.cuCtxSynchronize = Hook.ctxSync;
        r.d.api.cuGetErrorName = Hook.errorName;
        r.d.api.cuGetErrorString = Hook.errorString;

        @memset(std.mem.asBytes(&r.k), 0);
        r.k.forms = .{};
        r.k.native_lane.fns = @splat(@splat(f(&r.d, 0x401)));
        r.k.native_lane.f32_fns = @splat(@splat(f(&r.d, 0x402)));
        r.k.native_lane.reduce = @splat(f(&r.d, 0x403));
        r.k.native_lane.half = @splat(@splat(@splat(f(&r.d, 0x404))));
        r.k.native_lane.quarter = @splat(@splat(f(&r.d, 0x405)));
        r.k.native_lane.shared_down = @splat(f(&r.d, 0x406));
        r.k.native_lane.shared_down_fp4 = @splat(f(&r.d, 0x407));
        r.k.native_lane.many = @splat(f(&r.d, 0x408));
        r.k.native_lane.fuse_s = @splat(@splat(@splat(f(&r.d, 0x409))));
        r.k.router.plan_small = f(&r.d, 0x501);
        r.k.router.plan_wm = f(&r.d, 0x502);
        r.k.router.plan_rank = f(&r.d, 0x503);
        r.k.router.plan_offsets = f(&r.d, 0x504);
        r.k.router.plan_scatter = f(&r.d, 0x505);
        for (&r.k.fp8.fns, 0..) |*set, i| {
            for (set, 0..) |*fn_slot, j| fn_slot.* = f(&r.d, 0x600 + i * 3 + j);
        }
        r.k.fp8.resident = @splat(@splat(std.math.maxInt(usize)));

        @memset(std.mem.asBytes(&r.s), 0);
        r.s.cap = 64;
        r.s.slots = wt.slots;
        r.s.mixed = 0x10000;
        r.s.router_l = 0x20000;
        r.s.picks = 0x30000;
        r.s.wts = 0x40000;
        r.s.members = 0x50000;
        r.s.items = 0x60000;
        r.s.counts = 0x70000;
        r.s.rank = 0x80000;
        r.s.hist = 0x90000;
        r.s.moe_act = 0xa0000;
        r.s.shared_gate = 0xb0000;
        r.s.shared_up = 0xc0000;
        r.s.shared_act = 0xd0000;
        r.s.shared_out = 0xe0000;
        r.s.native_part = 0xf0000;
        r.s.y = 0x100000;
        r.s.side = .{
            .stream = .{ .d = &r.d, .handle = @ptrFromInt(side_stream_ptr) },
            .fork = .{ .d = &r.d, .handle = @ptrFromInt(fork_event_ptr) },
            .join = .{ .d = &r.d, .handle = @ptrFromInt(join_event_ptr) },
        };

        @memset(std.mem.asBytes(&r.lw), 0);
        var native: mixed.Owned = undefined;
        @memset(std.mem.asBytes(&native), 0);
        native.world = 1;
        native.rank = 0;
        native.shared_width = wt.moe_w;
        native.experts = .{
            .format = .fp8g,
            .up = .{ .d = &r.d, .ptr = 0x200000, .len = 64 },
            .down = .{ .d = &r.d, .ptr = 0x210000, .len = 64 },
            .up_scale = .{ .d = &r.d, .ptr = 0x220000, .len = 64 },
            .down_scale = .{ .d = &r.d, .ptr = 0x230000, .len = 64 },
            .width = wt.moe_w,
            .dims = wt.dims,
            .count = wt.experts_n,
            .first = 0,
        };
        const w_gu: cuda.qmmf.Weight = .{ .mode = .bf16, .codes = 0x300000, .scales = 0, .n = wt.moe_w, .k = wt.dims, .npad = wt.moe_w };
        const w_dn: cuda.qmmf.Weight = .{ .mode = .bf16, .codes = 0x310000, .scales = 0, .n = wt.dims, .k = wt.moe_w, .npad = wt.dims };
        native.shared[0].native = w_gu;
        native.shared[1].native = w_gu;
        native.shared[2].native = w_dn;
        r.lw.native_experts = native;
    }

    fn pass(r: *Rig) batch.Pass(FakeTri) {
        return .{
            .gpa = std.testing.allocator,
            .io = undefined,
            .stream = .{ .d = &r.d, .handle = @ptrFromInt(main_stream_ptr) },
            .tri = .{ .d = &r.d, .own = .{ .d = &r.d } },
            .k = &r.k,
            .s = &r.s,
            .m = undefined,
            .seq = undefined,
            .hooks = undefined,
            .rows = 8,
        };
    }
};

test "Flash Next FP8 switch: moeBlockKeep joins side stream on top-k, partial side launch, routed, and event failures" {
    const t = std.testing;
    var rig: Rig = undefined;
    rig.init();

    // 1. Happy path joins once without synchronous side drain.
    Hook.reset();
    var p = rig.pass();
    try p.moeBlockKeep(&rig.lw, .{});
    try t.expect(Hook.side_launches >= 4);
    try t.expectEqual(@as(usize, 1), Hook.main_join_waits);
    try t.expectEqual(@as(usize, 0), Hook.side_syncs);
    try p.stream.synchronize();
    try t.expect(!Hook.side_pending);

    // 2. Non-sticky launch error (701) on top-k after full side-stream submission must join before return.
    Hook.reset();
    Hook.fail_topk = true;
    p = rig.pass();
    try t.expectError(error.CudaFailed, p.moeBlockKeep(&rig.lw, .{}));
    try t.expect(Hook.side_launches >= 4);
    try t.expectEqual(@as(usize, 1), Hook.main_join_waits);
    try p.stream.synchronize();
    try t.expect(!Hook.side_pending);

    // 3. Failure partway through shared.launch before join event record must record join and wait on main.
    Hook.reset();
    Hook.fail_side_launch_at = 3;
    p = rig.pass();
    try t.expectError(error.NotReady, p.moeBlockKeep(&rig.lw, .{}));
    try t.expectEqual(@as(usize, 2), Hook.side_launches);
    try t.expectEqual(@as(usize, 1), Hook.join_recorded);
    try t.expectEqual(@as(usize, 2), Hook.join_recorded_at);
    try t.expectEqual(@as(usize, 1), Hook.main_join_waits);
    try p.stream.synchronize();
    try t.expect(!Hook.side_pending);

    // 4. Routed-expert failure inside moe_native.run after pre_side handoff must still join side stream.
    Hook.reset();
    Hook.fail_routed_launch = true;
    p = rig.pass();
    try t.expectError(error.NotReady, p.moeBlockKeep(&rig.lw, .{}));
    try t.expect(Hook.side_launches >= 4);
    try t.expectEqual(@as(usize, 1), Hook.main_join_waits);
    try p.stream.synchronize();
    try t.expect(!Hook.side_pending);

    // 5. Event record failure on side stream falls back directly to synchronous side-stream drain.
    Hook.reset();
    Hook.fail_join_record = true;
    p = rig.pass();
    try t.expectError(error.NotReady, p.moeBlockKeep(&rig.lw, .{}));
    try t.expect(Hook.side_launches >= 4);
    try t.expectEqual(@as(usize, 1), Hook.side_syncs);
    try t.expect(!Hook.side_pending);

    // 6. Main-stream join wait failure during error recovery falls back to synchronous side-stream drain.
    Hook.reset();
    Hook.fail_topk = true;
    Hook.fail_join_wait = true;
    p = rig.pass();
    try t.expectError(error.CudaFailed, p.moeBlockKeep(&rig.lw, .{}));
    try t.expectEqual(@as(usize, 1), Hook.side_syncs);
    try t.expect(!Hook.side_pending);

    // 7. Direct moe_native.run fork (pre_side == null) joins side stream if routed launch fails.
    Hook.reset();
    Hook.fail_routed_launch = true;
    p = rig.pass();
    const plan: cuda.grouped.Plan = .{ .members = rig.s.members, .items = rig.s.items, .counts = rig.s.counts, .rank = rig.s.rank, .hist = rig.s.hist };
    try t.expectError(error.NotReady, moe_native.run(&p, &rig.lw.native_experts.?, 8, 8 * wt.slots, plan, null));
    try t.expect(Hook.side_launches >= 4);
    try t.expectEqual(@as(usize, 1), Hook.main_join_waits);
    try p.stream.synchronize();
    try t.expect(!Hook.side_pending);
}
