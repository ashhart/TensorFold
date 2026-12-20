//! Wave 45B: 2-stream HIP Graph DAG Fork/Join (`Mixer || Routed MoE`) and parallel dual-rank graph launcher.
const std = @import("std");
const hip_api = @import("hip_api.zig");
const types = @import("hip_types.zig");

/// 4 MiB disjoint MoE split-K F32 partial buffer (covers M <= 64 for Nano 1.88 MiB & Flash 3.75 MiB).
pub const moe_partial_bytes: usize = 4 * 1024 * 1024;
/// 64 KiB disjoint MoE split-K atomic completion counter buffer (zeroed once at init).
pub const moe_sk_done_bytes: usize = 64 * 1024;

pub fn moePartialBytesNeeded(rows: usize, topk: usize, sk: usize, latent: usize) usize {
    return rows * topk * sk * latent * @sizeOf(f32);
}

/// Creates per-rank auxiliary stream and fork/join events for intra-graph 2-stream DAG overlap.
pub fn initRankDag(hip: *const hip_api.Hip, rk: anytype) !void {
    rk.aux_stream = try hip.createStream();
    rk.dag_fork_ev = try hip.createEvent();
    rk.dag_join_ev = try hip.createEvent();
}

/// Allocates disjoint `moe_split_partial_f32` (4 MiB) and zeroed `moe_sk_done_cnt` (64 KiB) per rank.
pub fn allocRankDagBufs(eng: anytype) !void {
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        rk.moe_split_partial_f32 = try rk.trackAlloc(&eng.hip, moe_partial_bytes);
        rk.moe_sk_done_cnt = try rk.trackAlloc(&eng.hip, moe_sk_done_bytes);
        try eng.hip.zero(rk.moe_sk_done_cnt, moe_sk_done_bytes);
    }
}

/// Destroys per-rank auxiliary stream and fork/join events.
pub fn deinitRankDag(hip: *const hip_api.Hip, rk: anytype) void {
    hip.destroyEvent(rk.dag_fork_ev);
    hip.destroyEvent(rk.dag_join_ev);
    hip.destroyStream(rk.aux_stream);
    rk.dag_fork_ev = null;
    rk.dag_join_ev = null;
    rk.aux_stream = null;
}

/// True iff Mixer and Routed MoE are buffer-disjoint in graph capture (idx_scores & wy_scratch alias moe_inter).
pub fn canDagOverlap(
    eng: anytype,
    rk: anytype,
    moe: *const types.MoeWeights,
    rows: i32,
    is_gdp: bool,
    mixer_uses_moe_inter: bool,
) bool {
    if (!eng.policy.dag_overlap or !eng.capturing_graph) return false;
    // Silicon-filtered: 2-stream DAG wins -0.71 ms/rd on B=1 (M=1..6), stalls x8 draft (M=8) & verify (M=24).
    if (rows < 1 or rows > 6) return false;
    if (rk.aux_stream == null or rk.dag_fork_ev == null or rk.dag_join_ev == null) return false;
    if (rk.moe_split_partial_f32 == 0 or rk.moe_sk_done_cnt == 0) return false;
    if (eng.expert_format == .exl3_tiered) return false;
    if (moe.down_proj.i8w32_w != 0 or moe.down_proj.exl3_k2 != 0 or moe.down_proj.q_bits != 0 or
        moe.down_proj.w != 0 or moe.down_proj.bf16_w == 0) return false;
    if (mixer_uses_moe_inter) return false;
    return is_gdp or eng.capture_skip_dsa_indexer;
}

/// Runs coalesced Mixer (rk.stream) || Routed MoE (rk.aux_stream) via HIP graph fork/join when disjoint.
pub fn runCoalMoeDag(
    eng: anytype,
    rk: anytype,
    moe: *const types.MoeWeights,
    rows: i32,
    is_gdp: bool,
    mixer_uses_moe_inter: bool,
    ctx: anytype,
    comptime mixer_fn: anytype,
    comptime moe_fn: anytype,
) !void {
    if (!canDagOverlap(eng, rk, moe, rows, is_gdp, mixer_uses_moe_inter)) {
        try mixer_fn(ctx);
        try moe_fn(ctx);
        return;
    }
    try eng.hip.recordEvent(rk.dag_fork_ev, rk.stream);
    try eng.hip.streamWaitEvent(rk.aux_stream, rk.dag_fork_ev);
    {
        const saved_stream = rk.stream;
        const saved_part = rk.split_partial_f32;
        const saved_done = rk.sk_done_cnt;
        const saved_dq_src = rk.dense_q_src;
        const saved_dq_mode = rk.dense_q_mode;
        const saved_dq_rows = rk.dense_q_rows;
        const saved_dq_cols = rk.dense_q_cols;
        rk.stream = rk.aux_stream;
        rk.split_partial_f32 = rk.moe_split_partial_f32;
        rk.sk_done_cnt = rk.moe_sk_done_cnt;
        defer {
            rk.stream = saved_stream;
            rk.split_partial_f32 = saved_part;
            rk.sk_done_cnt = saved_done;
            rk.dense_q_src = saved_dq_src;
            rk.dense_q_mode = saved_dq_mode;
            rk.dense_q_rows = saved_dq_rows;
            rk.dense_q_cols = saved_dq_cols;
        }
        try moe_fn(ctx);
        try eng.hip.recordEvent(rk.dag_join_ev, rk.aux_stream);
    }
    try mixer_fn(ctx);
    try eng.hip.streamWaitEvent(rk.stream, rk.dag_join_ev);
}

/// Persistent rank-1 helper thread pinned to Device 1 so TP2 `hipGraphLaunch` kicks both GPUs with <1 us skew.
pub const DualRankLauncher = struct {
    const SetDevFn = *const fn (?*const anyopaque, hip_api.HipDevice) c_int;
    const LaunchFn = *const fn (?*const anyopaque, hip_api.HipGraphExec, hip_api.HipStream) c_int;

    ctx: ?*const anyopaque = null,
    set_dev_fn: ?SetDevFn = null,
    launch_fn: ?LaunchFn = null,
    dev1: hip_api.HipDevice = 0,
    stream1: hip_api.HipStream = null,
    exec1: hip_api.HipGraphExec = null,
    err1: c_int = 0,
    req_seq: std.atomic.Value(u64) = .init(0),
    done_seq: std.atomic.Value(u64) = .init(0),
    ready: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(u32) = .init(0),
    thread: ?std.Thread = null,

    fn hipSetDevTrampoline(raw: ?*const anyopaque, dev: hip_api.HipDevice) c_int {
        const hip: *const hip_api.Hip = @ptrCast(@alignCast(raw.?));
        return hip.hipSetDevice(dev);
    }

    fn hipLaunchTrampoline(raw: ?*const anyopaque, exec: hip_api.HipGraphExec, stream: hip_api.HipStream) c_int {
        const hip: *const hip_api.Hip = @ptrCast(@alignCast(raw.?));
        return hip.hipGraphLaunch(exec, stream);
    }

    fn nap50us() void {
        const ts: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
        _ = std.c.nanosleep(&ts, null);
    }

    fn workerLoop(self: *DualRankLauncher) void {
        _ = self.set_dev_fn.?(self.ctx, self.dev1);
        self.ready.store(1, .release);
        var seen: u64 = 0;
        while (true) {
            var spins: usize = 0;
            var cur = self.req_seq.load(.acquire);
            while (cur == seen) {
                if (self.stop.load(.acquire) != 0) return;
                if (spins < 4096) {
                    std.atomic.spinLoopHint();
                } else if (spins < 4160) {
                    std.Thread.yield() catch {};
                } else {
                    nap50us();
                }
                spins += 1;
                cur = self.req_seq.load(.acquire);
            }
            self.err1 = self.launch_fn.?(self.ctx, self.exec1, self.stream1);
            seen = cur;
            self.done_seq.store(cur, .release);
        }
    }

    fn ensureStarted(self: *DualRankLauncher, ctx: ?*const anyopaque, set_fn: SetDevFn, lfn: LaunchFn, dev1: hip_api.HipDevice) !void {
        if (self.thread != null and self.dev1 == dev1 and self.ctx == ctx) return;
        if (self.thread != null) self.deinit();
        self.ctx = ctx;
        self.set_dev_fn = set_fn;
        self.launch_fn = lfn;
        self.dev1 = dev1;
        self.req_seq.store(0, .monotonic);
        self.done_seq.store(0, .monotonic);
        self.ready.store(0, .monotonic);
        self.stop.store(0, .monotonic);
        self.thread = try std.Thread.spawn(.{}, workerLoop, .{self});
        while (self.ready.load(.acquire) == 0) std.atomic.spinLoopHint();
    }

    pub fn launchPairHooks(
        self: *DualRankLauncher,
        ctx: ?*const anyopaque,
        set_fn: SetDevFn,
        lfn: LaunchFn,
        dev0: hip_api.HipDevice,
        stream0: hip_api.HipStream,
        exec0: hip_api.HipGraphExec,
        dev1: hip_api.HipDevice,
        stream1: hip_api.HipStream,
        exec1: hip_api.HipGraphExec,
    ) !void {
        try self.ensureStarted(ctx, set_fn, lfn, dev1);
        const prev = self.req_seq.load(.monotonic);
        while (self.done_seq.load(.acquire) != prev) std.atomic.spinLoopHint();
        self.exec1 = exec1;
        self.stream1 = stream1;
        self.err1 = 0;
        const next = prev + 1;
        self.req_seq.store(next, .release);
        const r_dev0 = set_fn(ctx, dev0);
        const r0 = if (r_dev0 == 0) lfn(ctx, exec0, stream0) else r_dev0;
        while (self.done_seq.load(.acquire) != next) std.atomic.spinLoopHint();
        try hip_api.check(r0);
        try hip_api.check(self.err1);
    }

    pub fn launchPair(self: *DualRankLauncher, hip: *const hip_api.Hip, ranks: anytype, execs: [2]hip_api.HipGraphExec) !void {
        if (ranks.len == 2 and execs[1] != null) {
            return self.launchPairHooks(
                hip, hipSetDevTrampoline, hipLaunchTrampoline,
                ranks[0].device_id, ranks[0].stream, execs[0],
                ranks[1].device_id, ranks[1].stream, execs[1],
            );
        }
        for (ranks, 0..) |*rk, ri| {
            try hip.setDevice(rk.device_id);
            try hip_api.check(hip.hipGraphLaunch(execs[ri], rk.stream));
        }
    }

    pub fn deinit(self: *DualRankLauncher) void {
        if (self.thread) |t| {
            self.stop.store(1, .release);
            t.join();
            self.thread = null;
        }
        self.ctx = null;
        self.set_dev_fn = null;
        self.launch_fn = null;
        self.ready.store(0, .monotonic);
    }
};

test "hip_dag: Wave 45B buffer-disjointness gates, 4 MiB MoE partial sizing, and DualRankLauncher" {
    // 1) Verify 4 MiB disjoint moe_split_partial_f32 covers Nano (latent=768) & Flash (latent=1536) for M=1..64.
    try std.testing.expect(moePartialBytesNeeded(8, 10, 3, 768) <= moe_partial_bytes);
    try std.testing.expect(moePartialBytesNeeded(8, 10, 3, 1536) <= moe_partial_bytes);
    try std.testing.expect(moePartialBytesNeeded(64, 10, 1, 768) <= moe_partial_bytes);
    try std.testing.expect(moePartialBytesNeeded(64, 10, 1, 1536) <= moe_partial_bytes);

    // 2) Verify canDagOverlap enforces policy, graph capture, idx_scores/wy_scratch aliasing, and BF16 down_proj.
    const FakeEng = struct {
        policy: types.HipPolicy = .{},
        capturing_graph: bool = true,
        capture_skip_dsa_indexer: bool = false,
        expert_format: @import("weights.zig").ExpertFormat = .mxfp4,
    };
    const FakeRk = struct {
        aux_stream: hip_api.HipStream = @ptrFromInt(0x100),
        dag_fork_ev: hip_api.HipEvent = @ptrFromInt(0x200),
        dag_join_ev: hip_api.HipEvent = @ptrFromInt(0x300),
        moe_split_partial_f32: u64 = 0x1000,
        moe_sk_done_cnt: u64 = 0x2000,
    };
    var eng: FakeEng = .{};
    const rk: FakeRk = .{};
    var moe: types.MoeWeights = .{};
    moe.down_proj.bf16_w = 0x4000;
    try std.testing.expect(canDagOverlap(&eng, &rk, &moe, 4, true, false)); // GDP M=4 ok even when seq > 2048
    try std.testing.expect(canDagOverlap(&eng, &rk, &moe, 6, true, false)); // GDP M=6 ok (B=1 d3/d5)
    try std.testing.expect(!canDagOverlap(&eng, &rk, &moe, 7, true, false)); // > 6 blocked (x8 M=8 draft & M=24)
    try std.testing.expect(!canDagOverlap(&eng, &rk, &moe, 4, true, true)); // wy_scratch alias blocked
    try std.testing.expect(!canDagOverlap(&eng, &rk, &moe, 4, false, false)); // MQA blocked when !short_seq (alias)
    eng.capture_skip_dsa_indexer = true;
    try std.testing.expect(canDagOverlap(&eng, &rk, &moe, 4, false, false)); // MQA ok when short_seq <= 2048
    eng.policy.dag_overlap = false;
    try std.testing.expect(!canDagOverlap(&eng, &rk, &moe, 4, true, false)); // --policy dag_overlap=off honored
    eng.policy.dag_overlap = true;
    eng.capturing_graph = false;
    try std.testing.expect(!canDagOverlap(&eng, &rk, &moe, 4, true, false)); // eager mode never forks
    eng.capturing_graph = true;
    moe.down_proj.i8w32_w = 0x5000;
    try std.testing.expect(!canDagOverlap(&eng, &rk, &moe, 4, true, false)); // non-BF16 down_proj blocked

    // 3) Verify real multi-threaded DualRankLauncher parallel kicks and clean shutdown.
    const Mock = struct {
        set_dev_calls: [2]std.atomic.Value(u32) = .{ .init(0), .init(0) },
        launch_calls: [2]std.atomic.Value(u32) = .{ .init(0), .init(0) },
        fn setDev(raw: ?*const anyopaque, dev: hip_api.HipDevice) c_int {
            const m: *@This() = @ptrCast(@alignCast(@constCast(raw.?)));
            _ = m.set_dev_calls[@intCast(dev)].fetchAdd(1, .monotonic);
            return 0;
        }
        fn launch(raw: ?*const anyopaque, exec: hip_api.HipGraphExec, stream: hip_api.HipStream) c_int {
            const m: *@This() = @ptrCast(@alignCast(@constCast(raw.?)));
            const idx: usize = if (stream == @as(hip_api.HipStream, @ptrFromInt(0x20))) 1 else 0;
            if (exec == null) return 1;
            _ = m.launch_calls[idx].fetchAdd(1, .monotonic);
            return 0;
        }
    };
    var mock: Mock = .{};
    var launcher: DualRankLauncher = .{};
    defer launcher.deinit();
    const s0: hip_api.HipStream = @ptrFromInt(0x10);
    const s1: hip_api.HipStream = @ptrFromInt(0x20);
    const e0: hip_api.HipGraphExec = @ptrFromInt(0x100);
    const e1: hip_api.HipGraphExec = @ptrFromInt(0x200);
    for (0..16) |_| try launcher.launchPairHooks(&mock, Mock.setDev, Mock.launch, 0, s0, e0, 1, s1, e1);
    try std.testing.expectEqual(@as(u32, 16), mock.launch_calls[0].load(.acquire));
    try std.testing.expectEqual(@as(u32, 16), mock.launch_calls[1].load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), mock.set_dev_calls[1].load(.acquire)); // Dev 1 pinned once at startup!
    try std.testing.expectEqual(@as(u32, 16), mock.set_dev_calls[0].load(.acquire));
}
