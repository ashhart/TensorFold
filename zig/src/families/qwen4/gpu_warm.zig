//! TF_QWEN4_GPU_WARM (experiment, default off).
const std = @import("std");
const sys = @import("sys");
const Gate = @import("expert_gate.zig").Gate;

/// TF_QWEN4_GPU_WARM: bit 0 the filler, bit 1 the polling pipe thread; 0 or unset is off.
pub fn modeFromEnv() u2 {
    return @intCast((sys.environment.read(u32, "TF_QWEN4_GPU_WARM", 0) catch 0));
}

/// TF_QWEN4_GPU_WARM_THREADS (default 1024): GPU threads per filler, a whole number of 32-thread groups.
fn groupsFromEnv() usize {
    const n = (sys.environment.read(usize, "TF_QWEN4_GPU_WARM_THREADS", 1024) catch 1024);
    return @max(1, @min(n, 1 << 22) / threads);
}

/// TF_QWEN4_GPU_WARM_GAP_US (default 0, at most 100000): the filler thread's sleep after each filler.
fn gapFromEnv() u64 {
    const us = (sys.environment.read(u64, "TF_QWEN4_GPU_WARM_GAP_US", 0) catch 0);
    return us * std.time.ns_per_us;
}

pub const kernel =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void tf_qwen4_warm(device uint* b [[buffer(0)]], uint3 gid [[thread_position_in_grid]]) {
    \\    uint v = b[gid.x];
    \\    for (uint i = 0; i < 16; i++) v = v * 1664525u + 1013904223u;
    \\    b[gid.x] = v;
    \\}
;
const threads = 32;
/// The longest one `begin` fills without an `end`.
const budget_ns: u64 = 250 * std.time.ns_per_ms;
const poll_ns: u64 = 20 * std.time.ns_per_ms;
/// How long the filler thread sleeps between two looks at an early pass it waits for.
const hold_ns: u64 = 50 * std.time.ns_per_us;

/// Who asks for filling: the pipe thread at a gate, the encoding thread between a readback and its next commit.
pub const Why = enum { gate, idle };

const State = struct {
    ctx: *anyopaque,
    /// One filler, committed and waited for; returns its GPU seconds.
    fill: *const fn (*anyopaque) f64,
    destroy: *const fn (*anyopaque) void,
    thread: ?std.Thread = null,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cond: std.c.pthread_cond_t = .{},
    /// Per asker: fill until this time (0: not asked).
    until: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) },
    quit: std.atomic.Value(bool) = .init(false),
    /// The event an early expert pass's command buffer sets at its end.
    early: Gate,
    hold: std.atomic.Value(u64) = .init(0),
    held_ns: u64 = 0,
    gpu_threads: usize,
    gap_ns: u64 = 0,
    asked: [2]u64 = .{ 0, 0 },
    /// Fillers committed, their wall time (encode, commit, completion; not the gaps) and their GPU time.
    fills: u64 = 0,
    ns: u64 = 0,
    gpu: f64 = 0,

    fn wanted(s: *const State, now: u64) bool {
        return !s.quit.load(.acquire) and now < @max(s.until[0].load(.acquire), s.until[1].load(.acquire));
    }
};
var state: ?*State = null;
var mode: u2 = 0;

fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

fn run(s: *State) void {
    @import("read_pool.zig").raiseQos();
    _ = std.c.pthread_mutex_lock(&s.mu);
    while (!s.quit.load(.acquire)) {
        if (!s.wanted(nowNs())) {
            _ = std.c.pthread_cond_wait(&s.cond, &s.mu);
            continue;
        }
        _ = std.c.pthread_mutex_unlock(&s.mu);
        const t0 = nowNs();
        var t = t0;
        var slept: u64 = 0;
        while (s.wanted(t)) : (t = nowNs()) {
            const hold = s.hold.load(.acquire);
            if (hold != 0 and s.early.value(s.early.ctx) < hold) {
                const nap: std.c.timespec = .{ .sec = 0, .nsec = hold_ns };
                _ = std.c.nanosleep(&nap, null);
                const waited = nowNs() - t;
                slept += waited;
                s.held_ns += waited;
                continue;
            }
            s.gpu += s.fill(s.ctx);
            s.fills += 1;
            if (s.gap_ns != 0) {
                const from = nowNs();
                const gap: std.c.timespec = .{ .sec = 0, .nsec = @intCast(s.gap_ns) };
                _ = std.c.nanosleep(&gap, null);
                slept += nowNs() - from;
            }
        }
        s.ns += t - t0 - slept;
        _ = std.c.pthread_mutex_lock(&s.mu);
    }
    _ = std.c.pthread_mutex_unlock(&s.mu);
}

/// The second queue, the filler's pipeline and its scratch buffer on `M`'s device.
fn Filler(comptime M: type) type {
    return struct {
        const Self = @This();
        queue: M.Queue,
        pipeline: M.Pipeline,
        scratch: M.Buffer,
        groups: usize,

        fn create(device: M.Device, groups: usize) !*Self {
            const lib = try M.Library.fromSource(device, kernel, M.CompileOptions.mlx());
            defer lib.deinit();
            const pipeline = try M.Pipeline.init(device, lib, "tf_qwen4_warm", false);
            errdefer pipeline.deinit();
            const queue = try device.queue();
            errdefer queue.deinit();
            const scratch = try device.buffer(groups * threads * @sizeOf(u32), M.ResourceOptions.private);
            errdefer scratch.deinit();
            const f = try std.heap.page_allocator.create(Self);
            f.* = .{ .queue = queue, .pipeline = pipeline, .scratch = scratch, .groups = groups };
            return f;
        }

        /// One filler: committed, and waited for (so one is in flight at a time).
        fn fill(ctx: *anyopaque) f64 {
            const f: *Self = @ptrCast(@alignCast(ctx));
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const cb = f.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(f.pipeline);
            e.setBuffer(f.scratch, 0, 0);
            e.dispatchGroups(M.Size.of(f.groups, 1, 1), M.Size.of(threads, 1, 1));
            e.end();
            // Straight to Metal: the engine's commit and wait wrappers count for its own queue's metrics.
            M.objc.msg(void, cb.id, "commit", .{});
            M.objc.msg(void, cb.id, "waitUntilCompleted", .{});
            return M.objc.msg(f64, cb.id, "GPUEndTime", .{}) - M.objc.msg(f64, cb.id, "GPUStartTime", .{});
        }

        fn destroy(ctx: *anyopaque) void {
            const f: *Self = @ptrCast(@alignCast(ctx));
            f.scratch.deinit();
            f.queue.deinit();
            f.pipeline.deinit();
            std.heap.page_allocator.destroy(f);
        }
    };
}

/// Reads the switch (once per engine): sets the pipe thread's polling and starts the filler thread on `device`.
pub fn open(comptime M: type, device: M.Device, early: Gate) void {
    mode = modeFromEnv();
    @import("expert_gate.zig").poll_ns = if (mode & 2 != 0) poll_ns else 0;
    if (mode == 0) return;
    const groups = groupsFromEnv();
    std.debug.print("QWEN4_GPU_WARM mode={d} filler={d} filler_threads={d} poll_ms={d}\n", .{ mode, mode & 1, groups * threads, if (mode & 2 != 0) poll_ns / std.time.ns_per_ms else 0 });
    if (mode & 1 == 0 or state != null) return;
    const F = Filler(M);
    const f = F.create(device, groups) catch |err| return std.debug.print("QWEN4_GPU_WARM filler off: {s}\n", .{@errorName(err)});
    const s = std.heap.page_allocator.create(State) catch return F.destroy(f);
    s.* = .{ .ctx = f, .fill = F.fill, .destroy = F.destroy, .gpu_threads = groups * threads, .gap_ns = gapFromEnv(), .early = early };
    if (s.gap_ns != 0) std.debug.print("QWEN4_GPU_WARM gap_us={d}\n", .{s.gap_ns / std.time.ns_per_us});
    s.thread = std.Thread.spawn(.{}, run, .{s}) catch return F.destroy(f);
    state = s;
}

/// Whether early expert passes should set their event (a filler thread is there to wait for it).
pub fn filling() bool {
    return state != null;
}

/// The GPU has nothing to do until `end(why)`: fill (for at most `budget_ns`).
pub fn begin(why: Why, after: u64) void {
    const s = state orelse return;
    if (why == .gate) s.hold.store(after, .release);
    s.asked[@backingInt(why)] += 1;
    s.until[@backingInt(why)].store(nowNs() + budget_ns, .release);
    _ = std.c.pthread_mutex_lock(&s.mu);
    _ = std.c.pthread_mutex_unlock(&s.mu);
    _ = std.c.pthread_cond_signal(&s.cond);
}

/// Real work is about to reach the GPU: no filler is committed for `why` from now on.
pub fn end(why: Why) void {
    const s = state orelse return;
    s.until[@backingInt(why)].store(0, .release);
}

/// Stops the thread, frees its Metal objects and prints what it did.
pub fn close() void {
    const s = state orelse return;
    state = null;
    s.quit.store(true, .release);
    _ = std.c.pthread_mutex_lock(&s.mu);
    _ = std.c.pthread_mutex_unlock(&s.mu);
    _ = std.c.pthread_cond_signal(&s.cond);
    if (s.thread) |t| t.join();
    const n: f64 = @floatFromInt(@max(s.fills, 1));
    std.debug.print("QWEN4_GPU_WARM filler_threads={d} fillers={d} gate_waits={d} idle_gaps={d} filler_wall_ms={d:.1} filler_gpu_ms={d:.1} us_per_filler={d:.1} gpu_us_per_filler={d:.1}", .{ s.gpu_threads, s.fills, s.asked[0], s.asked[1], @as(f64, @floatFromInt(s.ns)) / 1e6, s.gpu * 1e3, @as(f64, @floatFromInt(s.ns)) / 1e3 / n, s.gpu * 1e6 / n });
    if (s.held_ns != 0) std.debug.print(" early_hold_ms={d:.1}", .{@as(f64, @floatFromInt(s.held_ns)) / 1e6});
    std.debug.print("\n", .{});
    s.destroy(s.ctx);
}
