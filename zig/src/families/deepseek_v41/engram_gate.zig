//! TF_DSV41_ENGRAM_GATE: the GPU, not the host, waits for a decode window's Engram rows (same bits as the old path).

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const cuda = @import("cuda");
const eh = @import("engram_host.zig");

const log = std.log.scoped(.dsv41);

pub const ctl_want = 0;
pub const ctl_ready = 1;
pub const ctl_err = 7;
pub const ctl_n = 8;

pub const Settings = struct {
    on: bool = false,
    rows: u32 = 128,
    timeout_ns: i64 = 30 * std.time.ns_per_s,
    wait_ns: u64 = 300 * std.time.ns_per_s,
};

pub fn settings() !Settings {
    var s: Settings = .{};
    if (try @import("sys").environment.read(?bool, "TF_DSV41_ENGRAM_GATE", null)) |on| s.on = on else return s;
    s.rows = try @import("sys").environment.read(u32, "TF_DSV41_ENGRAM_GATE_ROWS", s.rows);
    s.timeout_ns = @intFromFloat(1e9 * try @import("sys").environment.read(f64, "TF_DSV41_ENGRAM_GATE_TIMEOUT_S", 30));
    s.wait_ns = @intFromFloat(1e9 * try @import("sys").environment.read(f64, "TF_DSV41_ENGRAM_WAIT_S", 300));
    return s;
}

pub const Item = @import("forward_types.zig").Item;

const Job = struct {
    /// 0: a warm job (reads only, nothing published)
    seq: u64,
    /// the window's rows and the rows to fill (a row-mode bucket's padding: copies of the last row)
    n: u32,
    fill: u32,
    ids: []u32,
    tails: []u32,
    /// per item: ids and tail lengths
    lens: []u32,
    finished: bool = false,
    failed: ?anyerror = null,

    fn free(j: *Job, a: std.mem.Allocator) void {
        a.free(j.ids);
        a.free(j.tails);
        a.free(j.lens);
        a.destroy(j);
    }

    fn item(j: *const Job, i: usize, at: *[2]usize) Item {
        const ni = j.lens[2 * i];
        const nt = j.lens[2 * i + 1];
        defer at.* = .{ at[0] + ni, at[1] + nt };
        return .{ .ids = j.ids[at[0]..][0..ni], .tail = j.tails[at[1]..][0..nt] };
    }

    fn items(j: *const Job) usize {
        return j.lens.len / 2;
    }
};

/// The gate's memory: control words and staging [2][layers][rows][cols] u16, host memory the GPU reads (0 in tests).
pub const Memory = struct {
    ctl: []i64,
    staging: []u16,
    ctl_dev: u64 = 0,
    stage_dev: u64 = 0,
};

pub const Gate = struct {
    a: std.mem.Allocator,
    host: *const eh.Host,
    /// the rank's table (engram_rows), read only under `lock`
    src: eh.Source,
    /// the Engram layers in the forward's order and their index in the host's tables
    layers: []const u32,
    rank: u32,
    world: u32,
    dim: usize,
    /// this rank's columns of a row (its heads x dim)
    cols: usize,
    rows: u32,
    timeout_ns: i64,
    wait_ns: u64,
    mem: Memory,
    lock: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work: std.c.pthread_cond_t = .{},
    done: std.c.pthread_cond_t = .{},
    jobs: std.ArrayList(*Job) = .empty,
    stop: bool = false,
    thread: ?std.Thread = null,
    seq: u64 = 0,
    /// the round the control word names (owned until the next arm)
    armed: ?*Job = null,
    stats: Stats = .{},
    /// the device side (`open`; null in host tests): the pinned buffers, and the stream a new round waits for
    gpu: ?*anyopaque = null,
    gpu_free: ?*const fn (a: std.mem.Allocator, gpu: *anyopaque) void = null,
    sync: ?Sync = null,

    pub const Stats = struct {
        rounds: u64 = 0,
        warm: u64 = 0,
        syncs: u64 = 0,
        failed: u64 = 0,
        /// TF_DSV41_WIN_PROF=1: host ns of each arm's parts (sync, previous wait, job, push), logged at deinit
        prof: bool = false,
        sync_ns: u64 = 0,
        wait_ns: u64 = 0,
        push_ns: u64 = 0,
    };
    pub const Sync = struct { ctx: *anyopaque, run: *const fn (ctx: *anyopaque) anyerror!void };

    /// The gate over `src` with its own worker; `mem` sized by `memBytes` (host tests pass plain slices).
    pub fn init(a: std.mem.Allocator, host: *const eh.Host, src: eh.Source, layers: []const u32, rank: u32, world: u32, dim: usize, s: Settings, mem: Memory) !*Gate {
        if (layers.len == 0 or layers.len > ctl_err - ctl_ready) return error.BadEngramGate;
        const g = try a.create(Gate);
        errdefer a.destroy(g);
        const cols = host.headShard(rank, world)[1] * dim;
        g.* = .{ .a = a, .host = host, .src = src, .layers = try a.dupe(u32, layers), .rank = rank, .world = world, .dim = dim, .cols = cols, .rows = s.rows, .timeout_ns = s.timeout_ns, .wait_ns = s.wait_ns, .mem = mem };
        g.stats.prof = try @import("sys").environment.read(bool, "TF_DSV41_WIN_PROF", false);
        if (mem.ctl.len < ctl_n or mem.staging.len < 2 * layers.len * s.rows * cols) return error.BadEngramGate;
        @memset(mem.ctl, 0);
        g.thread = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, loop, .{g});
        return g;
    }

    /// The pinned, device-mapped memory for `layers` x `rows` x this rank's columns, then `init`.
    pub fn open(a: std.mem.Allocator, d: *const cuda.Driver, host: *const eh.Host, src: eh.Source, layers: []const u32, rank: u32, world: u32, dim: usize, s: Settings) !*Gate {
        const cols = host.headShard(rank, world)[1] * dim;
        var ctl = try cuda.HostBuffer.allocMapped(d, 8 * ctl_n);
        errdefer ctl.free();
        var st = try cuda.HostBuffer.allocMapped(d, 2 * 2 * layers.len * s.rows * cols);
        errdefer st.free();
        const mem: Memory = .{
            .ctl = @alignCast(std.mem.bytesAsSlice(i64, ctl.bytes)),
            .staging = @alignCast(std.mem.bytesAsSlice(u16, st.bytes)),
            .ctl_dev = try ctl.device(),
            .stage_dev = try st.device(),
        };
        @memset(st.bytes, 0);
        const g = try init(a, host, src, layers, rank, world, dim, s, mem);
        const Gpu = struct {
            ctl: cuda.HostBuffer,
            staging: cuda.HostBuffer,
            fn free(al: std.mem.Allocator, p: *anyopaque) void {
                const x: *@This() = @ptrCast(@alignCast(p));
                x.ctl.free();
                x.staging.free();
                al.destroy(x);
            }
        };
        const gp = try a.create(Gpu);
        gp.* = .{ .ctl = ctl, .staging = st };
        g.gpu = gp;
        g.gpu_free = Gpu.free;
        log.info("engram gate: on, {d} layers, windows <= {d} rows, {d} columns a row on this rank, GPU wait <= {d} s", .{ layers.len, s.rows, cols, @divTrunc(s.timeout_ns, std.time.ns_per_s) });
        return g;
    }

    pub fn close(g: *Gate) void {
        _ = std.c.pthread_mutex_lock(&g.mu);
        g.stop = true;
        _ = std.c.pthread_cond_broadcast(&g.work);
        _ = std.c.pthread_mutex_unlock(&g.mu);
        if (g.thread) |t| t.join();
        for (g.jobs.items) |j| j.free(g.a);
        g.jobs.deinit(g.a);
        if (g.armed) |j| j.free(g.a);
        if (g.gpu) |x| g.gpu_free.?(g.a, x);
        log.info("engram gate: {d} rounds, {d} warm jobs, {d} syncs, {d} failed", .{ g.stats.rounds, g.stats.warm, g.stats.syncs, g.stats.failed });
        if (g.stats.prof and g.stats.rounds > 0) {
            const n: f64 = @floatFromInt(g.stats.rounds);
            log.info("engram gate arm (rank {d}, us a round): sync {d:.1}, previous round's wait {d:.1}, job + push {d:.1}", .{ g.rank, @as(f64, @floatFromInt(g.stats.sync_ns)) / 1e3 / n, @as(f64, @floatFromInt(g.stats.wait_ns)) / 1e3 / n, @as(f64, @floatFromInt(g.stats.push_ns)) / 1e3 / n });
        }
        g.a.free(g.layers);
        g.a.destroy(g);
    }

    /// Whether a window of `rows` rows (its bucket's) goes through the gate.
    pub fn eligible(g: *const Gate, rows: usize) bool {
        return rows > 0 and rows <= g.rows;
    }

    /// The staging of layer slot `k` in the parity buffer of round `seq` (host side).
    pub fn stagingOf(g: *const Gate, seq: u64, k: usize) []u16 {
        const per = @as(usize, g.rows) * g.cols;
        return g.mem.staging[((seq & 1) * g.layers.len + k) * per ..][0..per];
    }

    /// Byte offset of layer slot `k` in parity 0, and the bytes between the two parities (the kernel's base / stride).
    pub fn layerBase(g: *const Gate, k: usize) u64 {
        return g.mem.stage_dev + 2 * @as(u64, k) * g.rows * g.cols;
    }
    pub fn parityStride(g: *const Gate) i64 {
        return @intCast(2 * g.layers.len * @as(usize, g.rows) * g.cols);
    }

    /// The layer slot of Engram layer L (its control word is ctl_ready + slot).
    pub fn slotOf(g: *const Gate, L: u32) ?usize {
        return std.mem.indexOfScalar(u32, g.layers, L);
    }

    fn job(g: *Gate, seq: u64, items: []const Item, fill: u32) !*Job {
        var ni: usize = 0;
        var nt: usize = 0;
        for (items) |it| {
            ni += it.ids.len;
            nt += it.tail.len;
        }
        const j = try g.a.create(Job);
        errdefer g.a.destroy(j);
        j.* = .{ .seq = seq, .n = @intCast(ni), .fill = fill, .ids = try g.a.alloc(u32, ni), .tails = try g.a.alloc(u32, nt), .lens = try g.a.alloc(u32, 2 * items.len) };
        var at: [2]usize = .{ 0, 0 };
        for (items, 0..) |it, i| {
            @memcpy(j.ids[at[0]..][0..it.ids.len], it.ids);
            @memcpy(j.tails[at[1]..][0..it.tail.len], it.tail);
            j.lens[2 * i] = @intCast(it.ids.len);
            j.lens[2 * i + 1] = @intCast(it.tail.len);
            at = .{ at[0] + it.ids.len, at[1] + it.tail.len };
        }
        return j;
    }

    fn push(g: *Gate, j: *Job) void {
        _ = std.c.pthread_mutex_lock(&g.mu);
        defer _ = std.c.pthread_mutex_unlock(&g.mu);
        // Supersede older queued speculative warm jobs so stale read-ahead never piles up ahead of demand.
        if (j.seq == 0) {
            var i: usize = 0;
            while (i < g.jobs.items.len) {
                if (g.jobs.items[i].seq == 0) {
                    const old = g.jobs.orderedRemove(i);
                    old.free(g.a);
                } else {
                    i += 1;
                }
            }
        }
        g.jobs.append(g.a, j) catch {
            j.failed = error.OutOfMemory;
            j.finished = true;
            return;
        };
        _ = std.c.pthread_cond_broadcast(&g.work);
    }

    /// Reads ahead of a window (a commit's bonus row, a pass's drafts): cache only, nothing published.
    pub fn warm(g: *Gate, items: []const Item) void {
        const j = g.job(0, items, 0) catch return;
        g.stats.warm += 1;
        g.push(j);
    }

    /// Arms a window over `items`: syncs the earlier rounds' stream, queues the round job, sets the control word.
    pub fn arm(g: *Gate, items: []const Item, fill: u32) !void {
        if (g.src.vtable.keepalive) |ka| ka(g.src.ptr, nowNs());
        var t = if (g.stats.prof) nowNs() else 0;
        if (g.armed) |prev| {
            if (g.sync) |s| {
                try s.run(s.ctx); // every window armed before has read its rows
                g.stats.syncs += 1;
            }
            if (g.stats.prof) g.stats.sync_ns += lap(&t);
            try g.wait(prev);
            if (g.stats.prof) g.stats.wait_ns += lap(&t);
            const failed = prev.failed;
            prev.free(g.a);
            g.armed = null;
            if (failed) |e| return e;
            try g.flagged();
        }
        g.seq += 1;
        const j = try g.job(g.seq, items, fill);
        if (j.n == 0 or j.n > fill or fill > g.rows) {
            j.free(g.a);
            return error.BadEngramGate;
        }
        g.armed = j;
        g.stats.rounds += 1;
        @as(*volatile i64, &g.mem.ctl[ctl_want]).* = @intCast(j.seq); // before the launches that read it
        g.push(j);
        if (g.stats.prof) g.stats.push_ns += lap(&t);
    }

    fn nowNs() u64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
    }

    /// The ns since `t`, `t` moved to now.
    fn lap(t: *u64) u64 {
        const x = nowNs();
        defer t.* = x;
        return x - t.*;
    }

    /// After a window: its reads done (TF_DSV41_ENGRAM_WAIT_S bound); a failed read or timed-out GPU wait is raised.
    pub fn check(g: *Gate) !void {
        const j = g.armed orelse return;
        try g.wait(j);
        if (j.failed) |e| return e;
        try g.flagged();
    }

    fn flagged(g: *Gate) !void {
        const p: *volatile i64 = &g.mem.ctl[ctl_err];
        const slot = p.*;
        if (slot == 0) return;
        p.* = 0;
        if (!quiet) log.warn("engram gate: the GPU waited past the timeout for layer {d}", .{g.layers[@intCast(slot - ctl_ready)]});
        return error.EngramGateTimeout;
    }

    fn wait(g: *Gate, j: *Job) !void {
        _ = std.c.pthread_mutex_lock(&g.mu);
        defer _ = std.c.pthread_mutex_unlock(&g.mu);
        if (j.finished) return;
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.REALTIME, &ts);
        const end_ns = @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec)) + g.wait_ns;
        const until: std.c.timespec = .{ .sec = @intCast(end_ns / std.time.ns_per_s), .nsec = @intCast(end_ns % std.time.ns_per_s) };
        while (!j.finished) {
            if (std.c.pthread_cond_timedwait(&g.done, &g.mu, &until) == .TIMEDOUT and !j.finished) {
                log.err("engram gate: round {d}'s reads not finished after {d} s (TF_DSV41_ENGRAM_WAIT_S)", .{ j.seq, g.wait_ns / std.time.ns_per_s });
                return error.EngramGateStalled;
            }
        }
    }

    // -- the worker ------------------------------------------------------------------------------------------------

    fn loop(g: *Gate) void {
        while (true) {
            _ = std.c.pthread_mutex_lock(&g.mu);
            while (g.jobs.items.len == 0 and !g.stop) _ = std.c.pthread_cond_wait(&g.work, &g.mu);
            if (g.jobs.items.len == 0) {
                _ = std.c.pthread_mutex_unlock(&g.mu);
                return;
            }
            // Demand-first selection: oldest demand job (seq > 0) always runs ahead of speculative warm jobs.
            var pick: usize = 0;
            for (g.jobs.items, 0..) |q, qi| {
                if (q.seq != 0) {
                    pick = qi;
                    break;
                }
            }
            const j = g.jobs.orderedRemove(pick);
            _ = std.c.pthread_mutex_unlock(&g.mu);
            g.run(j) catch |e| {
                j.failed = e;
                g.stats.failed += 1;
                if (!quiet) log.warn("engram gate: round {d} failed ({t})", .{ j.seq, e });
            };
            if (j.seq != 0 and j.failed != null) for (0..g.layers.len) |k| g.publish(j, k);
            _ = std.c.pthread_mutex_lock(&g.mu);
            j.finished = true;
            const warm_job = j.seq == 0;
            _ = std.c.pthread_cond_broadcast(&g.done);
            _ = std.c.pthread_mutex_unlock(&g.mu);
            if (warm_job) j.free(g.a); // nobody waits on a warm job
        }
    }

    fn run(g: *Gate, j: *Job) !void {
        _ = std.c.pthread_mutex_lock(&g.lock);
        defer _ = std.c.pthread_mutex_unlock(&g.lock);
        var at: [2]usize = .{ 0, 0 };
        const n_heads: usize = g.host.headShard(g.rank, g.world)[1];
        const L_all = g.host.layer_ids.len;
        const C_all = g.host.cols();
        const total_idx = @as(usize, j.n) * n_heads;
        if (total_idx == 0) return;
        const all_layer_idx = try g.a.alloc(i64, L_all * total_idx);
        defer g.a.free(all_layer_idx);
        var row_off: usize = 0;
        for (0..j.items()) |i| {
            const it = j.item(i, &at);
            if (it.ids.len == 0) continue;
            const hashes = try g.a.alloc(i64, it.ids.len * L_all * C_all);
            defer g.a.free(hashes);
            var outs: [eh.max_layers][]i64 = undefined;
            for (0..L_all) |li| {
                outs[li] = all_layer_idx[li * total_idx + row_off * n_heads ..][0 .. it.ids.len * n_heads];
            }
            try g.host.shardIndexAll(it.ids, it.tail, g.rank, g.world, hashes, outs[0..L_all]);
            row_off += it.ids.len;
        }
        if (j.seq == 0) {
            // Split warm into early (anchor + first 2 drafts, verified >90% of rounds) and tail (remaining drafts)
            // so demand never head-of-line blocks on an entire coalesced batch containing discarded tail extents.
            // Issue early L1 + L14 first, then tail L1 + L14 as separate async batches.
            var early_buf = try g.a.alloc(i64, total_idx);
            defer g.a.free(early_buf);
            var tail_buf = try g.a.alloc(i64, total_idx);
            defer g.a.free(tail_buf);
            const early_cap: usize = 3; // anchor + first 2 drafts
            for (g.layers) |L| {
                const li = std.mem.indexOfScalar(u32, g.host.layer_ids, L) orelse continue;
                const layer_all = all_layer_idx[li * total_idx ..][0..total_idx];
                var en: usize = 0;
                var ro: usize = 0;
                at = .{ 0, 0 };
                for (0..j.items()) |i| {
                    const it = j.item(i, &at);
                    if (it.ids.len == 0) continue;
                    const take = @min(it.ids.len, early_cap) * n_heads;
                    @memcpy(early_buf[en .. en + take], layer_all[ro * n_heads .. ro * n_heads + take]);
                    en += take;
                    ro += it.ids.len;
                }
                if (en > 0) {
                    g.src.vtable.issue(g.src.ptr, li, early_buf[0..en]) catch |e| if (!quiet) log.warn("engram: warm early layer {d} failed ({t})", .{ L, e });
                }
            }
            for (g.layers) |L| {
                const li = std.mem.indexOfScalar(u32, g.host.layer_ids, L) orelse continue;
                const layer_all = all_layer_idx[li * total_idx ..][0..total_idx];
                var tn: usize = 0;
                var ro: usize = 0;
                at = .{ 0, 0 };
                for (0..j.items()) |i| {
                    const it = j.item(i, &at);
                    if (it.ids.len == 0) continue;
                    if (it.ids.len > early_cap) {
                        const skip = early_cap * n_heads;
                        const take = (it.ids.len - early_cap) * n_heads;
                        @memcpy(tail_buf[tn .. tn + take], layer_all[ro * n_heads + skip .. ro * n_heads + skip + take]);
                        tn += take;
                    }
                    ro += it.ids.len;
                }
                if (tn > 0) {
                    g.src.vtable.issue(g.src.ptr, li, tail_buf[0..tn]) catch |e| if (!quiet) log.warn("engram: warm tail layer {d} failed ({t})", .{ L, e });
                }
            }
            if (g.src.vtable.keepalive) |ka| ka(g.src.ptr, nowNs());
            return;
        }
        // Demand round: ONE combined urgent rows() call per Engram layer in forward order, then publish immediately.
        for (g.layers, 0..) |L, k| {
            const t0_ns = @import("phases.zig").nowNs();
            const out = g.stagingOf(j.seq, k);
            if (std.mem.indexOfScalar(u32, g.host.layer_ids, L)) |li| {
                try g.src.vtable.rows(g.src.ptr, li, all_layer_idx[li * total_idx ..][0..total_idx], g.dim, out[0 .. @as(usize, j.n) * g.cols]);
            } else {
                var row: usize = 0;
                at = .{ 0, 0 };
                for (0..j.items()) |i| {
                    const it = j.item(i, &at);
                    try g.host.windowRows(g.a, g.src, it.ids, it.tail, L, g.rank, g.world, g.dim, out[row * g.cols ..][0 .. it.ids.len * g.cols]);
                    row += it.ids.len;
                }
            }
            for (j.n..j.fill) |t| @memcpy(out[t * g.cols ..][0..g.cols], out[(j.n - 1) * g.cols ..][0..g.cols]);
            g.publish(j, k);
            const dt_ns = @import("phases.zig").nowNs() - t0_ns;
            if (!quiet and dt_ns > 5 * std.time.ns_per_ms) {
                log.info("engram gate slow: r{d} seq={d} L{d} {d:.2} ms (rows={d}, streams={d})", .{
                    g.rank, j.seq, L, @as(f64, @floatFromInt(dt_ns)) / 1e6, j.n, j.items(),
                });
            }
        }
        if (g.src.vtable.keepalive) |ka| ka(g.src.ptr, nowNs());
    }

    fn publish(g: *Gate, j: *const Job, k: usize) void {
        @atomicStore(i64, &g.mem.ctl[ctl_ready + k], @intCast(j.seq), .release);
    }

    // -- the locked source -----------------------------------------------------------------------------------------

    /// The table under the gate's lock: every other Engram read of the forward while the gate lives.
    pub fn source(g: *Gate) eh.Source {
        return .{ .ptr = g, .vtable = &.{ .issue = issueFn, .rows = rowsFn } };
    }

    fn issueFn(p: *anyopaque, li: usize, idx: []const i64) anyerror!void {
        const g: *Gate = @ptrCast(@alignCast(p));
        _ = std.c.pthread_mutex_lock(&g.lock);
        defer _ = std.c.pthread_mutex_unlock(&g.lock);
        return g.src.vtable.issue(g.src.ptr, li, idx);
    }

    fn rowsFn(p: *anyopaque, li: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
        const g: *Gate = @ptrCast(@alignCast(p));
        _ = std.c.pthread_mutex_lock(&g.lock);
        defer _ = std.c.pthread_mutex_unlock(&g.lock);
        return g.src.vtable.rows(g.src.ptr, li, idx, dim, out);
    }
};

// -- host test: the worker's staging against the old path's rows ------------------------------------------------------

const testing = std.testing;

/// A table whose row r holds (r * 31 + j) & 0xffff at column j; `fail`: every read fails.
const FakeRows = struct {
    fail: bool = false,
    ctl: ?[]const i64 = null,
    later_before_first_pub: std.atomic.Value(u32) = .init(0),
    reads: std.atomic.Value(u32) = .init(0),
    fn source(x: *FakeRows) eh.Source {
        return .{ .ptr = x, .vtable = &.{ .issue = issue, .rows = rows } };
    }
    fn noteLayer(x: *FakeRows, li: usize) void {
        if (li == 0) return;
        const c = x.ctl orelse return;
        const want = @atomicLoad(i64, &c[ctl_want], .acquire);
        const pub0 = @atomicLoad(i64, &c[ctl_ready], .acquire);
        if (want > 0 and pub0 < want) _ = x.later_before_first_pub.fetchAdd(1, .monotonic);
    }
    fn issue(p: *anyopaque, li: usize, _: []const i64) anyerror!void {
        const x: *FakeRows = @ptrCast(@alignCast(p));
        x.noteLayer(li);
    }
    fn rows(p: *anyopaque, li: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
        const x: *FakeRows = @ptrCast(@alignCast(p));
        x.noteLayer(li);
        _ = x.reads.fetchAdd(1, .monotonic);
        if (x.fail) return error.EngramReadFailed;
        for (idx, 0..) |r, i| for (0..dim) |j| {
            out[i * dim + j] = @truncate(@as(u64, @bitCast(r)) *% 31 +% j +% li * 7);
        };
    }
};

fn fixtureHost(a: std.mem.Allocator, ids_buf: []u32) !struct { h: eh.Host, bytes: []align(4) u8 } {
    const fx: []const u8 = @embedFile("fixtures/engram-hash-ref.bin");
    const L = std.mem.readInt(u32, fx[8..12], .little);
    const M = std.mem.readInt(u32, fx[12..16], .little);
    const V = std.mem.readInt(u32, fx[16..20], .little);
    const head = 24 + 4 * L + 8 * L * M;
    const bytes = try a.alignedAlloc(u8, .@"4", head + 4 * @as(usize, V));
    @memcpy(bytes[0..head], fx[0..head]);
    // Non-constant token map so cross-stream n-gram contamination is immediately caught by equality tests.
    for (0..V) |tid| {
        const mapped: u32 = @intCast((tid * 131 + 17) % 99091);
        std.mem.writeInt(u32, bytes[head + 4 * tid ..][0..4], mapped, .little);
    }
    return .{ .h = try eh.Host.loadLegacyFixture(bytes, 8, 2, 16_000_000, ids_buf), .bytes = bytes };
}

test "engram gate: the worker stages the old path's rows (row mode padding included), publishes in order, and a failed read still raises every flag" {
    const a = std.heap.c_allocator;
    var ids_buf: [eh.max_layers]u32 = undefined;
    const fh = try fixtureHost(a, &ids_buf);
    defer a.free(fh.bytes);
    const h = &fh.h;
    const dim: usize = 32;
    const layers = h.layer_ids;
    var fake: FakeRows = .{};
    const s: Settings = .{ .on = true, .rows = 16 };
    const cols = h.headShard(0, 2)[1] * dim;
    const ctl = try a.alloc(i64, ctl_n);
    defer a.free(ctl);
    fake.ctl = ctl;
    const staging = try a.alloc(u16, 2 * layers.len * s.rows * cols);
    defer a.free(staging);
    const g = try Gate.init(a, h, fake.source(), layers, 0, 2, dim, s, .{ .ctl = ctl, .staging = staging });
    defer g.close();
    // two slots' windows (row mode) in a bucket of 8 rows
    const ids_a = [_]u32{ 5, 9, 13 };
    const tail_a = [_]u32{ 1, 2 };
    const ids_b = [_]u32{ 7, 7 };
    const tail_b = [_]u32{3};
    const items = [_]Item{ .{ .ids = &ids_a, .tail = &tail_a }, .{ .ids = &ids_b, .tail = &tail_b } };
    for (0..3) |round| {
        try g.arm(&items, 8);
        try g.check();
        try testing.expectEqual(@as(i64, @intCast(round + 1)), ctl[ctl_want]);
        for (layers, 0..) |L, k| {
            try testing.expectEqual(ctl[ctl_want], ctl[ctl_ready + k]);
            const got = g.stagingOf(g.seq, k);
            const want = try a.alloc(u16, 8 * cols);
            defer a.free(want);
            try h.windowRows(a, fake.source(), &ids_a, &tail_a, L, 0, 2, dim, want[0 .. 3 * cols]);
            try h.windowRows(a, fake.source(), &ids_b, &tail_b, L, 0, 2, dim, want[3 * cols .. 5 * cols]);
            for (5..8) |t| @memcpy(want[t * cols ..][0..cols], want[4 * cols ..][0..cols]);
            try testing.expectEqualSlices(u16, want, got[0 .. 8 * cols]);
        }
    }
    try testing.expectEqual(@as(u32, 0), fake.later_before_first_pub.load(.acquire));
    g.warm(&items); // reads only: nothing published
    fake.fail = true;
    try g.arm(&items, 8);
    try testing.expectError(error.EngramReadFailed, g.check());
    for (0..layers.len) |k| try testing.expectEqual(@as(i64, 4), ctl[ctl_ready + k]); // up, so the GPU never hangs
    // the failed round is reported again at the next arm, which arms nothing; the GPU's timeout flag raises once
    fake.fail = false;
    try testing.expectError(error.EngramReadFailed, g.arm(&items, 8));
    ctl[ctl_err] = ctl_ready;
    try g.arm(&items, 8);
    try testing.expectError(error.EngramGateTimeout, g.check());
    try g.check();
    try testing.expect(!g.eligible(17) and g.eligible(16));
}
