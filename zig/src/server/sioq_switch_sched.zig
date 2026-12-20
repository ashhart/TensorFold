//! Opt-in SiOQ-Switch multi-model scheduler coordinating `.sioq` hot swaps.
const std = @import("std");
const log = @import("log.zig");
const model_switch = @import("model_switch.zig");
const prefetch = @import("model_switch_prefetch.zig");
const switch_env = @import("sioq_switch_env.zig");
const types = @import("sioq_switch_types.zig");
const policy_mod = @import("sioq_switch_policy.zig");
const exec_mod = @import("sioq_switch_exec.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const Scheduler = struct {
    gpa: Allocator,
    srv: *Server,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    coord_cond: std.Io.Condition = .init,
    wave_done_cond: std.Io.Condition = .init,
    shutdown_cond: std.Io.Condition = .init,
    stop: bool = false,
    waiting_threads: usize = 0,
    coord_thread: ?std.Thread = null,
    prefetch_thread: ?std.Thread = null,
    prefetch_active: std.atomic.Value(bool) = .init(false),
    prefetch_cancel: std.atomic.Value(bool) = .init(false),

    models: [types.max_models]types.ModelSlot = undefined,
    model_count: usize = 0,
    startup_ids: [][]u8 = &.{},
    current_idx: ?usize = 0,

    policy: types.Policy = .bw_umb,
    max_batch: usize = 4,
    coalesce_ms: u64 = 25,
    hysteresis: f64 = 0.15,
    aging_exp: f64 = 1.75,
    dwell_mult: f64 = 1.0,
    fail_fast_503: bool = false,
    evict_ratio_guard: f64 = 0.0,
    enable_prefetch: bool = true,

    q_head: [types.max_models][types.num_classes]?*types.Waiter = @splat(@splat(null)),
    q_tail: [types.max_models][types.num_classes]?*types.Waiter = @splat(@splat(null)),
    q_len: [types.max_models][types.num_classes]usize = @splat(@splat(0)),
    next_fifo_seq: u64 = 1,

    gate: types.GateState = .open,
    drain_target: ?usize = null,
    drain_start_ns: i96 = 0,
    active_waiters: [64]?*types.Waiter = @splat(null),
    active_count: usize = 0,
    switching_to: ?usize = null,
    switch_start_ns: i96 = 0,
    prefetched_idx: ?usize = null,

    served_lane_s: f64 = 0.0,
    completed_in_visit: u64 = 0,
    round_visited: [types.max_models]bool = @splat(false),
    urgent_cut_used: bool = false,

    cost_ewma_s: [types.max_models][types.max_models]f64 = @splat(@splat(0.0)),
    last_switch_ns: i96 = 0,
    last_switch_cost_s: f64 = 0.0,
    switch_epoch: std.atomic.Value(u64) = .init(0),

    switches: u64 = 0,
    switch_time_total_ms: u64 = 0,
    prefetches: u64 = 0,
    fast_fails_503: u64 = 0,
    deadline_drops: u64 = 0,
    pin_vetoes: u64 = 0,
    peer_drops: u64 = 0,
    requests_completed: u64 = 0,
    interactive_completed: u64 = 0,
    interactive_sla_pass: u64 = 0,
    switch_hist: [32]types.SwitchRecord = undefined,
    switch_hist_count: usize = 0,

    fn basenameOf(path: []const u8) []const u8 {
        const trimmed = std.mem.trimEnd(u8, path, "/\\");
        return if (std.mem.lastIndexOfAny(u8, trimmed, "/\\")) |idx| trimmed[idx + 1 ..] else trimmed;
    }

    /// Creates the scheduler only when `TF_SIOQ_SWITCH=1` and startup plus a target are `.sioq` folders.
    pub fn create(srv: *Server, sw: *model_switch.Switch) !?*Scheduler {
        return createWithEnabled(srv, sw, try switch_env.enabled());
    }

    pub fn createWithEnabled(srv: *Server, sw: *model_switch.Switch, is_enabled: bool) !?*Scheduler {
        if (!is_enabled) return null;
        if (!prefetch.isSioqDir(srv.io, std.mem.trimEnd(u8, sw.startup_dir, "/\\"))) {
            log.line("sioq_switch_sched: startup model is not a .sioq container; scheduler stays off", .{});
            return null;
        }
        const sc = try srv.gpa.create(Scheduler);
        errdefer srv.gpa.destroy(sc);
        sc.* = .{
            .gpa = srv.gpa,
            .srv = srv,
            .io = srv.io,
            .max_batch = @max(1, @min(@as(usize, srv.info.lanes), 16)),
            .last_switch_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds(),
        };
        errdefer sc.freeEntries();
        try sc.addModel(sw.startup_dir);
        for (sw.targets) |t| {
            const trimmed = std.mem.trim(u8, t, " \t");
            if (trimmed.len == 0 or !prefetch.isSioqDir(srv.io, std.mem.trimEnd(u8, trimmed, "/\\"))) continue;
            try sc.addModel(trimmed);
        }
        if (sc.model_count < 2) {
            sc.freeEntries();
            srv.gpa.destroy(sc);
            return null;
        }
        if (sw.gen) |g| {
            const src_ids = g.idsOf();
            sc.startup_ids = try srv.gpa.alloc([]u8, src_ids.len);
            var n: usize = 0;
            errdefer {
                for (sc.startup_ids[0..n]) |id| srv.gpa.free(id);
                srv.gpa.free(sc.startup_ids);
                sc.startup_ids = &.{};
            }
            for (src_ids) |id| {
                sc.startup_ids[n] = try srv.gpa.dupe(u8, id);
                n += 1;
            }
        }
        sc.round_visited[0] = true;
        sc.coord_thread = try std.Thread.spawn(.{}, coordLoop, .{sc});
        log.line("sioq_switch_sched: active policy={s} models={d} max_batch={d}", .{ @tagName(sc.policy), sc.model_count, sc.max_batch });
        return sc;
    }

    fn freeEntries(self: *Scheduler) void {
        for (0..self.model_count) |i| {
            self.gpa.free(self.models[i].target);
            self.gpa.free(self.models[i].dir);
            self.gpa.free(self.models[i].alias);
        }
        for (self.startup_ids) |id| self.gpa.free(id);
        if (self.startup_ids.len > 0) self.gpa.free(self.startup_ids);
        self.startup_ids = &.{};
    }

    /// Signals stop, wakes waiters, joins coordinator and prefetch threads, and frees memory.
    pub fn destroy(self: *Scheduler) void {
        self.mutex.lockUncancelable(self.io);
        self.stop = true;
        self.prefetch_cancel.store(true, .release);
        for (0..self.model_count) |m| self.failQueuedModelLocked(m, "server_restarting", "server is shutting down");
        self.coord_cond.broadcast(self.io);
        self.wave_done_cond.broadcast(self.io);
        while (self.waiting_threads > 0 or self.active_count > 0) {
            self.shutdown_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
        }
        const cth = self.coord_thread;
        const pth = self.prefetch_thread;
        self.coord_thread = null;
        self.prefetch_thread = null;
        self.mutex.unlock(self.io);
        if (cth) |th| th.join();
        if (pth) |th| th.join();
        self.freeEntries();
        self.gpa.destroy(self);
    }

    pub fn cancelPrefetch(self: *Scheduler) void {
        self.prefetch_cancel.store(true, .release);
    }

    /// Starts one bounded prefetch worker tracked by this scheduler and joined on destroy.
    pub fn startPrefetch(self: *Scheduler, dir_path: []const u8, max_bytes: u64) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.startPrefetchLocked(dir_path, max_bytes);
    }

    fn startPrefetchLocked(self: *Scheduler, dir_path: []const u8, max_bytes: u64) bool {
        if (self.stop or self.prefetch_active.load(.acquire)) return false;
        if (self.prefetch_thread) |th| {
            th.join();
            self.prefetch_thread = null;
        }
        const dir_copy = self.gpa.dupe(u8, dir_path) catch return false;
        const job = self.gpa.create(prefetch.Job) catch {
            self.gpa.free(dir_copy);
            return false;
        };
        self.prefetch_cancel.store(false, .release);
        self.prefetch_active.store(true, .release);
        job.* = .{ .gpa = self.gpa, .dir = dir_copy, .max_bytes = max_bytes, .active = &self.prefetch_active, .cancel = &self.prefetch_cancel };
        self.prefetch_thread = std.Thread.spawn(.{}, prefetch.runWorker, .{job}) catch {
            self.prefetch_active.store(false, .release);
            self.gpa.free(dir_copy);
            self.gpa.destroy(job);
            return false;
        };
        return true;
    }

    pub fn viewLocked(self: *const Scheduler) policy_mod.View {
        return .{
            .policy = self.policy,
            .current_idx = self.current_idx,
            .model_count = self.model_count,
            .max_batch = self.max_batch,
            .hysteresis = self.hysteresis,
            .aging_exp = self.aging_exp,
            .dwell_mult = self.dwell_mult,
            .served_lane_s = self.served_lane_s,
            .completed_in_visit = self.completed_in_visit,
            .last_switch_ns = self.last_switch_ns,
            .last_switch_cost_s = self.last_switch_cost_s,
            .urgent_cut_used = self.urgent_cut_used,
            .models = &self.models,
            .q_head = &self.q_head,
            .q_len = &self.q_len,
            .round_visited = &self.round_visited,
            .cost_ewma_s = &self.cost_ewma_s,
        };
    }

    fn addModel(self: *Scheduler, raw_target: []const u8) !void {
        if (self.model_count >= types.max_models) return;
        const clean = std.mem.trimEnd(u8, raw_target, "/\\");
        for (0..self.model_count) |i| if (std.mem.eql(u8, self.models[i].dir, clean)) return;
        const t_copy = try self.gpa.dupe(u8, raw_target);
        errdefer self.gpa.free(t_copy);
        const d_copy = try self.gpa.dupe(u8, clean);
        errdefer self.gpa.free(d_copy);
        const a_copy = try self.gpa.dupe(u8, basenameOf(clean));
        self.models[self.model_count] = .{ .target = t_copy, .dir = d_copy, .alias = a_copy, .weight_bytes = prefetch.dirSioqBytes(self.io, clean) };
        self.model_count += 1;
    }

    /// Resolves a model ID, `--name`/`--alias`, folder path (trailing `/` ignored), or default slot.
    pub fn resolveTarget(self: *Scheduler, name: ?[]const u8) ?usize {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.resolveTargetLocked(name);
    }

    /// Same as `resolveTarget`; caller must hold `self.mutex`.
    pub fn resolveTargetLocked(self: *const Scheduler, name: ?[]const u8) ?usize {
        const raw = name orelse return self.current_idx orelse if (self.model_count > 0) 0 else null;
        if (raw.len == 0) return self.current_idx orelse if (self.model_count > 0) 0 else null;
        const clean = std.mem.trimEnd(u8, raw, "/\\");
        for (self.startup_ids) |id| if (std.mem.eql(u8, id, clean)) return 0;
        for (0..self.model_count) |i| {
            const target_clean = std.mem.trimEnd(u8, self.models[i].target, "/\\");
            if (std.mem.eql(u8, self.models[i].alias, clean) or std.mem.eql(u8, self.models[i].dir, clean) or std.mem.eql(u8, target_clean, clean)) return i;
        }
        return null;
    }

    /// Returns caller-owned duplicated model IDs (including startup `--name`/`--alias`) under lock.
    pub fn listModelIds(self: *Scheduler, a: Allocator) ![]const []const u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var list: std.ArrayList([]const u8) = .empty;
        errdefer {
            for (list.items) |s| a.free(s);
            list.deinit(a);
        }
        for (self.startup_ids) |id| try appendUnique(a, &list, id);
        for (0..self.model_count) |i| try appendUnique(a, &list, self.models[i].alias);
        return list.toOwnedSlice(a);
    }

    fn appendUnique(a: Allocator, list: *std.ArrayList([]const u8), item: []const u8) !void {
        for (list.items) |s| if (std.mem.eql(u8, s, item)) return;
        const copy = try a.dupe(u8, item);
        errdefer a.free(copy);
        try list.append(a, copy);
    }

    pub fn pushQueue(self: *Scheduler, w: *types.Waiter, front: bool) void {
        const m = w.model_idx;
        const c = @backingInt(w.sla);
        w.next = null;
        if (front) {
            w.next = self.q_head[m][c];
            self.q_head[m][c] = w;
            if (self.q_tail[m][c] == null) self.q_tail[m][c] = w;
        } else if (self.q_tail[m][c]) |t| {
            t.next = w;
            self.q_tail[m][c] = w;
        } else {
            self.q_head[m][c] = w;
            self.q_tail[m][c] = w;
        }
        self.q_len[m][c] += 1;
    }

    pub fn popSubQueue(self: *Scheduler, m: usize, c: usize) ?*types.Waiter {
        const h = self.q_head[m][c] orelse return null;
        self.q_head[m][c] = h.next;
        if (self.q_head[m][c] == null) self.q_tail[m][c] = null;
        h.next = null;
        self.q_len[m][c] -|= 1;
        return h;
    }

    pub fn popQueuePriority(self: *Scheduler, m: usize) ?*types.Waiter {
        if (self.policy == .fifo) {
            var best_c: ?usize = null;
            var best_seq: u64 = std.math.maxInt(u64);
            for (0..types.num_classes) |c| {
                if (self.q_head[m][c]) |h| if (h.fifo_seq < best_seq) {
                    best_seq = h.fifo_seq;
                    best_c = c;
                };
            }
            return if (best_c) |bc| self.popSubQueue(m, bc) else null;
        }
        for (0..types.num_classes) |c| if (self.popSubQueue(m, c)) |w| return w;
        return null;
    }

    fn removeWaiterFromQueue(self: *Scheduler, target: *types.Waiter) bool {
        const m = target.model_idx;
        const c = @backingInt(target.sla);
        var prev: ?*types.Waiter = null;
        var cur = self.q_head[m][c];
        while (cur) |w| : ({
            prev = w;
            cur = w.next;
        }) {
            if (w != target) continue;
            if (prev) |p| p.next = w.next else self.q_head[m][c] = w.next;
            if (self.q_tail[m][c] == w) self.q_tail[m][c] = prev;
            w.next = null;
            self.q_len[m][c] -|= 1;
            return true;
        }
        return false;
    }

    fn hasQueued(self: *const Scheduler) bool {
        const v = self.viewLocked();
        for (0..self.model_count) |i| if (policy_mod.modelQLen(v, i) > 0) return true;
        return false;
    }

    fn failQueuedModelLocked(self: *Scheduler, m: usize, code: []const u8, msg: []const u8) void {
        for (0..types.num_classes) |c| while (self.popSubQueue(m, c)) |fw| {
            fw.failed = true;
            fw.setErr(code, msg);
            fw.cond.signal(self.io);
        };
    }

    fn maybePrefetchLocked(self: *Scheduler, target_idx: usize) void {
        if (!self.enable_prefetch or self.prefetched_idx == target_idx) return;
        if (self.current_idx) |cur| {
            if (target_idx == cur) return;
            const total_ram = std.process.totalSystemMemory() catch 0;
            if (total_ram > 0 and self.models[cur].weight_bytes +| self.models[target_idx].weight_bytes > (total_ram * 85) / 100) return;
        }
        self.prefetched_idx = target_idx;
        if (self.startPrefetchLocked(self.models[target_idx].dir, 64 * 1024 * 1024 * 1024)) self.prefetches += 1;
    }

    /// Acquires an execution lane for `w`, enforcing peer-disconnect and SLA waiter deadlines.
    pub fn acquire(self: *Scheduler, w: *types.Waiter, conn: ?*Conn, front: bool) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.stop) {
            w.failed = true;
            w.setErr("server_restarting", "server is shutting down");
            return false;
        }
        const now_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        const deadline_ns = w.arrive_ns + @as(i96, @intFromFloat(w.sla.deadlineS() * 1e9));
        const slot = &self.models[w.model_idx];
        if (slot.last_arrival_ns > 0) {
            const dt = @max(0.05, @as(f64, @floatFromInt(now_ns - slot.last_arrival_ns)) / 1e9);
            slot.arrival_rate_ewma = 0.2 * (1.0 / dt) + 0.8 * slot.arrival_rate_ewma;
        }
        slot.last_arrival_ns = now_ns;
        if (!front) {
            w.fifo_seq = self.next_fifo_seq;
            self.next_fifo_seq += 1;
        }
        w.admitted = false;
        w.failed = false;
        w.cancelled_by_peer = false;
        if (self.policy != .fifo and self.gate == .open and self.current_idx != null and w.model_idx == self.current_idx.? and
            self.active_count < @min(self.max_batch, self.active_waiters.len) and policy_mod.modelQLen(self.viewLocked(), self.current_idx.?) == 0)
        {
            self.active_waiters[self.active_count] = w;
            self.active_count += 1;
            w.admitted = true;
            w.admitted_ns = now_ns;
            self.coord_cond.signal(self.io);
            return true;
        }
        self.waiting_threads += 1;
        defer {
            self.waiting_threads -|= 1;
            if (self.stop and self.waiting_threads == 0) self.shutdown_cond.broadcast(self.io);
        }
        self.pushQueue(w, front);
        self.coord_cond.signal(self.io);
        while (!w.admitted and !w.failed and !self.stop) {
            w.cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(250), .clock = .awake } }) catch {};
            if (!w.admitted and !w.failed and !self.stop) {
                if (conn) |c| if (c.peerGone()) {
                    _ = self.removeWaiterFromQueue(w);
                    w.cancelled_by_peer = true;
                    w.failed = true;
                    w.setErr("client_disconnected", "client disconnected while queued");
                    self.peer_drops += 1;
                    return false;
                };
                if (std.Io.Clock.awake.now(self.io).toNanoseconds() >= deadline_ns) {
                    _ = self.removeWaiterFromQueue(w);
                    w.failed = true;
                    w.setErr("wait_deadline_exceeded", "request waited past its SLA deadline in queue");
                    self.deadline_drops += 1;
                    return false;
                }
            }
        }
        return w.admitted and !w.failed;
    }

    pub fn release(self: *Scheduler, w: *types.Waiter, completed_ok: bool) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const now_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        var j: usize = 0;
        for (0..self.active_count) |i| if (self.active_waiters[i] != w) {
            self.active_waiters[j] = self.active_waiters[i];
            j += 1;
        };
        self.active_count = j;
        if (w.admitted_ns > 0) {
            const exec_s = @max(0.05, @as(f64, @floatFromInt(now_ns - w.admitted_ns)) / 1e9);
            self.served_lane_s += exec_s;
            if (completed_ok) {
                const c = @backingInt(w.sla);
                self.models[w.model_idx].emp_service_s[c] = 0.35 * exec_s + 0.65 * self.models[w.model_idx].emp_service_s[c];
            }
        }
        if (completed_ok) {
            self.requests_completed += 1;
            self.completed_in_visit += 1;
            if (w.sla == .interactive) {
                self.interactive_completed += 1;
                if (@as(f64, @floatFromInt(now_ns - w.arrive_ns)) / 1e9 <= w.sla.deadlineS()) self.interactive_sla_pass += 1;
            }
        }
        self.wave_done_cond.broadcast(self.io);
        self.coord_cond.signal(self.io);
        if (self.stop and self.active_count == 0) self.shutdown_cond.broadcast(self.io);
    }

    fn admitSameModelLocked(self: *Scheduler, now_ns: i96) void {
        const cur = self.current_idx orelse return;
        const max_w = @min(self.max_batch, self.active_waiters.len);
        while (self.active_count < max_w) {
            if (self.policy == .fifo) {
                const next_m = policy_mod.selectNextModel(self.viewLocked(), now_ns) orelse break;
                if (next_m != cur) break;
            }
            const w = self.popQueuePriority(cur) orelse break;
            self.active_waiters[self.active_count] = w;
            self.active_count += 1;
            w.admitted = true;
            w.admitted_ns = now_ns;
            w.cond.signal(self.io);
        }
    }

    fn recordSwitchLocked(self: *Scheduler, src: ?usize, dst: usize, timing: types.Timing, urgent_cut: bool) void {
        const elapsed_s = @as(f64, @floatFromInt(@max(1, timing.total_ms))) / 1000.0;
        if (src) |s| if (s != dst) policy_mod.recordSwitchS(&self.cost_ewma_s, s, dst, elapsed_s);
        self.current_idx = dst;
        self.last_switch_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        self.last_switch_cost_s = elapsed_s;
        self.served_lane_s = 0.0;
        self.completed_in_visit = 0;
        self.urgent_cut_used = urgent_cut;
        self.prefetched_idx = null;
        self.switches += 1;
        self.switch_time_total_ms += timing.total_ms;
        _ = self.switch_epoch.fetchAdd(1, .acq_rel);
        self.round_visited[dst] = true;
        const v = self.viewLocked();
        const all_visited = for (0..self.model_count) |m| {
            if (policy_mod.modelQLen(v, m) > 0 and !self.round_visited[m]) break false;
        } else true;
        if (all_visited) {
            self.round_visited = @splat(false);
            self.round_visited[dst] = true;
        }
        self.switch_hist[self.switch_hist_count % self.switch_hist.len] = .{ .from_idx = src, .to_idx = dst, .timing = timing };
        self.switch_hist_count += 1;
    }

    /// Applies a switch outcome under `mutex`, clearing `current_idx` after post-unload failures.
    pub fn applySwitchOutcomeLocked(self: *Scheduler, src_idx: ?usize, dst: usize, res: types.SwitchOutcome, urgent_cut: bool) void {
        self.switching_to = null;
        self.drain_target = null;
        self.drain_start_ns = 0;
        if (res.ok) {
            self.recordSwitchLocked(src_idx, dst, res.timing, urgent_cut);
        } else {
            if (res.unloaded) self.current_idx = null;
            const msg = res.errMsg();
            log.line("sioq_switch: switch to {s} failed ({s}: {s})", .{ self.models[dst].alias, res.err_code, msg });
            self.failQueuedModelLocked(dst, res.err_code, msg);
        }
        self.gate = .open;
        self.coord_cond.broadcast(self.io);
        self.wave_done_cond.broadcast(self.io);
        if (self.current_idx != null) self.admitSameModelLocked(std.Io.Clock.awake.now(self.io).toNanoseconds());
    }

    fn runSwitchCycleLocked(self: *Scheduler, dst: usize, now_ns: i96, urgent_cut: bool) bool {
        self.gate = .draining_for_switch;
        self.drain_target = dst;
        if (self.drain_start_ns == 0) self.drain_start_ns = now_ns;
        while (self.active_count > 0 and !self.stop) {
            self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
        }
        if (self.stop) return false;
        const src_idx = self.current_idx;
        const target_model = self.models[dst].target;
        const target_dir = self.models[dst].dir;
        self.gate = .switching;
        self.switching_to = dst;
        self.switch_start_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        self.mutex.unlock(self.io);
        const res = exec_mod.switchModel(self.srv, target_model, target_dir);
        self.mutex.lockUncancelable(self.io);
        self.applySwitchOutcomeLocked(src_idx, dst, res, urgent_cut);
        return true;
    }

    fn coordLoop(self: *Scheduler) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (!self.hasQueued() and self.active_count == 0 and !self.stop) self.coord_cond.waitUncancelable(self.io, &self.mutex);
            if (self.stop) {
                self.mutex.unlock(self.io);
                return;
            }
            const cur_q = if (self.current_idx) |c| policy_mod.modelQLen(self.viewLocked(), c) else 0;
            if (self.active_count == 0 and self.policy != .fifo and self.coalesce_ms > 0 and self.current_idx != null and cur_q == 0) {
                const coal = self.coalesce_ms;
                self.mutex.unlock(self.io);
                std.Io.sleep(self.io, .fromMilliseconds(@intCast(coal)), .awake) catch {};
                self.mutex.lockUncancelable(self.io);
                if (self.stop) {
                    self.mutex.unlock(self.io);
                    return;
                }
            }
            const now_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
            const decision = policy_mod.selectDecision(self.viewLocked(), now_ns);
            const target = decision.target;
            if (target != null and self.current_idx != null and target.? == self.current_idx.? and self.gate == .open) {
                self.admitSameModelLocked(now_ns);
                if (self.policy == .bw_umb) {
                    for (0..self.model_count) |m| if (m != self.current_idx.? and policy_mod.modelQLen(self.viewLocked(), m) > 0) {
                        self.maybePrefetchLocked(m);
                        break;
                    };
                }
                self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
                self.mutex.unlock(self.io);
                continue;
            }
            if (target != null and (self.current_idx == null or target.? != self.current_idx.?)) {
                const keep_going = self.runSwitchCycleLocked(target.?, now_ns, decision.urgent_cut);
                self.mutex.unlock(self.io);
                if (!keep_going) return;
                continue;
            }
            self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
            self.mutex.unlock(self.io);
        }
    }
};
