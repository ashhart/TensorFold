//! Day-0 CUDA Open-Kernel install surface: pending tx drained on the engine thread, InstallResult parity with Metal.
const std = @import("std");
const cg = @import("day0_cuda_codegen.zig");
const sandbox = @import("sandbox.zig");
const Allocator = std.mem.Allocator;

pub const log_cap = 1024;
pub const label_cap = 48;
pub const min_install_gain_pct: f64 = 0.5;
pub const install_wait_polls = 300; // 300 x 50ms = 15s engine-thread budget
pub const uninstall_wait_polls = 100; // 100 x 50ms = 5s

pub const InstallOutcome = enum(u8) {
    installed = 0,
    slower_than_incumbent = 1,
    exactness_failed = 2,
    compile_error = 3,
    validation_error = 4,
    gpu_error = 5,
    not_found = 6,
    timeout = 7,
};

/// Result payload for POST /v1/myelin/install on an `open_id` target; field parity with core/myelin InstallResult.
pub const InstallResult = struct {
    ok: bool = false,
    installed: bool = false,
    outcome: InstallOutcome = .validation_error,
    tx_id: u64 = 0,
    open_id: u32 = 0,
    target_buf: [64]u8 = @splat(0),
    target_len: u8 = 0,
    label_buf: [label_cap]u8 = @splat(0),
    label_len: u8 = 0,
    code_sha256: [64]u8 = @splat('0'),
    compile_ms: f64 = 0,
    total_ms: f64 = 0,
    baseline_us: f64 = 0,
    candidate_us: f64 = 0,
    gain_pct: f64 = 0,
    bit_exact: bool = false,
    passed_exact: bool = false,
    max_abs_err: f32 = 0,
    smem_bytes: u32 = 0,
    max_threads: u32 = 0,
    journal_depth: u32 = 0,
    log_buf: [log_cap]u8 = @splat(0),
    log_len: usize = 0,

    pub fn setTarget(r: *InstallResult, s: []const u8) void {
        const n = @min(r.target_buf.len, s.len);
        @memcpy(r.target_buf[0..n], s[0..n]);
        r.target_len = @intCast(n);
    }
    pub fn setLabel(r: *InstallResult, s: []const u8) void {
        const n = @min(r.label_buf.len, s.len);
        @memcpy(r.label_buf[0..n], s[0..n]);
        r.label_len = @intCast(n);
    }
    pub fn setLog(r: *InstallResult, s: []const u8) void {
        const n = @min(r.log_buf.len, s.len);
        @memcpy(r.log_buf[0..n], s[0..n]);
        r.log_len = n;
    }
};

pub const UninstallResult = struct {
    ok: bool = false,
    open_id: u32 = 0,
    tx_id: u64 = 0,
    restored_tx_id: u64 = 0,
    restored_sha256: [64]u8 = @splat('0'),
    undo_ms: f64 = 0,
    journal_depth: u32 = 0,
    msg_buf: [160]u8 = @splat(0),
    msg_len: u8 = 0,

    pub fn setMsg(r: *UninstallResult, s: []const u8) void {
        const n = @min(r.msg_buf.len, s.len);
        @memcpy(r.msg_buf[0..n], s[0..n]);
        r.msg_len = @intCast(n);
    }
};

/// Live slot witness snapshot for GET /v1/myelin/check?open_id=N; field parity with core/myelin CheckResult.
pub const CheckResult = struct {
    found: bool = false,
    open_id: u32 = 0,
    target_buf: [64]u8 = @splat(0),
    target_len: u8 = 0,
    dna_buf: [label_cap]u8 = @splat(0),
    dna_len: u8 = 0,
    code_sha256: [64]u8 = @splat('0'),
    custom: bool = false,
    evolved: bool = false,
    bit_exact: bool = true,
    witness_calls: u64 = 0,
    calls: u64 = 0,
    journal_depth: u32 = 0,
    baseline_us: f64 = 0,
    active_us: f64 = 0,
    gain_pct: f64 = 0,
    smem_bytes: u32 = 0,
    tx_id: u64 = 0,

    pub fn dna(r: *const CheckResult) []const u8 {
        return r.dna_buf[0..r.dna_len];
    }
};

/// Exactness + gain gate shared by the engine-thread install drain: swap only when 0-ULP and >=0.5% faster (or forced).
pub fn installOutcome(passed_exact: bool, gain_pct: f64, force: bool) InstallOutcome {
    if (!passed_exact) return .exactness_failed;
    if (gain_pct < min_install_gain_pct and !force) return .slower_than_incumbent;
    return .installed;
}

pub const OpKind = enum(u8) { install = 0, uninstall = 1 };

pub const PendingOp = struct {
    op: OpKind,
    open_id: u32 = 0,
    source: ?[]u8 = null,
    label_buf: [label_cap]u8 = @splat(0),
    label_len: u8 = 0,
    force: bool = false,
    seq: u64 = 0,
    t0_ns: i96 = 0,

    pub fn label(p: *const PendingOp) []const u8 {
        return p.label_buf[0..p.label_len];
    }
};

/// Single-slot Open-Kernel transaction bridge: a server thread queues one op, the engine thread drains it.
pub const PendingTx = struct {
    mutex: std.Io.Mutex = .init,
    done: std.Io.Condition = .init,
    pending: ?PendingOp = null,
    has_pending: std.atomic.Value(bool) = .init(false),
    next_seq: u64 = 1,
    done_install_seq: u64 = 0,
    done_uninstall_seq: u64 = 0,
    last_install: InstallResult = .{},
    last_uninstall: UninstallResult = .{},

    pub fn deinit(t: *PendingTx, gpa: Allocator) void {
        if (t.pending) |*p| {
            if (p.source) |s| gpa.free(s);
            t.pending = null;
        }
    }

    pub fn hasPending(t: *const PendingTx) bool {
        return t.has_pending.load(.acquire);
    }

    fn submit(t: *PendingTx, io: std.Io, gpa: Allocator, op: PendingOp) !u64 {
        t.mutex.lockUncancelable(io);
        defer t.mutex.unlock(io);
        if (t.pending) |*old| {
            if (old.source) |s| gpa.free(s);
            t.pending = null;
        }
        var p = op;
        p.seq = t.next_seq;
        t.next_seq += 1;
        p.t0_ns = std.Io.Clock.awake.now(io).toNanoseconds();
        t.pending = p;
        t.has_pending.store(true, .release);
        return p.seq;
    }

    /// Queues an NVRTC install of `source` onto open target `open_id`; the engine thread validates, verifies, swaps.
    pub fn submitInstall(t: *PendingTx, io: std.Io, gpa: Allocator, open_id: u32, source: []const u8, label: []const u8, force: bool) !u64 {
        const owned = try gpa.dupe(u8, source);
        errdefer gpa.free(owned);
        var op: PendingOp = .{ .op = .install, .open_id = open_id, .source = owned, .force = force };
        const l = @min(op.label_buf.len, label.len);
        @memcpy(op.label_buf[0..l], label[0..l]);
        op.label_len = @intCast(l);
        return t.submit(io, gpa, op);
    }

    /// Queues the <1ms journal undo for open target `open_id` onto the engine thread.
    pub fn submitUninstall(t: *PendingTx, io: std.Io, gpa: Allocator, open_id: u32) !u64 {
        return t.submit(io, gpa, .{ .op = .uninstall, .open_id = open_id });
    }

    /// Engine-thread drain: runs at most one queued op via `runner`, publishes its result, and wakes waiters.
    pub fn drain(t: *PendingTx, io: std.Io, gpa: Allocator, runner: anytype) bool {
        t.mutex.lockUncancelable(io);
        const op = t.pending orelse {
            t.mutex.unlock(io);
            return false;
        };
        t.pending = null;
        t.has_pending.store(false, .release);
        t.mutex.unlock(io);
        defer if (op.source) |s| gpa.free(s);

        // Runs unlocked: a multi-second NVRTC compile must not block concurrent submits and waiters.
        switch (op.op) {
            .install => {
                var res = runner.install(op);
                res.tx_id = op.seq;
                t.mutex.lockUncancelable(io);
                t.last_install = res;
                t.done_install_seq = op.seq;
            },
            .uninstall => {
                var res = runner.uninstall(op);
                res.tx_id = op.seq;
                t.mutex.lockUncancelable(io);
                t.last_uninstall = res;
                t.done_uninstall_seq = op.seq;
            },
        }
        t.done.broadcast(io);
        t.mutex.unlock(io);
        return true;
    }

    /// Server-thread wait for the drained install result; times out like Metal's dispatchPendingInstall.
    pub fn waitInstall(t: *PendingTx, io: std.Io, seq: u64, open_id: u32, closing: *const std.atomic.Value(bool), max_polls: usize) InstallResult {
        t.mutex.lockUncancelable(io);
        defer t.mutex.unlock(io);
        var waits: usize = 0;
        while (t.done_install_seq < seq and waits < max_polls and !closing.load(.acquire)) : (waits += 1) {
            t.done.waitTimeout(io, &t.mutex, .{ .duration = .{ .raw = .fromMilliseconds(50), .clock = .awake } }) catch {};
        }
        if (t.done_install_seq >= seq) return t.last_install;
        var fail: InstallResult = .{ .outcome = .timeout, .open_id = open_id };
        fail.setLog("Engine thread busy; custom kernel verification timed out");
        return fail;
    }

    /// Server-thread wait for the drained uninstall result.
    pub fn waitUninstall(t: *PendingTx, io: std.Io, seq: u64, open_id: u32, closing: *const std.atomic.Value(bool), max_polls: usize) UninstallResult {
        t.mutex.lockUncancelable(io);
        defer t.mutex.unlock(io);
        var waits: usize = 0;
        while (t.done_uninstall_seq < seq and waits < max_polls and !closing.load(.acquire)) : (waits += 1) {
            t.done.waitTimeout(io, &t.mutex, .{ .duration = .{ .raw = .fromMilliseconds(50), .clock = .awake } }) catch {};
        }
        if (t.done_uninstall_seq >= seq) return t.last_uninstall;
        var fail: UninstallResult = .{ .open_id = open_id };
        fail.setMsg("Engine thread busy; journal undo timed out");
        return fail;
    }
};

pub fn writeJsonStr(o: anytype, s: []const u8) !void {
    try o.writeByte('"');
    for (s) |ch| switch (ch) {
        '"' => try o.writeAll("\\\""),
        '\\' => try o.writeAll("\\\\"),
        '\n' => try o.writeAll("\\n"),
        '\r' => try o.writeAll("\\r"),
        '\t' => try o.writeAll("\\t"),
        0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => try o.print("\\u{x:0>4}", .{ch}),
        else => try o.writeByte(ch),
    };
    try o.writeByte('"');
}

pub fn renderInstallJson(a: Allocator, r: *const InstallResult) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    try o.print("{{\"ok\":{},\"installed\":{},\"outcome\":\"{s}\",\"tx_id\":{d},\"target_kind\":\"open\",\"target_id\":{d},\"target\":", .{
        r.ok,
        r.installed,
        @tagName(r.outcome),
        r.tx_id,
        r.open_id,
    });
    try writeJsonStr(o, r.target_buf[0..r.target_len]);
    try o.writeAll(",\"label\":");
    try writeJsonStr(o, r.label_buf[0..r.label_len]);
    try o.print(",\"code_sha256\":\"{s}\",\"compile_ms\":{d:.1},\"total_ms\":{d:.1},\"passed_exact\":{},\"bit_exact\":{},\"max_abs_err\":{d:.5},\"baseline_us\":{d:.2},\"candidate_us\":{d:.2},\"gain_pct\":{d:.2},\"smem_bytes\":{d},\"max_threads\":{d},\"journal_depth\":{d},\"compiler_log\":", .{
        r.code_sha256,
        r.compile_ms,
        r.total_ms,
        r.passed_exact,
        r.bit_exact,
        r.max_abs_err,
        r.baseline_us,
        r.candidate_us,
        r.gain_pct,
        r.smem_bytes,
        r.max_threads,
        r.journal_depth,
    });
    try writeJsonStr(o, r.log_buf[0..r.log_len]);
    try o.writeByte('}');
    return w.toOwnedSlice();
}

pub fn renderUninstallJson(a: Allocator, r: *const UninstallResult) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    try o.print("{{\"ok\":{},\"target_kind\":\"open\",\"target_id\":{d},\"tx_id\":{d},\"restored_tx_id\":{d},\"restored_sha256\":\"{s}\",\"undo_ms\":{d:.3},\"journal_depth\":{d},\"restored_dna\":\"\",\"message\":", .{
        r.ok,
        r.open_id,
        r.tx_id,
        r.restored_tx_id,
        r.restored_sha256,
        r.undo_ms,
        r.journal_depth,
    });
    try writeJsonStr(o, r.msg_buf[0..r.msg_len]);
    try o.writeByte('}');
    return w.toOwnedSlice();
}

pub fn renderCheckJson(a: Allocator, r: *const CheckResult) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    const status = if (!r.evolved) "baseline" else if (r.witness_calls > 0) "proven" else "zero_witness";
    try o.print("{{\"ok\":{},\"target_kind\":\"open\",\"target_id\":{d},\"target\":", .{ r.found, r.open_id });
    try writeJsonStr(o, r.target_buf[0..r.target_len]);
    try o.writeAll(",\"active_dna\":");
    try writeJsonStr(o, r.dna_buf[0..r.dna_len]);
    try o.print(",\"code_sha256\":\"{s}\",\"custom\":{},\"evolved\":{},\"bit_exact\":{},\"witness_calls\":{d},\"calls\":{d},\"witness_status\":\"{s}\",\"proven\":{},\"journal_depth\":{d},\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"gain_pct\":{d:.2},\"smem_bytes\":{d}}}", .{
        r.code_sha256,
        r.custom,
        r.evolved,
        r.bit_exact,
        r.witness_calls,
        r.calls,
        status,
        r.evolved and r.witness_calls > 0,
        r.journal_depth,
        r.baseline_us,
        r.active_us,
        r.gain_pct,
        r.smem_bytes,
    });
    return w.toOwnedSlice();
}

/// GET /v1/myelin/source?open_id=N body: slot identity, witness counters, launch geometry, and live kernel source.
pub fn renderOpenSourceJson(a: Allocator, open_id: u32, key: cg.OpenKey, slot: *const sandbox.CuKernelSlot, calls: u64) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    try o.print("{{\"open_id\":{d},\"target_kind\":\"open\",\"role\":", .{open_id});
    try writeJsonStr(o, slot.name);
    try o.print(",\"kind\":\"{s}\",\"entry\":\"{s}\",\"k\":{d},\"n\":{d},\"bits\":{d},\"group\":{d},\"code_sha256\":\"{s}\",\"custom\":{},\"evolved\":{},\"bit_exact\":{},\"witness_calls\":{d},\"calls\":{d},\"journal_depth\":{d},\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"gain_pct\":{d:.2},\"launch_block\":[{d},{d},{d}],\"smem_bytes\":{d},\"source\":", .{
        key.kind.name(),
        slot.entry,
        key.k,
        key.n,
        key.bits,
        key.group,
        slot.active_sha256,
        slot.custom,
        slot.active_func != null,
        true,
        slot.witness_calls.load(.monotonic),
        calls,
        slot.journal_len,
        slot.baseline_us,
        slot.active_us,
        slot.gain_pct,
        slot.active_launch.bx,
        slot.active_launch.by,
        slot.active_launch.bz,
        slot.active_launch.smem_bytes,
    });
    try o.writeAll(",\"dna\":");
    try writeJsonStr(o, slot.label());
    try o.writeAll(",\"source\":");
    try writeJsonStr(o, slot.active_source orelse "// baseline kernel; no NVRTC source installed\n");
    try o.writeByte('}');
    return w.toOwnedSlice();
}

test "day0 cuda: install outcome gate matches Metal's 0-ULP plus 0.5% gain contract" {
    try std.testing.expectEqual(InstallOutcome.exactness_failed, installOutcome(false, 50.0, false));
    try std.testing.expectEqual(InstallOutcome.exactness_failed, installOutcome(false, 50.0, true));
    try std.testing.expectEqual(InstallOutcome.slower_than_incumbent, installOutcome(true, 0.49, false));
    try std.testing.expectEqual(InstallOutcome.slower_than_incumbent, installOutcome(true, -5.0, false));
    try std.testing.expectEqual(InstallOutcome.installed, installOutcome(true, 0.5, false));
    try std.testing.expectEqual(InstallOutcome.installed, installOutcome(true, -5.0, true));
}

test "day0 cuda: install PendingTx submit-drain-wait round trip, timeout, and source ownership" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tx: PendingTx = .{};
    defer tx.deinit(a);
    var closing: std.atomic.Value(bool) = .init(false);

    const Runner = struct {
        fn install(_: @This(), op: PendingOp) InstallResult {
            var r: InstallResult = .{ .ok = true, .installed = true, .outcome = .installed, .open_id = op.open_id };
            r.setLabel(op.label());
            return r;
        }
        fn uninstall(_: @This(), op: PendingOp) UninstallResult {
            return .{ .ok = true, .open_id = op.open_id, .journal_depth = 0 };
        }
    };

    // Timeout on an undrained submit mirrors dispatchPendingInstall's engine-busy refusal.
    const seq0 = try tx.submitInstall(io, a, 1, "extern \"C\" __global__ void k() {}", "DROP-ME", false);
    const early = tx.waitInstall(io, seq0, 1, &closing, 0);
    try std.testing.expectEqual(InstallOutcome.timeout, early.outcome);

    // A newer submit replaces a stale pending op without leaking its source.
    const seq = try tx.submitInstall(io, a, 3, "extern \"C\" __global__ void k() {}", "CUSTOM-Q4", true);
    try std.testing.expect(seq > seq0);
    try std.testing.expect(tx.hasPending());
    try std.testing.expect(tx.drain(io, a, Runner{}));
    try std.testing.expect(!tx.hasPending());
    const res = tx.waitInstall(io, seq, 3, &closing, install_wait_polls);
    try std.testing.expect(res.ok and res.installed);
    try std.testing.expectEqual(InstallOutcome.installed, res.outcome);
    try std.testing.expectEqual(seq, res.tx_id);
    try std.testing.expectEqualStrings("CUSTOM-Q4", res.label_buf[0..res.label_len]);

    // Uninstall round trip on the same bridge.
    const useq = try tx.submitUninstall(io, a, 3);
    try std.testing.expect(tx.drain(io, a, Runner{}));
    const ures = tx.waitUninstall(io, useq, 3, &closing, uninstall_wait_polls);
    try std.testing.expect(ures.ok);
    try std.testing.expectEqual(useq, ures.tx_id);

    // Closing the host breaks the wait loop.
    closing.store(true, .release);
    const seq2 = try tx.submitInstall(io, a, 1, "src", "X", false);
    const closed = tx.waitInstall(io, seq2, 1, &closing, install_wait_polls);
    try std.testing.expectEqual(InstallOutcome.timeout, closed.outcome);
}

test "day0 cuda: install renderInstallJson carries the Metal wire contract keys per outcome" {
    const a = std.testing.allocator;
    var r: InstallResult = .{ .ok = true, .installed = true, .outcome = .installed, .tx_id = 7, .open_id = 2, .gain_pct = 12.5, .baseline_us = 40.0, .candidate_us = 35.0, .journal_depth = 1, .passed_exact = true, .bit_exact = true };
    r.setTarget("day0_gemv_2048x4096");
    r.setLabel("LAB-QMV");
    r.setLog("compiled clean");
    const body = try renderInstallJson(a, &r);
    defer a.free(body);
    for ([_][]const u8{ "\"ok\":true", "\"installed\":true", "\"outcome\":\"installed\"", "\"target_kind\":\"open\"", "\"target_id\":2", "\"code_sha256\":\"", "\"passed_exact\":true", "\"bit_exact\":true", "\"gain_pct\":12.50", "\"journal_depth\":1", "\"compiler_log\":\"compiled clean\"", "\"tx_id\":7" }) |frag| {
        try std.testing.expect(std.mem.indexOf(u8, body, frag) != null);
    }

    var rej: InstallResult = .{ .ok = true, .outcome = .slower_than_incumbent, .open_id = 9, .passed_exact = true, .bit_exact = true, .gain_pct = -2.0 };
    rej.setLog("0-ULP exact open kernel did not beat incumbent");
    const body2 = try renderInstallJson(a, &rej);
    defer a.free(body2);
    try std.testing.expect(std.mem.indexOf(u8, body2, "\"outcome\":\"slower_than_incumbent\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body2, "\"installed\":false") != null);
}

test "day0 cuda: install uninstall and check renderers expose journal and witness state" {
    const a = std.testing.allocator;
    var u: UninstallResult = .{ .ok = true, .open_id = 4, .tx_id = 11, .restored_tx_id = 9, .undo_ms = 0.4, .journal_depth = 2 };
    u.setMsg("Instant <1ms journal undo on day0_qmv -> CUSTOM (0.40 ms)");
    const ubody = try renderUninstallJson(a, &u);
    defer a.free(ubody);
    for ([_][]const u8{ "\"ok\":true", "\"target_kind\":\"open\"", "\"target_id\":4", "\"restored_tx_id\":9", "\"journal_depth\":2", "\"message\":\"Instant" }) |frag| {
        try std.testing.expect(std.mem.indexOf(u8, ubody, frag) != null);
    }

    var c: CheckResult = .{ .found = true, .open_id = 4, .custom = true, .evolved = true, .witness_calls = 17, .journal_depth = 2, .gain_pct = 8.0 };
    c.target_len = @intCast((std.fmt.bufPrint(&c.target_buf, "day0_qmv_2048x4096", .{}) catch unreachable).len);
    const cbody = try renderCheckJson(a, &c);
    defer a.free(cbody);
    try std.testing.expect(std.mem.indexOf(u8, cbody, "\"witness_status\":\"proven\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cbody, "\"custom\":true") != null);
    var base: CheckResult = .{ .found = true, .open_id = 4 };
    const bbody = try renderCheckJson(a, &base);
    defer a.free(bbody);
    try std.testing.expect(std.mem.indexOf(u8, bbody, "\"witness_status\":\"baseline\"") != null);
}
