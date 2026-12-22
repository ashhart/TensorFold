//! Synchronous Open-Kernel transaction coordinator: ~150ms custom Metal 4 install, <1ms journal undo, witness checks.
const std = @import("std");
const mtl = @import("metal");
const fg = @import("genome.zig");
const pol = @import("policy.zig");
const st = @import("state.zig");
const rc = @import("receipts.zig");
const sb = @import("sandbox.zig");
const open = @import("open_kernels.zig");
const rt = @import("runtime.zig");
const exec = @import("tx_exec.zig");
const Allocator = std.mem.Allocator;

pub const PendingKind = enum(u8) { matmul, open_kernel };

pub const PendingInstall = struct {
    seq: u64,
    kind: PendingKind,
    target_id: u32,
    spec_force: bool,
    label_buf: [48]u8 = @splat(0),
    label_len: u8 = 0,
    t0_ns: i96,
    matmul: ?sb.CompileResult = null,
    open_res: ?open.OpenCompileResult = null,

    pub fn label(p: *const PendingInstall) []const u8 {
        return if (p.label_len > 0) p.label_buf[0..p.label_len] else "CUSTOM";
    }

    pub fn drop(p: *PendingInstall, gpa: Allocator) void {
        if (p.matmul) |*c| {
            c.projection.deinit();
            gpa.free(c.source_owned);
            p.matmul = null;
        }
        if (p.open_res) |*o| {
            o.pipe.deinit();
            gpa.free(o.source_owned);
            p.open_res = null;
        }
    }
};

pub const PendingUninstall = struct {
    seq: u64,
    kind: PendingKind,
    target_id: u32,
    t0_ns: i96,
};

pub const TxBridge = struct {
    api_mutex: std.Io.Mutex = .init,
    tx_mutex: std.Io.Mutex = .init,
    tx_done: std.Io.Condition = .init,
    next_seq: u64 = 1,
    done_install_seq: u64 = 0,
    done_uninstall_seq: u64 = 0,
    wait_slice_ms: i64 = 50,
    install_wait_iters: usize = 300,
    uninstall_wait_iters: usize = 100,
    pending_install: ?PendingInstall = null,
    pending_uninstall: ?PendingUninstall = null,
    last_install: sb.InstallResult = .{},
    last_uninstall: sb.UninstallResult = .{},
    open_mutex: std.Io.Mutex = .init,
    open_targets: [open.max_open_kernels]open.OpenTarget = @splat(.{}),
    open_count: usize = 0,
    /// Engine-thread-only mirror of open_count for zero-mutex hot-path dispatch.
    engine_open_count: usize = 0,

    pub fn deinit(t: *TxBridge, gpa: Allocator) void {
        if (t.pending_install) |*p| p.drop(gpa);
        t.pending_install = null;
        t.pending_uninstall = null;
        for (t.open_targets[0..t.open_count]) |*ot| ot.deinit(gpa);
        t.open_count = 0;
        t.engine_open_count = 0;
    }

    pub fn hasPending(t: *TxBridge, io: std.Io) bool {
        t.tx_mutex.lockUncancelable(io);
        defer t.tx_mutex.unlock(io);
        return t.pending_install != null or t.pending_uninstall != null;
    }

    pub fn resetOpenTargets(t: *TxBridge, gpa: Allocator, io: std.Io) void {
        t.open_mutex.lockUncancelable(io);
        defer t.open_mutex.unlock(io);
        for (t.open_targets[0..t.open_count]) |*ot| {
            if (ot.active_pipe) |p| p.deinit();
            ot.active_pipe = null;
            ot.active_launch = .{};
            ot.active_verified_rows = .{};
            for (ot.journal[0..ot.journal_len]) |*j| j.deinit(gpa);
            ot.journal_len = 0;
            if (ot.active_source) |s| gpa.free(s);
            ot.active_source = null;
            ot.active_sha256 = ot.base_sha256;
            ot.active_us = ot.baseline_us;
            ot.active_tgem = ot.base_tgem;
            ot.active_occ = ot.base_occ;
            ot.gain_pct = 0;
            ot.custom = false;
            ot.label_len = 0;
            ot.tx_id = 0;
            ot.witness_calls.store(0, .monotonic);
        }
    }
};

pub fn observeAndDispatchDay0(
    m: *rt.Myelin,
    kind: open.OpenKind,
    k: u32,
    n: u32,
    bits: u8,
    group: u16,
    source_text: []const u8,
    baseline: mtl.Pipeline,
    rows: u32,
) open.OpenDispatch {
    const key: open.OpenKey = .{ .kind = kind, .k = k, .n = n, .xs = (bits == 4), .bits = bits, .group = group };
    return observeAndDispatchKey(m, key, source_text, baseline, rows);
}

/// Lock-free hot-path Open-Kernel dispatch (acquires open_mutex only on first registration of a new key).
pub fn observeAndDispatchOpen(
    m: *rt.Myelin,
    kind: open.OpenKind,
    k: u32,
    n: u32,
    xs: bool,
    source_text: []const u8,
    baseline: mtl.Pipeline,
    rows: u32,
) open.OpenDispatch {
    const bits: u8 = if (kind == .day0_qmv or kind == .day0_qmm or kind == .day0_qmv_gate_up) (if (xs) 4 else 8) else 0;
    const group: u16 = if (bits > 0) 64 else 0;
    const key: open.OpenKey = .{ .kind = kind, .k = k, .n = n, .xs = xs, .bits = bits, .group = group };
    return observeAndDispatchKey(m, key, source_text, baseline, rows);
}

fn observeAndDispatchKey(
    m: *rt.Myelin,
    key: open.OpenKey,
    source_text: []const u8,
    baseline: mtl.Pipeline,
    rows: u32,
) open.OpenDispatch {
    const ex = @import("exact.zig");
    if (key.kind.isDay0()) {
        if (!ex.day0OpenServes(key.kind, rows)) return .{ .pipe = baseline };
    } else if (!ex.openServes(rows)) {
        return .{ .pipe = baseline }; // non-Day0 Q27 helpers serve one row only
    }
    for (m.tx.open_targets[0..m.tx.engine_open_count]) |*ot| {
        if (!std.meta.eql(ot.key, key)) continue;
        ot.calls.store(ot.calls.load(.monotonic) + 1, .monotonic);
        if (m.state.currentMode() == .baseline) return .{ .pipe = baseline };
        if (ot.active_pipe) |p| {
            if (ot.active_verified_rows.contains(rows)) {
                ot.witness_calls.store(ot.witness_calls.load(.monotonic) + 1, .monotonic);
                return .{ .pipe = p, .launch = ot.active_launch };
            }
        }
        return .{ .pipe = baseline };
    }
    var added_day0 = false;
    m.tx.open_mutex.lockUncancelable(m.io);
    if (m.tx.open_count < open.max_open_kernels) {
        const idx = m.tx.open_count;
        const sha = rc.sha256Hex(source_text);
        const owned = m.gpa.dupe(u8, source_text) catch null;
        m.tx.open_targets[idx] = .{
            .id = @intCast(idx + 1),
            .key = key,
            .baseline_pipe = baseline,
            .has_baseline = true,
            .baseline_source = owned,
            .base_sha256 = sha,
            .active_sha256 = sha,
            .calls = .init(1),
            .base_tgem = @intCast(baseline.staticThreadgroupBytes()),
            .active_tgem = @intCast(baseline.staticThreadgroupBytes()),
            .base_occ = @intCast(baseline.maxThreads()),
            .active_occ = @intCast(baseline.maxThreads()),
        };
        m.tx.open_count = idx + 1;
        m.tx.engine_open_count = idx + 1;
        added_day0 = key.kind.isDay0();
    }
    m.tx.open_mutex.unlock(m.io);
    if (added_day0) m.signalBg();
    return .{ .pipe = baseline };
}

/// Lock-free engine-thread check whether `(kind, k, n, xs)` is already registered in the Open Kernel table.
pub fn hasOpenTarget(m: *rt.Myelin, kind: open.OpenKind, k: u32, n: u32, xs: bool) bool {
    const key: open.OpenKey = .{ .kind = kind, .k = k, .n = n, .xs = xs };
    for (m.tx.open_targets[0..m.tx.engine_open_count]) |*ot| if (std.meta.eql(ot.key, key)) return true;
    return false;
}

/// Synchronously compiles, 0-ULP verifies, A-B-B-A benchmarks, and hot-swaps custom Metal 4 source (~150ms).
pub fn installCustom(m: *rt.Myelin, spec: sb.CustomSpec, a: Allocator) ![]u8 {
    const t0 = std.Io.Clock.awake.now(m.io).toNanoseconds();
    var res: sb.InstallResult = .{};
    res.setLabel(spec.label);
    const is_open = spec.open_id > 0;
    res.target_kind = if (is_open) .open else .matmul;
    res.target_id = if (is_open) spec.open_id else spec.shape_id;
    res.code_sha256 = rc.sha256Hex(spec.source);

    if (is_open) {
        const info = lookupOpenInfo(m, spec.open_id) orelse {
            res.outcome = .not_found;
            res.setLog("open_id not found");
            return sb.renderInstallJson(a, &res);
        };
        res.setTarget(info.kind.name());
        if (sb.validateOpenSource(spec.source, info.kind.entryName())) |why| {
            res.outcome = .validation_error;
            res.setLog(why);
            return sb.renderInstallJson(a, &res);
        }
        var err_buf: [sb.compiler_log_cap]u8 = @splat(0);
        var err_len: usize = 0;
        var cms: f64 = 0;
        const compiled = open.compileOpenKernel(m.gpa, m.io, m.device, info.kind, spec.source, &err_buf, &err_len, &cms) catch {
            res.outcome = .compile_error;
            res.compile_ms = cms;
            res.total_ms = elapsedMs(m.io, t0);
            res.setLog(if (err_len > 0) err_buf[0..err_len] else "Metal compiler rejected source");
            res.tx_id = recordCompileFail(m, .open, spec.open_id, info.kind.name(), spec.label, res.code_sha256, cms, res.log_buf[0..res.log_len]);
            return sb.renderInstallJson(a, &res);
        };
        return dispatchPendingInstall(m, a, .{
            .seq = 0,
            .kind = .open_kernel,
            .target_id = spec.open_id,
            .spec_force = spec.force_if_exact,
            .t0_ns = t0,
            .open_res = compiled,
        }, spec.label);
    }

    const sinfo = lookupShapeInfo(m, spec.shape_id) orelse {
        res.outcome = .not_found;
        res.setLog("shape_id not found");
        return sb.renderInstallJson(a, &res);
    };
    res.setTarget(sinfo.role[0..sinfo.role_len]);
    if (sb.validateMatmulSource(spec.source, spec.row_mult, spec.tile_mult, spec.sg_m)) |why| {
        res.outcome = .validation_error;
        res.setLog(why);
        return sb.renderInstallJson(a, &res);
    }
    var err_buf: [sb.compiler_log_cap]u8 = @splat(0);
    var err_len: usize = 0;
    var cms: f64 = 0;
    const compiled = sb.compileCustomMatmul(m.gpa, m.io, m.device, sinfo.key, sinfo.base_genome, spec, &err_buf, &err_len, &cms) catch {
        res.outcome = .compile_error;
        res.compile_ms = cms;
        res.total_ms = elapsedMs(m.io, t0);
        res.setLog(if (err_len > 0) err_buf[0..err_len] else "Metal compiler rejected source");
        res.tx_id = recordCompileFail(m, .matmul, spec.shape_id, sinfo.role[0..sinfo.role_len], spec.label, res.code_sha256, cms, res.log_buf[0..res.log_len]);
        return sb.renderInstallJson(a, &res);
    };
    return dispatchPendingInstall(m, a, .{
        .seq = 0,
        .kind = .matmul,
        .target_id = spec.shape_id,
        .spec_force = spec.force_if_exact,
        .t0_ns = t0,
        .matmul = compiled,
    }, spec.label);
}

/// Synchronously pops the multi-step journal stack on the engine thread in <1ms with zero recompilation.
pub fn uninstallTarget(m: *rt.Myelin, shape_id: u32, open_id: u32, a: Allocator) ![]u8 {
    m.tx.api_mutex.lockUncancelable(m.io);
    defer m.tx.api_mutex.unlock(m.io);
    const t0 = std.Io.Clock.awake.now(m.io).toNanoseconds();
    const is_open = open_id > 0;
    const tid = if (is_open) open_id else shape_id;
    m.tx.tx_mutex.lockUncancelable(m.io);
    const seq = m.tx.next_seq;
    m.tx.next_seq += 1;
    m.tx.pending_uninstall = .{
        .seq = seq,
        .kind = if (is_open) .open_kernel else .matmul,
        .target_id = tid,
        .t0_ns = t0,
    };
    m.tx.tx_mutex.unlock(m.io);
    m.notifyEngine();

    m.tx.tx_mutex.lockUncancelable(m.io);
    var waits: usize = 0;
    while (m.tx.done_uninstall_seq != seq and waits < m.tx.uninstall_wait_iters and !m.stopping.load(.acquire)) : (waits += 1) {
        m.tx.tx_done.waitTimeout(m.io, &m.tx.tx_mutex, .{ .duration = .{ .raw = .fromMilliseconds(m.tx.wait_slice_ms), .clock = .awake } }) catch {};
    }
    const res = if (m.tx.done_uninstall_seq == seq) m.tx.last_uninstall else blk: {
        if (m.tx.pending_uninstall) |u| if (u.seq == seq) {
            m.tx.pending_uninstall = null;
        };
        var fail: sb.UninstallResult = .{ .ok = false, .target_id = tid, .target_kind = if (is_open) .open else .matmul };
        pol.copyTrunc(&fail.msg_buf, &fail.msg_len, "Engine thread busy; journal undo timed out");
        break :blk fail;
    };
    m.tx.tx_mutex.unlock(m.io);
    return sb.renderUninstallJson(a, &res);
}

/// Reports live execution witness proof (`proven` vs `zero_witness` vs `baseline`) and journal depth.
pub fn checkTarget(m: *rt.Myelin, shape_id: u32, open_id: u32, a: Allocator) ![]u8 {
    var res: sb.CheckResult = .{};
    if (open_id > 0) {
        res.target_kind = .open;
        res.target_id = open_id;
        m.tx.open_mutex.lockUncancelable(m.io);
        for (m.tx.open_targets[0..m.tx.open_count]) |*ot| {
            if (ot.id != open_id) continue;
            res.found = true;
            pol.copyTrunc(&res.target_buf, &res.target_len, ot.key.kind.name());
            pol.copyTrunc(&res.dna_buf, &res.dna_len, ot.label());
            res.code_sha256 = ot.active_sha256;
            res.custom = ot.custom;
            res.evolved = ot.active_pipe != null;
            res.bit_exact = ot.bit_exact;
            res.witness_calls = ot.witness_calls.load(.monotonic);
            res.journal_depth = @intCast(ot.journal_len);
            res.baseline_us = ot.baseline_us;
            res.active_us = ot.active_us;
            res.gain_pct = ot.gain_pct;
            res.active_tgem = ot.active_tgem;
            res.active_occ = ot.active_occ;
            break;
        }
        m.tx.open_mutex.unlock(m.io);
        return sb.renderCheckJson(a, &res);
    }

    res.target_kind = .matmul;
    res.target_id = shape_id;
    m.state.mutex.lockUncancelable(m.io);
    for (m.state.shapes[0..m.state.shape_count]) |*s| {
        if (s.id != shape_id) continue;
        res.found = true;
        pol.copyTrunc(&res.target_buf, &res.target_len, s.role());
        var dbuf: [48]u8 = undefined;
        const dna = if (s.custom and s.custom_label_len > 0) s.customLabel() else s.active_genome.formatDna(&dbuf);
        pol.copyTrunc(&res.dna_buf, &res.dna_len, dna);
        res.code_sha256 = s.code_sha256;
        res.custom = s.custom;
        res.evolved = s.promotions > 0 or s.custom;
        res.bit_exact = s.bit_exact;
        res.witness_calls = s.witness_calls;
        res.journal_depth = s.journal_depth;
        res.baseline_us = s.baseline_us;
        res.active_us = s.active_us;
        res.gain_pct = s.gain_pct;
        res.active_tgem = s.active_tgem_bytes;
        res.active_occ = s.active_max_threads;
        break;
    }
    if (shape_id > 0) {
        if (m.slotByShapeIdx(shape_id - 1)) |sl| {
            res.witness_calls = sl.witness_calls.load(.monotonic);
            res.journal_depth = @intCast(sl.journal.len);
            res.evolved = sl.evolved != null;
        }
    }
    m.state.mutex.unlock(m.io);
    return sb.renderCheckJson(a, &res);
}

/// Returns the active or baseline Metal 4 source for a non-matmul Open Kernel target.
pub fn sourceOpenJson(m: *rt.Myelin, a: Allocator, open_id: u32) !?[]u8 {
    m.tx.open_mutex.lockUncancelable(m.io);
    defer m.tx.open_mutex.unlock(m.io);
    for (m.tx.open_targets[0..m.tx.open_count]) |*ot| {
        if (ot.id != open_id) continue;
        var w: std.Io.Writer.Allocating = .init(a);
        errdefer w.deinit();
        const o = &w.writer;
        const wcalls = ot.witness_calls.load(.monotonic);
        try o.print("{{\"id\":{d},\"target_kind\":\"open\",\"role\":\"{s}\",\"entry\":\"{s}\",\"k\":{d},\"n\":{d},\"xs\":{},\"dna\":", .{
            ot.id,
            ot.key.kind.name(),
            ot.key.kind.entryName(),
            ot.key.k,
            ot.key.n,
            ot.key.xs,
        });
        try pol.writeJsonString(o, ot.label());
        try o.print(",\"code_sha256\":\"{s}\",\"custom\":{},\"evolved\":{},\"witness_calls\":{d},\"journal_depth\":{d},\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"base_occ\":{d},\"active_occ\":{d},\"base_tgem\":{d},\"active_tgem\":{d},\"launch_tg\":[{d},{d},{d}],\"launch_tgem\":{d},\"bit_exact\":{},\"gain_pct\":{d:.2},\"lineage\":[],\"source\":", .{
            ot.active_sha256,
            ot.custom,
            ot.active_pipe != null,
            wcalls,
            ot.journal_len,
            ot.baseline_us,
            ot.active_us,
            ot.base_occ,
            ot.active_occ,
            ot.base_tgem,
            ot.active_tgem,
            ot.active_launch.tg_x,
            ot.active_launch.tg_y,
            ot.active_launch.tg_z,
            ot.active_launch.tgem_bytes,
            ot.bit_exact,
            ot.gain_pct,
        });
        try pol.writeJsonString(o, ot.active_source orelse ot.baseline_source orelse "// Open kernel source unavailable\n");
        try o.writeByte('}');
        return try w.toOwnedSlice();
    }
    return null;
}

/// Runs one pending custom install or <1ms journal undo transaction on the engine thread.
pub fn stepTxOnEngineThread(m: *rt.Myelin, residency: ?mtl.ResidencySet.Follow) bool {
    const maybe_undo = blk: {
        m.tx.tx_mutex.lockUncancelable(m.io);
        defer m.tx.tx_mutex.unlock(m.io);
        const u = m.tx.pending_uninstall;
        m.tx.pending_uninstall = null;
        break :blk u;
    };
    if (maybe_undo) |u| {
        const res = exec.executeUninstall(m, u, residency);
        m.tx.tx_mutex.lockUncancelable(m.io);
        m.tx.last_uninstall = res;
        m.tx.done_uninstall_seq = u.seq;
        m.tx.tx_done.broadcast(m.io);
        m.tx.tx_mutex.unlock(m.io);
        return true;
    }

    const maybe_inst = blk: {
        m.tx.tx_mutex.lockUncancelable(m.io);
        defer m.tx.tx_mutex.unlock(m.io);
        const p = m.tx.pending_install;
        m.tx.pending_install = null;
        break :blk p;
    };
    if (maybe_inst) |p_val| {
        var p = p_val;
        const res = exec.executeInstall(m, &p, residency);
        p.drop(m.gpa);
        m.tx.tx_mutex.lockUncancelable(m.io);
        m.tx.last_install = res;
        m.tx.done_install_seq = p.seq;
        m.tx.tx_done.broadcast(m.io);
        m.tx.tx_mutex.unlock(m.io);
        return true;
    }
    return false;
}

pub fn dispatchPendingInstall(m: *rt.Myelin, a: Allocator, init_p: PendingInstall, label: []const u8) ![]u8 {
    m.tx.api_mutex.lockUncancelable(m.io);
    defer m.tx.api_mutex.unlock(m.io);
    var p = init_p;
    pol.copyTrunc(&p.label_buf, &p.label_len, label);
    m.tx.tx_mutex.lockUncancelable(m.io);
    const seq = m.tx.next_seq;
    m.tx.next_seq += 1;
    p.seq = seq;
    if (m.tx.pending_install) |*old| old.drop(m.gpa);
    m.tx.pending_install = p;
    m.tx.tx_mutex.unlock(m.io);
    m.notifyEngine();

    m.tx.tx_mutex.lockUncancelable(m.io);
    var waits: usize = 0;
    while (m.tx.done_install_seq != seq and waits < m.tx.install_wait_iters and !m.stopping.load(.acquire)) : (waits += 1) {
        m.tx.tx_done.waitTimeout(m.io, &m.tx.tx_mutex, .{ .duration = .{ .raw = .fromMilliseconds(m.tx.wait_slice_ms), .clock = .awake } }) catch {};
    }
    const res = if (m.tx.done_install_seq == seq) m.tx.last_install else blk: {
        if (m.tx.pending_install) |*left| if (left.seq == seq) {
            left.drop(m.gpa);
            m.tx.pending_install = null;
        };
        var fail: sb.InstallResult = .{ .ok = false, .outcome = .timeout, .target_id = p.target_id, .target_kind = if (p.kind == .open_kernel) .open else .matmul };
        fail.setLog("Engine thread busy; custom kernel verification timed out");
        break :blk fail;
    };
    m.tx.tx_mutex.unlock(m.io);
    return sb.renderInstallJson(a, &res);
}

const ShapeLookup = struct { key: fg.ShapeKey, base_genome: fg.Genome, role: [24]u8, role_len: u8 };
fn lookupShapeInfo(m: *rt.Myelin, shape_id: u32) ?ShapeLookup {
    if (shape_id == 0) return null;
    m.state.mutex.lockUncancelable(m.io);
    defer m.state.mutex.unlock(m.io);
    if (shape_id - 1 >= m.state.shape_count) return null;
    const s = &m.state.shapes[shape_id - 1];
    return .{ .key = s.key, .base_genome = s.baseline_genome, .role = s.role_buf, .role_len = s.role_len };
}

const OpenLookup = struct { kind: open.OpenKind };
fn lookupOpenInfo(m: *rt.Myelin, open_id: u32) ?OpenLookup {
    if (open_id == 0) return null;
    m.tx.open_mutex.lockUncancelable(m.io);
    defer m.tx.open_mutex.unlock(m.io);
    if (open_id - 1 >= m.tx.open_count) return null;
    return .{ .kind = m.tx.open_targets[open_id - 1].key.kind };
}

fn recordCompileFail(m: *rt.Myelin, kind: rc.TargetKind, tid: u32, tname: []const u8, lbl: []const u8, sha: [64]u8, cms: f64, log: []const u8) u64 {
    m.state.mutex.lockUncancelable(m.io);
    defer m.state.mutex.unlock(m.io);
    return m.state.ledger.append(m.gpa, m.io, .{
        .ts_ms = st.nowMs(m.io),
        .action = .compile_fail,
        .target_kind = kind,
        .target_id = tid,
        .target_name = tname,
        .origin = "custom",
        .dna = lbl,
        .code_sha256 = sha,
        .compile_ms = cms,
        .bit_exact = false,
        .compiler_log = log,
        .note = "Fail-closed Metal 4 compiler rejection",
    });
}

pub fn elapsedMs(io: std.Io, t0: i96) f64 {
    return @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
}

/// Pushes a matmul slot's current active pipeline and metadata onto its <1ms zero-recompile journal stack.
pub fn pushMatmulJournal(m: *rt.Myelin, sl: *rt.EngineSlot, shape_idx: usize, residency: ?mtl.ResidencySet.Follow) void {
    m.state.mutex.lockUncancelable(m.io);
    defer m.state.mutex.unlock(m.io);
    pushMatmulJournalLocked(m, sl, shape_idx, residency);
}

pub fn pushMatmulJournalLocked(m: *rt.Myelin, sl: *rt.EngineSlot, shape_idx: usize, residency: ?mtl.ResidencySet.Follow) void {
    if (shape_idx >= m.state.shape_count) return;
    const rec = &m.state.shapes[shape_idx];
    var dbuf: [48]u8 = undefined;
    var entry: sb.JournalEntry = .{
        .projection = sl.evolved,
        .genome = rec.active_genome,
        .source = rec.active_source,
        .code_sha256 = rec.code_sha256,
        .tx_id = rec.tx_id,
        .us = rec.active_us,
        .gain_pct = rec.gain_pct,
        .tgem_bytes = rec.active_tgem_bytes,
        .max_threads = rec.active_max_threads,
        .bit_exact = rec.bit_exact,
        .custom = rec.custom,
    };
    const dna = if (rec.custom and rec.custom_label_len > 0) rec.customLabel() else rec.active_genome.formatDna(&dbuf);
    pol.copyTrunc(&entry.dna_buf, &entry.dna_len, dna);
    rec.active_source = null;
    sl.journal.push(m.gpa, residency, entry);
}

/// Syncs live atomic execution-witness counters from engine slots into telemetry state before JSON rendering.
pub fn flushWitnessCounts(m: *rt.Myelin) void {
    m.state.mutex.lockUncancelable(m.io);
    defer m.state.mutex.unlock(m.io);
    for (m.slots[0..m.slot_count]) |*sl| {
        if (sl.shape_idx < m.state.shape_count) {
            m.state.shapes[sl.shape_idx].witness_calls = sl.witness_calls.load(.monotonic);
            m.state.shapes[sl.shape_idx].journal_depth = @intCast(sl.journal.len);
        }
    }
}
