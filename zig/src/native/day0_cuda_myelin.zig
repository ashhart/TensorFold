//! Day-0 CUDA /v1/myelin surface: NVRTC install, journal undo, and witness/source JSON on GB10/SM120.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const host = @import("day0_cuda.zig");
const my = cuda.myelin;
const Allocator = std.mem.Allocator;
const Host = host.Host;
const nowNs = host.nowNs;

fn of(p: *anyopaque) *Host {
    return @ptrCast(@alignCast(p));
}

pub fn statusJsonFn(p: *anyopaque, a: Allocator) Allocator.Error![]u8 {
    const h = of(p);
    return h.tuner.renderStatusJson(a) catch return error.OutOfMemory;
}

/// GET /v1/myelin/export-pckg?open_id=N: 1-based open kernel ids, matching Metal's open_targets ids.
pub fn exportPckgJsonFn(p: *anyopaque, a: Allocator, _: u32, oid: u32) Allocator.Error!?[]u8 {
    const h = of(p);
    return h.tuner.renderPckgJson(a, oid) catch return null;
}

/// POST /v1/myelin/install: queues the NVRTC install onto the engine thread and waits for its verdict.
pub fn installJsonFn(p: *anyopaque, a: Allocator, spec: api.MyelinInstallSpec) Allocator.Error![]u8 {
    const h = of(p);
    var res = submitInstall(h, spec) catch return error.OutOfMemory;
    return my.day0_install.renderInstallJson(a, &res) catch return error.OutOfMemory;
}

fn submitInstall(h: *Host, spec: api.MyelinInstallSpec) !my.day0_install.InstallResult {
    if (spec.shape_id != 0 or spec.open_id == 0 or spec.open_id > h.tuner.target_count) {
        var res: my.day0_install.InstallResult = .{ .outcome = .not_found, .open_id = spec.open_id };
        res.setLog(if (spec.open_id == 0) "Day-0 CUDA has no matmul shape targets; pass open_id" else "open_id not found");
        return res;
    }
    const seq = try h.install_tx.submitInstall(h.io, h.gpa, spec.open_id, spec.source, spec.label, spec.force_if_exact);
    api.LaneHost.wakeForMyelin(&h.host);
    return h.install_tx.waitInstall(h.io, seq, spec.open_id, &h.host.closing, my.day0_install.install_wait_polls);
}

/// POST /v1/myelin/uninstall: queues the <1ms journal undo onto the engine thread and waits for it.
pub fn uninstallJsonFn(p: *anyopaque, a: Allocator, _: u32, oid: u32) Allocator.Error![]u8 {
    const h = of(p);
    var res = submitUninstall(h, oid) catch return error.OutOfMemory;
    return my.day0_install.renderUninstallJson(a, &res) catch return error.OutOfMemory;
}

fn submitUninstall(h: *Host, oid: u32) !my.day0_install.UninstallResult {
    if (oid == 0 or h.tuner.checkOpen(oid) == null) {
        var res: my.day0_install.UninstallResult = .{ .open_id = oid };
        res.setMsg(if (oid == 0) "Day-0 CUDA has no matmul shape targets; pass open_id" else "open_id not found");
        return res;
    }
    const seq = try h.install_tx.submitUninstall(h.io, h.gpa, oid);
    api.LaneHost.wakeForMyelin(&h.host);
    return h.install_tx.waitUninstall(h.io, seq, oid, &h.host.closing, my.day0_install.uninstall_wait_polls);
}

/// GET /v1/myelin/check?open_id=N: live witness counters for an open kernel target.
pub fn checkJsonFn(p: *anyopaque, a: Allocator, _: u32, oid: u32) Allocator.Error![]u8 {
    const h = of(p);
    var res = h.tuner.checkOpen(oid) orelse my.day0_install.CheckResult{ .open_id = oid };
    return my.day0_install.renderCheckJson(a, &res) catch return error.OutOfMemory;
}

/// GET /v1/myelin/source?open_id=N: live kernel source (installed NVRTC source, else the baseline marker).
pub fn sourceOpenJsonFn(p: *anyopaque, a: Allocator, oid: u32) Allocator.Error!?[]u8 {
    const h = of(p);
    return h.tuner.openSourceJson(a, oid) catch return error.OutOfMemory;
}

/// Engine-thread executor for queued install/uninstall transactions; same serialization as tuner steps.
pub const TxRunner = struct {
    h: *Host,
    pub fn install(r: TxRunner, op: my.day0_install.PendingOp) my.day0_install.InstallResult {
        const h = r.h;
        return h.tuner.installCustom(op.open_id - 1, op.source orelse "", op.label(), op.force, op.seq, &h.driver, &h.nv, h.engine.stream, h.engine.baselines(), 4);
    }
    pub fn uninstall(r: TxRunner, op: my.day0_install.PendingOp) my.day0_install.UninstallResult {
        const h = r.h;
        const t0 = nowNs(h.io);
        var res: my.day0_install.UninstallResult = .{ .open_id = op.open_id };
        if (!h.tuner.undo(op.open_id - 1)) {
            res.setMsg("Journal stack empty; already at baseline");
            return res;
        }
        const snap = h.tuner.checkOpen(op.open_id) orelse return res;
        res.ok = true;
        res.restored_tx_id = snap.tx_id;
        res.restored_sha256 = snap.code_sha256;
        res.journal_depth = snap.journal_depth;
        res.undo_ms = @as(f64, @floatFromInt(nowNs(h.io) - t0)) / 1e6;
        const dna = if (snap.dna_len > 0) snap.dna() else "BASELINE";
        const msg = std.fmt.bufPrint(&res.msg_buf, "Instant <1ms journal undo on {s} -> {s} ({d:.3} ms)", .{ snap.target_buf[0..snap.target_len], dna, res.undo_ms }) catch "Undid open kernel";
        res.msg_len = @intCast(msg.len);
        return res;
    }
};
