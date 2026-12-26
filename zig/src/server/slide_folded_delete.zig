//! Folded fact deletion: request-owned revived IDs, durable graph recovery and honest per-ID outcomes.
const std = @import("std");
const api = @import("engine_api");
const sse = @import("sse.zig");
const log = @import("log.zig");
const slide = @import("slide.zig");
const slide_graph = @import("slide_graph.zig");
const graph_delete = @import("slide_graph_delete.zig");
const recovery = @import("slide_graph_recovery.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

const PendingHook = struct {
    srv: *Server,
    a: Allocator,
    target: u32,
    target_fp: recovery.Fingerprint,
    target_state: ?slide_graph.State,
    reason: []const u8,
    facts: []const slide_graph.Fact,

    fn persist(ctx: *anyopaque, parent_id: u32, restored_ids: []const u32) anyerror!void {
        const h: *PendingHook = @ptrCast(@alignCast(ctx));
        const path = h.srv.slide.path orelse return;
        const refs = try h.a.alloc(recovery.RestoredRef, restored_ids.len);
        for (restored_ids, refs) |rid, *r| {
            r.* = .{ .id = rid, .fp = recovery.fingerprintFor(h.facts, rid) };
        }
        try recovery.append(h.a, h.srv.io, path, .{
            .target = h.target,
            .target_fp = h.target_fp,
            .target_state = h.target_state,
            .restored = refs,
            .reason = h.reason,
        });
        _ = parent_id;
    }
};

const RecoverFailure = struct { target: u32, message: []const u8 };

const RecoverReport = struct {
    ok: bool = true,
    message: []const u8 = "",
    settled: std.ArrayList(u32) = .empty,
    failures: std.ArrayList(RecoverFailure) = .empty,

    fn failed(r: *const RecoverReport, id: u32) ?[]const u8 {
        for (r.failures.items) |f| if (f.target == id) return f.message;
        return null;
    }
};

const Probe = struct { ok: bool, units: u32 = 0, active: u32 = 0, err: []const u8 = "" };

fn probeParent(srv: *Server, id: u32) Probe {
    if (id == 0) return .{ .ok = true };
    const res = srv.engine.memoryOp(&.{ .parent_active = id });
    if (res.err) |msg| return .{ .ok = false, .err = msg };
    return .{ .ok = true, .units = res.parent_units, .active = res.parent_active_units };
}

fn settledContains(ids: []const u32, id: u32) bool {
    return std.mem.indexOfScalar(u32, ids, id) != null;
}

fn stateName(srv: *Server, id: u32) []const u8 {
    const b = graph_delete.brief(&srv.slide, id) orelse return "unknown";
    return @tagName(b.state);
}

fn addFailure(report: *RecoverReport, a: Allocator, target: u32, message: []const u8) bool {
    report.failures.append(a, .{ .target = target, .message = message }) catch return false;
    return true;
}

/// A path-backed recovery needs a readable, unlocked, leased graph; mutex is released before any bank probe.
fn graphUnavailable(srv: *Server) ?[]const u8 {
    if (srv.slide.path == null) return null;
    srv.slide.mutex.lockUncancelable(srv.io);
    defer srv.slide.mutex.unlock(srv.io);
    if (srv.slide.usage_invalid) return "pending graph recovery is blocked: graph unavailable (usage_invalid); pending records are kept";
    if (srv.slide.busy) return "pending graph recovery is blocked: graph unavailable (busy); pending records are kept";
    if (srv.slide.lease == null) return "pending graph recovery is blocked: graph unavailable (lease missing); pending records are kept";
    return null;
}

/// Reconciles pending forget records; restores only graph-replaced parents still present and active in the bank.
fn recoverPending(srv: *Server, a: Allocator) RecoverReport {
    const path = srv.slide.path orelse return .{};
    if (graphUnavailable(srv)) |why| return .{ .ok = false, .message = why };
    const list = recovery.load(a, srv.io, path) catch |e| {
        return .{ .ok = false, .message = std.fmt.allocPrint(a, "pending graph recovery could not be read ({s})", .{@errorName(e)}) catch "pending graph recovery could not be read" };
    };
    if (list.items.len == 0) return .{};
    var remaining: std.ArrayList(recovery.Pending) = .empty;
    var report: RecoverReport = .{};
    for (list.items) |rec| {
        const facts = srv.slide.snapshot(a) catch return .{ .ok = false, .message = "out of memory during pending graph recovery" };
        const target_now = recovery.find(facts, rec.target);
        const compatible = if (rec.target_fp.present)
            (if (target_now) |f| recovery.matches(f, rec.target_fp) else true)
        else
            target_now == null; // a new fact now occupying the target id makes this record stale
        if (!compatible) continue;
        const target_probe = probeParent(srv, rec.target);
        if (!target_probe.ok) {
            remaining.append(a, rec) catch return .{ .ok = false, .message = "out of memory" };
            const msg = std.fmt.allocPrint(a, "pending graph recovery could not check the bank ({s})", .{target_probe.err}) catch "pending graph recovery could not check the bank";
            if (!addFailure(&report, a, rec.target, msg)) return .{ .ok = false, .message = "out of memory" };
            continue;
        }
        if (target_probe.units > 0) continue; // the forget did not commit: drop the stale pending record only
        var eligible: std.ArrayList(u32) = .empty;
        var probe_failed: ?[]const u8 = null;
        for (rec.restored) |ref| {
            if (ref.id == 0 or ref.id == rec.target) continue;
            if (std.mem.indexOfScalar(u32, eligible.items, ref.id) != null) continue;
            const rf = recovery.find(facts, ref.id) orelse continue;
            if (!recovery.matches(rf, ref.fp) or rf.state != .replaced) continue;
            const p = probeParent(srv, ref.id);
            if (!p.ok) {
                probe_failed = p.err;
                break;
            }
            if (p.units == 0 or p.active != p.units) continue;
            eligible.append(a, ref.id) catch return .{ .ok = false, .message = "out of memory" };
        }
        if (probe_failed) |why| {
            remaining.append(a, rec) catch return .{ .ok = false, .message = "out of memory" };
            const msg = std.fmt.allocPrint(a, "pending graph recovery could not check the bank ({s})", .{why}) catch "pending graph recovery could not check the bank";
            if (!addFailure(&report, a, rec.target, msg)) return .{ .ok = false, .message = "out of memory" };
            continue;
        }
        var preserve_target = false;
        if (target_now) |f| if (rec.target_state) |original| {
            if (f.state != original and f.state != .deleted and f.state != .deleting) preserve_target = true;
        };
        const mark_target = target_now != null and target_now.?.state != .deleted and !preserve_target;
        const needs_write = mark_target or eligible.items.len > 0;
        if (needs_write) {
            const reason = if (rec.reason.len > 0) rec.reason else "deleted on request";
            const note = std.fmt.allocPrint(a, "restored: superseding fact {d} was deleted", .{rec.target}) catch "restored";
            graph_delete.reconcile(&srv.slide, rec.target, slide.now(srv), reason, eligible.items, note, mark_target) catch |e| {
                remaining.append(a, rec) catch return .{ .ok = false, .message = "out of memory" };
                const msg = std.fmt.allocPrint(a, "pending graph recovery failed ({s})", .{@errorName(e)}) catch "pending graph recovery failed";
                if (!addFailure(&report, a, rec.target, msg)) return .{ .ok = false, .message = "out of memory" };
                log.line("slide(v6): pending graph recovery for fact {d} failed ({s})", .{ rec.target, @errorName(e) });
                continue;
            };
        }
        recovery.syncGraphDir(srv.io, path) catch |e| {
            remaining.append(a, rec) catch return .{ .ok = false, .message = "out of memory" };
            const msg = std.fmt.allocPrint(a, "pending graph recovery could not sync the graph directory ({s})", .{@errorName(e)}) catch "pending graph recovery could not sync the graph directory";
            if (!addFailure(&report, a, rec.target, msg)) return .{ .ok = false, .message = "out of memory" };
            log.line("slide(v6): pending graph recovery for fact {d} could not sync the graph directory ({s})", .{ rec.target, @errorName(e) });
            continue;
        };
        report.settled.append(a, rec.target) catch return .{ .ok = false, .message = "out of memory" };
    }
    if (remaining.items.len != list.items.len) {
        recovery.store(a, srv.io, path, remaining.items) catch |e| {
            report.ok = false;
            report.message = std.fmt.allocPrint(a, "pending graph recovery could not be recorded ({s})", .{@errorName(e)}) catch "pending graph recovery could not be recorded";
        };
    }
    return report;
}

const DetailCheck = union(enum) { ok: []const u32, bad: []const u8 };

fn validateDetail(target: u32, detail: *const api.memory_api.ForgetDetail) DetailCheck {
    const ids = detail.ids.items;
    if (detail.restored_total != @as(u32, @intCast(ids.len))) return .{ .bad = "revived parent count does not match the id list" };
    for (ids, 0..) |rid, i| {
        if (rid == 0) return .{ .bad = "revived parent id 0" };
        if (rid == target) return .{ .bad = "target id reported as a revived parent" };
        if (std.mem.indexOfScalar(u32, ids[0..i], rid) != null) return .{ .bad = "duplicate revived parent id" };
    }
    return .{ .ok = ids };
}

const ApplyResult = struct { ok: bool, message: []const u8 = "" };

fn applyFoldedGraph(srv: *Server, a: Allocator, id: u32, reason: []const u8, restored: []const u32, removed: u32, restored_total: u32) ApplyResult {
    const note = std.fmt.allocPrint(a, "restored: superseding fact {d} was deleted", .{id}) catch "restored";
    graph_delete.removeAndRestore(&srv.slide, id, slide.now(srv), reason, restored, note) catch |e| {
        log.line("slide(v6): fact {d} graph update failed ({s}); recovery pending", .{ id, @errorName(e) });
        return .{ .ok = false, .message = std.fmt.allocPrint(a, "deleted folded memory, but the graph file could not be written ({s}); recovery is pending", .{@errorName(e)}) catch "graph update failed; recovery pending" };
    };
    if (srv.slide.path) |path| {
        recovery.syncGraphDir(srv.io, path) catch |e| {
            log.line("slide(v6): fact {d} graph directory could not be synced ({s}); recovery pending", .{ id, @errorName(e) });
            return .{ .ok = false, .message = std.fmt.allocPrint(a, "graph updated, but the graph directory could not be synced ({s}); recovery is pending", .{@errorName(e)}) catch "graph directory could not be synced; recovery pending" };
        };
        if (removed != 0 or restored_total != 0) {
            recovery.removeTarget(a, srv.io, path, id) catch |e| {
                log.line("slide(v6): fact {d} pending recovery could not be cleared ({s})", .{ id, @errorName(e) });
                return .{ .ok = false, .message = std.fmt.allocPrint(a, "graph updated, but the pending recovery record could not be cleared ({s})", .{@errorName(e)}) catch "pending recovery could not be cleared" };
            };
        }
    }
    return .{ .ok = true };
}

const ForgetResult = struct {
    deleted: bool = false,
    state: []const u8 = "unknown",
    removed: u32 = 0,
    restored: u32 = 0,
    message: []const u8 = "",
};

fn forgetFolded(srv: *Server, a: Allocator, id: u32, reason: []const u8, facts: []const slide_graph.Fact, found: ?slide_graph.Fact, settled: bool) ForgetResult {
    const original_state = if (found) |f| @tagName(f.state) else "unknown";
    if (id == 0) return .{ .state = original_state, .message = "invalid fact id 0: the empty sentinel cannot be forgotten" };
    if (settled) return .{ .deleted = true, .state = "deleted", .message = "deleted: completed pending graph recovery" };
    var detail: api.memory_api.ForgetDetail = .{ .gpa = a };
    defer detail.deinit();
    var hook: PendingHook = .{
        .srv = srv,
        .a = a,
        .target = id,
        .target_fp = recovery.fingerprintFor(facts, id),
        .target_state = if (found) |f| f.state else null,
        .reason = reason,
        .facts = facts,
    };
    const before: ?api.memory_api.BeforeCommit = if (srv.slide.path != null) .{ .ctx = &hook, .persist = PendingHook.persist } else null;
    const res = srv.engine.memoryOp(&.{ .forget_parent_detailed = .{ .parent_id = id, .detail = &detail, .before_commit = before } });
    const err = detail.err orelse res.err;
    if (!detail.published) {
        return .{ .deleted = false, .state = original_state, .message = err orelse "folded memory did not publish; the graph is unchanged" };
    }
    switch (validateDetail(id, &detail)) {
        .ok => |restored| {
            const applied = applyFoldedGraph(srv, a, id, reason, restored, detail.removed, detail.restored_total);
            if (err) |msg| {
                if (!applied.ok) return .{
                    .deleted = false,
                    .state = original_state,
                    .removed = detail.removed,
                    .restored = detail.restored_total,
                    .message = std.fmt.allocPrint(a, "folded memory changed but persistence was incomplete ({s}); {s}", .{ msg, applied.message }) catch "persistence incomplete; graph recovery pending",
                };
                return .{
                    .deleted = false,
                    .state = if (found != null or detail.removed > 0) "deleted" else original_state,
                    .removed = detail.removed,
                    .restored = detail.restored_total,
                    .message = std.fmt.allocPrint(a, "folded memory changed but persistence was incomplete ({s}); graph updated", .{msg}) catch "persistence incomplete",
                };
            }
            if (!applied.ok) return .{
                .deleted = false,
                .state = original_state,
                .removed = detail.removed,
                .restored = detail.restored_total,
                .message = applied.message,
            };
            const base_msg = std.fmt.allocPrint(a, "deleted: removed {d} folded memory unit{s} cleanly (bit-exact revert)", .{ detail.removed, if (detail.removed == 1) "" else "s" }) catch "deleted";
            const msg = if (detail.restored_total > 0)
                std.fmt.allocPrint(a, "{s}; restored {d} superseded parent{s}", .{ base_msg, detail.restored_total, if (detail.restored_total == 1) "" else "s" }) catch base_msg
            else
                base_msg;
            return .{
                .deleted = detail.removed > 0,
                .state = if (found != null or detail.removed > 0) "deleted" else original_state,
                .removed = detail.removed,
                .restored = detail.restored_total,
                .message = msg,
            };
        },
        .bad => |why| {
            return .{
                .deleted = false,
                .state = original_state,
                .message = std.fmt.allocPrint(a, "revived parent report inconsistent ({s}); graph unchanged", .{why}) catch "revived parent report inconsistent",
            };
        },
    }
}

/// Refuses a new pin on a matching pending target verified absent from the bank; caller holds the learning lock.
pub fn pinRefusal(srv: *Server, a: Allocator, id: u32) !?[]const u8 {
    const path = srv.slide.path orelse return null;
    const list = recovery.load(a, srv.io, path) catch |e| {
        return try std.fmt.allocPrint(a, "pending deletion could not be checked ({s})", .{@errorName(e)});
    };
    var matched = false;
    var have_facts = false;
    var facts: []const slide_graph.Fact = &.{};
    for (list.items) |rec| {
        if (rec.target != id) continue;
        if (rec.target_fp.present) {
            if (!have_facts) {
                facts = try srv.slide.snapshot(a);
                have_facts = true;
            }
            if (!recovery.matches(recovery.find(facts, id), rec.target_fp)) continue;
        }
        matched = true;
        break;
    }
    if (!matched) return null;
    const probe = probeParent(srv, id);
    if (!probe.ok) return try std.fmt.allocPrint(a, "pending deletion could not be verified ({s})", .{probe.err});
    if (probe.units != 0) return null;
    return "fact has a pending deletion: finish the delete before pinning it";
}

/// Exact atomic deletion of one fact (standing policy, or all chunks+digest of a whole document) by parent ID.
pub fn forgetOne(srv: *Server, conn: *Conn, a: Allocator, id: u32, reason: []const u8) void {
    if (!@import("keyless_local.zig").authorizeAdmin(srv, conn, a, "forget a learned fact", false)) return;
    if (id == 0) return slide.refuse(conn, a, 400, "a fact's id is positive: id 0 is the empty sentinel and cannot be forgotten");
    if (!srv.teacher.learning.tryLock()) return slide.refuse(conn, a, 503, "a learn or delete request is running: send yours when it ends");
    defer srv.teacher.learning.unlock(srv.io);

    const rec = recoverPending(srv, a);
    const facts = srv.slide.snapshot(a) catch return slide.refuse(conn, a, 500, "out of memory");
    var found_fact: ?slide_graph.Fact = null;
    for (facts) |f| if (f.id == id) {
        found_fact = f;
        break;
    };

    sse.open(conn) catch return;
    var out: slide.Out = .{ .conn = conn, .a = a };
    if (found_fact) |f| {
        out.event("fact", .{ .id = id, .text = f.text, .state = @tagName(f.state) });
        if (f.pinned) {
            out.event("forgot", .{ .id = id, .deleted = false, .state = @tagName(f.state), .message = "fact is pinned: unpin it before forgetting it" });
            sse.done(conn) catch {};
            return;
        }
    } else {
        out.event("fact", .{ .id = id, .text = "", .state = "unknown" });
    }
    if (!rec.ok) {
        out.event("forgot", .{ .id = id, .deleted = false, .state = stateName(srv, id), .message = rec.message });
        sse.done(conn) catch {};
        return;
    }
    if (rec.failed(id)) |msg| {
        out.event("forgot", .{ .id = id, .deleted = false, .state = stateName(srv, id), .message = msg });
        sse.done(conn) catch {};
        return;
    }
    const result = forgetFolded(srv, a, id, reason, facts, found_fact, settledContains(rec.settled.items, id));
    log.line("slide(v5): fact {d} {s}", .{ id, result.message });
    out.event("forgot", .{ .id = id, .deleted = result.deleted, .state = stateName(srv, id), .neurons = result.removed, .message = result.message });
    sse.done(conn) catch {};
}

/// Exact atomic deletion of multiple fact IDs.
pub fn forgetMany(srv: *Server, conn: *Conn, a: Allocator, ids: []const u32, reason: []const u8) void {
    if (!@import("keyless_local.zig").authorizeAdmin(srv, conn, a, "forget learned facts", false)) return;
    for (ids, 0..) |id, i| {
        if (id == 0) return slide.refuse(conn, a, 400, "a fact's id is positive: id 0 is the empty sentinel and cannot be forgotten");
        if (std.mem.indexOfScalar(u32, ids[0..i], id) != null) return slide.refuse(conn, a, 400, "facts must be distinct: each id may appear only once in a delete request");
    }
    if (!srv.teacher.learning.tryLock()) return slide.refuse(conn, a, 503, "a learn or delete request is running: send yours when it ends");
    defer srv.teacher.learning.unlock(srv.io);

    const rec = recoverPending(srv, a);
    sse.open(conn) catch return;
    var out: slide.Out = .{ .conn = conn, .a = a };
    const facts = srv.slide.snapshot(a) catch return slide.refuse(conn, a, 500, "out of memory");
    for (ids) |id| for (facts) |f| if (f.id == id and f.pinned) {
        out.event("forgot", .{ .id = id, .deleted = false, .state = stateName(srv, id), .message = "fact is pinned: unpin it before forgetting it" });
        sse.done(conn) catch {};
        return;
    };
    if (!rec.ok) {
        for (ids) |id| {
            out.event("forgot", .{ .id = id, .selected = @as(u32, @intCast(ids.len)), .deleted = false, .state = stateName(srv, id), .total_neurons = @as(u32, 0), .message = rec.message });
        }
        sse.done(conn) catch {};
        return;
    }
    var total_removed: u32 = 0;
    for (ids) |id| {
        const selected = @as(u32, @intCast(ids.len));
        if (rec.failed(id)) |msg| {
            out.event("forgot", .{ .id = id, .selected = selected, .deleted = false, .state = stateName(srv, id), .total_neurons = total_removed, .message = msg });
            continue;
        }
        const settled = settledContains(rec.settled.items, id);
        var op_facts: []const slide_graph.Fact = &.{};
        var found: ?slide_graph.Fact = null;
        if (!settled) {
            op_facts = srv.slide.snapshot(a) catch {
                out.event("forgot", .{ .id = id, .selected = selected, .deleted = false, .state = stateName(srv, id), .total_neurons = total_removed, .message = "out of memory" });
                continue;
            };
            if (recovery.find(op_facts, id)) |fp| found = fp.*;
        }
        const result = forgetFolded(srv, a, id, reason, op_facts, found, settled);
        total_removed += result.removed;
        out.event("forgot", .{ .id = id, .selected = selected, .deleted = result.deleted, .state = stateName(srv, id), .total_neurons = total_removed, .message = result.message });
    }
    sse.done(conn) catch {};
}
