//! HTTP access to the Day-0 CUDA tuner's open targets.
const std = @import("std");
const api = @import("engine_api");
const my = @import("cuda").myelin;
const Host = @import("day0_cuda.zig").Host;
const Allocator = std.mem.Allocator;
const json = std.json.Stringify.valueAlloc;

pub fn statusJson(p: *anyopaque, a: Allocator) Allocator.Error![]u8 {
    const h: *Host = @ptrCast(@alignCast(p));
    h.tuner_mutex.lockUncancelable(h.io);
    defer h.tuner_mutex.unlock(h.io);
    return h.tuner.renderStatusJson(a) catch return error.OutOfMemory;
}

pub fn exportPckgJson(p: *anyopaque, a: Allocator, sid: u32, oid: u32) Allocator.Error!?[]u8 {
    const h: *Host = @ptrCast(@alignCast(p));
    h.tuner_mutex.lockUncancelable(h.io);
    defer h.tuner_mutex.unlock(h.io);
    const idx = h.tuner.openIndex(sid, oid) orelse return null;
    if (!h.tuner.targets[idx].slot.verified()) return null;
    return h.tuner.renderPckgJson(a, idx) catch return error.OutOfMemory;
}

pub fn sourceOpenJson(p: *anyopaque, a: Allocator, oid: u32) Allocator.Error!?[]u8 {
    const h: *Host = @ptrCast(@alignCast(p));
    h.tuner_mutex.lockUncancelable(h.io);
    defer h.tuner_mutex.unlock(h.io);
    const idx = h.tuner.openIndex(0, oid) orelse return null;
    const t = &h.tuner.targets[idx];
    const slot = &t.slot;
    if (!slot.verified()) return null;
    return try json(a, .{
        .id = oid,
        .target_kind = "open",
        .role = t.key.kind.name(),
        .entry = slot.entry,
        .k = t.key.k,
        .n = t.key.n,
        .xs = false,
        .dna = "CUDA-NVRTC",
        .code_sha256 = &slot.active_sha256,
        .evolved = true,
        .bit_exact = true,
        .witness_calls = slot.witness_calls.load(.monotonic),
        .journal_depth = slot.journal_len,
        .baseline_us = slot.baseline_us,
        .active_us = slot.active_us,
        .gain_pct = slot.gain_pct,
        .source = slot.active_source.?,
    }, .{});
}

fn refuse(a: Allocator, oid: u32, outcome: []const u8) Allocator.Error![]u8 {
    return json(a, .{
        .ok = false,
        .target_kind = "open",
        .target_id = oid,
        .outcome = outcome,
        .installed = false,
        .bit_exact = false,
    }, .{});
}

// The idle hook takes the lane lock before the tuner lock, so never wait for the lane lock here.
fn idle(h: *Host) bool {
    if (!h.host.mutex.tryLock()) return false;
    defer h.host.mutex.unlock(h.io);
    return !h.host.closing.load(.acquire) and h.host.admitted.items.len == 0 and h.host.queued.items.len == 0;
}

pub fn installJson(p: *anyopaque, a: Allocator, spec: api.MyelinInstallSpec) Allocator.Error![]u8 {
    const h: *Host = @ptrCast(@alignCast(p));
    const oid = spec.open_id;
    if (!h.tuner_mutex.tryLock()) return refuse(a, oid, "busy");
    defer h.tuner_mutex.unlock(h.io);
    const idx = h.tuner.openIndex(spec.shape_id, oid) orelse return refuse(a, oid, "not_found");
    const t = &h.tuner.targets[idx];
    const g = try my.day0_codegen.hiveGenome(a, t.key, h.tuner.sm, spec.source) orelse return refuse(a, oid, "validation_error");
    if (h.baseline_only or !idle(h)) return refuse(a, oid, "busy");
    h.ctx.makeCurrent() catch return refuse(a, oid, "gpu_error");
    const engine = h.engine;
    // Even force_if_exact cannot waive the CUDA tuner's incumbent and byte-equality gates.
    const result = h.tuner.evaluateTarget(idx, .{ .genome = g, .origin = .transfer }, &h.driver, &h.nv, engine.stream, engine.baselines(), 4) catch
        return refuse(a, oid, "gpu_error");
    if (result.compile_failed) return refuse(a, oid, "compile_error");
    const ev = result.eval;
    const exact = ev.passed_exact and ev.bit_exact;
    const outcome: []const u8 = if (result.promoted) "installed" else if (exact) "slower_than_incumbent" else "exactness_failed";
    return json(a, .{
        .ok = exact,
        .target_kind = "open",
        .target_id = oid,
        .target = t.slot.name,
        .outcome = outcome,
        .installed = result.promoted,
        .code_sha256 = my.sandbox.sha256Hex(spec.source),
        .bit_exact = exact,
        .passed_exact = ev.passed_exact,
        .baseline_us = ev.baseline_us,
        .candidate_us = ev.candidate_us,
        .gain_pct = ev.gain_pct,
        .journal_depth = t.slot.journal_len,
    }, .{});
}

pub fn uninstallJson(p: *anyopaque, a: Allocator, sid: u32, oid: u32) Allocator.Error![]u8 {
    const h: *Host = @ptrCast(@alignCast(p));
    if (!h.tuner_mutex.tryLock()) return refuse(a, oid, "busy");
    defer h.tuner_mutex.unlock(h.io);
    const idx = h.tuner.openIndex(sid, oid) orelse return refuse(a, oid, "not_found");
    const slot = &h.tuner.targets[idx].slot;
    if (slot.journal_len == 0) return refuse(a, oid, "no_history");
    if (!idle(h)) return refuse(a, oid, "busy");
    h.ctx.makeCurrent() catch return refuse(a, oid, "gpu_error");
    h.engine.stream.synchronize() catch return refuse(a, oid, "gpu_error");
    const restored = h.tuner.undo(idx);
    return json(a, .{
        .ok = restored,
        .target_kind = "open",
        .target_id = oid,
        .restored_sha256 = &slot.active_sha256,
        .journal_depth = slot.journal_len,
    }, .{});
}

pub fn checkJson(p: *anyopaque, a: Allocator, sid: u32, oid: u32) Allocator.Error![]u8 {
    const h: *Host = @ptrCast(@alignCast(p));
    h.tuner_mutex.lockUncancelable(h.io);
    defer h.tuner_mutex.unlock(h.io);
    const idx = h.tuner.openIndex(sid, oid) orelse return refuse(a, oid, "not_found");
    const slot = &h.tuner.targets[idx].slot;
    const active = slot.verified();
    const calls = slot.witness_calls.load(.monotonic);
    return json(a, .{
        .ok = true,
        .target_kind = "open",
        .target_id = oid,
        .target = slot.name,
        .code_sha256 = &slot.active_sha256,
        .evolved = active,
        .bit_exact = active,
        .witness_calls = calls,
        .proven = active and calls > 0,
        .journal_depth = slot.journal_len,
    }, .{});
}

test "day0 cuda fallback: Hive serves active source and refuses invalid or busy installs before CUDA" {
    const a = std.testing.allocator;
    const h = try a.create(Host);
    defer a.destroy(h);
    h.io = std.testing.io;
    h.tuner_mutex = .init;
    h.baseline_only = true;
    h.tuner = try my.day0_tuner.testTuner();
    defer h.tuner.deinit();
    const key: my.day0_codegen.OpenKey = .{ .kind = .day0_gemv, .k = 1024, .n = 2048 };
    const idx = h.tuner.registerTarget(key, .{ .d = &h.driver, .handle = @ptrFromInt(1) }).?;
    try std.testing.expect(try sourceOpenJson(h, a, 1) == null);
    for ([_]u32{ 0, 1, 2 }) |id| {
        const body = try exportPckgJson(h, a, 0, id);
        defer if (body) |b| a.free(b);
        try std.testing.expect(body == null);
    }
    const slot = &h.tuner.targets[idx].slot;
    const src = try my.day0_codegen.emitSource(a, key, my.day0_codegen.defaultGenome(key.kind, 120));
    slot.active_source = src;
    slot.active_func = slot.base_func;
    slot.active_sha256 = my.sandbox.sha256Hex(src);
    try std.testing.expect(try exportPckgJson(h, a, 1, 0) == null);
    const active = (try exportPckgJson(h, a, 0, 1)).?;
    defer a.free(active);
    try std.testing.expect(std.mem.indexOf(u8, active, &slot.active_sha256) != null);
    try std.testing.expect(try sourceOpenJson(h, a, 0) == null);
    const body = (try sourceOpenJson(h, a, 1)).?;
    defer a.free(body);
    const response = try std.json.parseFromSlice(struct { id: u32, source: []const u8 }, a, body, .{ .ignore_unknown_fields = true });
    defer response.deinit();
    try std.testing.expectEqual(1, response.value.id);
    try std.testing.expectEqualStrings(src, response.value.source);

    const cases = [_]struct { spec: api.MyelinInstallSpec, reason: []const u8 }{
        .{ .spec = .{ .shape_id = 1, .source = src }, .reason = "not_found" },
        .{ .spec = .{ .open_id = 2, .source = src }, .reason = "not_found" },
        .{ .spec = .{ .open_id = 1, .source = "not a candidate", .force_if_exact = true }, .reason = "validation_error" },
        .{ .spec = .{ .open_id = 1, .source = src }, .reason = "busy" },
    };
    for (cases) |case| {
        const reply = try installJson(h, a, case.spec);
        defer a.free(reply);
        const Result = struct { installed: bool, bit_exact: bool, outcome: []const u8 };
        const r = try std.json.parseFromSlice(Result, a, reply, .{ .ignore_unknown_fields = true });
        defer r.deinit();
        try std.testing.expect(!r.value.installed and !r.value.bit_exact);
        try std.testing.expectEqualStrings(case.reason, r.value.outcome);
    }
    try std.testing.expectEqual(0, h.tuner.total_evals);
    const undo = try uninstallJson(h, a, 0, 1);
    defer a.free(undo);
    try std.testing.expect(std.mem.indexOf(u8, undo, "no_history") != null);
    const check = try checkJson(h, a, 0, 1);
    defer a.free(check);
    try std.testing.expect(std.mem.indexOf(u8, check, &slot.active_sha256) != null);
}
