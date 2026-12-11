//! Myelin's row rule after a promotion: a variant is checked and timed a 16-row block count at a time, then served.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../lane_projection.zig");
const bench = @import("bench.zig");
const exact = @import("exact.zig");
const pol = @import("policy.zig");
const rt = @import("runtime.zig");
const sched = @import("scheduler.zig");
const st = @import("state.zig");

/// A slot's widest dispatch; the pipeline in place, its rows before the clamp, its timed and no-slower block counts.
pub const Slot = struct {
    peak_rows: u32 = 1,
    pipe: ?mtl.Pipeline = null,
    capacity: u32 = 0,
    timed: u8 = 0,
    fast: u8 = 0,
    errors: u8 = 0,
    error_calls: u64 = 0,
};

/// Whether the variant in place runs a dispatch of `rows`: checked there, and timed no slower at its block count.
fn runs(sl: *const rt.EngineSlot, ev: *const lane.Projection, rows: u32, main_rows: u32) bool {
    if (!exact.serves(rows, ev.max_rows, main_rows)) return false;
    const tracked = if (sl.widen.pipe) |pipe| std.meta.eql(pipe, ev.pipe) else false;
    return !tracked or sl.widen.fast & exact.blockBit(@min(rows, ev.max_rows)) != 0;
}

/// A dispatch of `rows`: the slot's peak, then its variant where `runs` allows, else main's kernel.
pub fn serve(sl: *rt.EngineSlot, rows: u32, baseline: *const lane.Projection, main_only: bool) *const lane.Projection {
    sl.widen.peak_rows = @max(sl.widen.peak_rows, rows);
    if (main_only) return baseline;
    const ev = if (sl.evolved) |*e| e else return baseline;
    if (!runs(sl, ev, rows, baseline.max_rows)) return baseline;
    _ = sl.witness_calls.fetchAdd(1, .monotonic);
    return ev;
}

/// The block count a candidate was timed faster at: that of the rows its benchmark ran.
pub fn wonAt(bench_rows: u32, served_rows: u32) u8 {
    return exact.blockBit(@min(bench_rows, served_rows));
}

/// Puts a checked variant in place, clamped to its checked rows; `fast`: the block counts it was timed faster at.
pub fn install(sl: *rt.EngineSlot, proj: lane.Projection, capacity: u32, fast: u8) void {
    sl.evolved = proj;
    sl.widen = .{ .peak_rows = sl.widen.peak_rows, .pipe = proj.pipe, .capacity = capacity, .timed = fast, .fast = fast };
}

/// A variant an undo put back serves nothing until it is timed again; it keeps the rows it was checked at.
pub fn restored(sl: *rt.EngineSlot) void {
    const ev = sl.evolved orelse return;
    sl.widen = .{ .peak_rows = sl.widen.peak_rows, .pipe = ev.pipe, .capacity = ev.max_rows };
}

/// What a dispatch of a candidate's benched rows runs today: the variant in place where it serves, else main's kernel.
pub fn statusQuo(sl: *const rt.EngineSlot, plan: pol.RowPlan, capacity: u32) lane.Projection {
    const active = if (sl.evolved) |*ev| ev else return sl.baseline;
    const rows = @min(plan.bench_rows, exact.checkedRows(plan.test_rows, capacity));
    return if (runs(sl, active, rows, sl.baseline.max_rows)) active.* else sl.baseline;
}

/// The top row of the block count `sl`'s variant is timed at next; null unless the installed pipeline is in place.
pub fn target(sl: *const rt.EngineSlot) ?u32 {
    if (!sl.has_baseline) return null;
    const ev = sl.evolved orelse return null;
    const pipe = sl.widen.pipe orelse return null;
    if (!std.meta.eql(pipe, ev.pipe)) return null;
    if (sl.widen.errors > 0 and sl.widen.error_calls == sl.local_calls) return null; // retried after its next dispatch
    const row_bytes = @max(@as(usize, sl.key.n) * @as(usize, if (sl.key.output_f32) 4 else 2), 1);
    const max_safe: u32 = @intCast(@min(pol.max_scratch_out_bytes / row_bytes, exact.wide_rows));
    return exact.nextBlock(sl.widen.timed, sl.widen.peak_rows, @min(sl.widen.capacity, max_safe));
}

/// Whether a variant waits on a block count, once the server has been quiet as long as a candidate's compile asks.
pub fn due(f: *rt.Myelin) bool {
    const now: i64 = @intCast(std.Io.Clock.awake.now(f.io).toNanoseconds());
    const last = f.last_infer_ns.load(.acquire);
    if (last > 0 and now - last < sched.FastIdleNs) return false;
    for (f.slots[0..f.slot_count]) |*sl| if (target(sl) != null) return true;
    return false;
}

/// The slot's checked rows, served block counts and widest dispatch for the status page; under the state mutex.
pub fn publishLocked(rec: *st.ShapeRecord, sl: *const rt.EngineSlot) void {
    rec.checked_rows = if (sl.evolved) |ev| ev.max_rows else 0;
    rec.served_blocks = if (sl.evolved != null) sl.widen.fast else 0;
    rec.peak_rows = sl.widen.peak_rows;
}

const Found = union(enum) { yielded, timed: [2]f64, differs: f32 };

/// One waiting variant at one more block count: bytes at its new row counts, then time. True stepped, false yielded.
pub fn step(f: *rt.Myelin, yield_hook: ?bench.YieldHook) ?bool {
    for (f.slots[0..f.slot_count]) |*sl| {
        const top = target(sl) orelse continue;
        if (bench.YieldHook.shouldYield(yield_hook)) return false;
        const bit = exact.blockBit(top);
        var lbuf: [64]u8 = undefined;
        var mbuf: [160]u8 = undefined;
        const lbl = sl.key.formatLabel(&lbuf);
        const found = advance(f, sl, top, yield_hook) catch |e| {
            sl.widen.errors +|= 1;
            sl.widen.error_calls = sl.local_calls;
            sl.widen.timed = exact.afterError(sl.widen.timed, bit, sl.widen.errors);
            const left = sl.widen.errors >= exact.max_check_errors;
            std.log.warn("myelin: {s}: the check at {d} rows did not run ({s}){s}", .{ lbl, top, @errorName(e), if (left) "; main's kernel from there up" else "; retried after its next dispatch" });
            return true;
        };
        var us: [2]f64 = .{ 0, 0 };
        const msg = switch (found) {
            .yielded => return false,
            .timed => |t| blk: {
                us = t;
                sl.widen.errors = 0;
                sl.widen.timed |= bit;
                if (t[1] <= t[0]) sl.widen.fast |= bit;
                const verdict: []const u8 = if (t[1] <= t[0]) "serves" else "leaves main's kernel";
                break :blk std.fmt.bufPrint(&mbuf, "{s} {s} dispatches of {d} to {d} rows ({d:.1} us against main's {d:.1} us at {d})", .{ lbl, verdict, (top - 1) / exact.block_rows * exact.block_rows + 1, top, t[1], t[0], top });
            },
            .differs => |err| blk: {
                sl.widen.timed |= ~(bit - 1);
                break :blk std.fmt.bufPrint(&mbuf, "{s} keeps {d} checked rows (differs from main's kernel past them, max error {d})", .{ lbl, sl.evolved.?.max_rows, err });
            },
        } catch "a variant's block count was timed";
        std.log.info("myelin: {s}", .{msg});
        f.state.mutex.lockUncancelable(f.io);
        if (sl.shape_idx < f.state.shape_count) {
            const rec = &f.state.shapes[sl.shape_idx];
            var dbuf: [48]u8 = undefined;
            publishLocked(rec, sl);
            f.state.pushEventLocked(.policy, rec.id, lbl, rec.active_genome.formatDna(&dbuf), 0, us[0], us[1], 0, found != .differs, msg);
        }
        f.state.mutex.unlock(f.io);
        return true;
    }
    return null;
}

/// The variant against the slot's baseline at `top` rows: bytes at each count past its checked rows, then A-B-B-A time.
fn advance(f: *rt.Myelin, sl: *rt.EngineSlot, top: u32, yield_hook: ?bench.YieldHook) !Found {
    const wts = f.weights.lookup(sl.key);
    if (wts.len == 0) return error.NoWeights;
    const elem_bytes: usize = if (sl.key.output_f32) 4 else 2;
    const stride = try f.scratch.ensure(f.device, sl.key.k, sl.key.n, elem_bytes, top);
    const xs: ?lane.Sums = if (sl.key.external_sums) .{ .ref = .{ .buf = f.scratch.xs.?, .off = 0 }, .stride = stride } else null;
    const x = f.scratch.x.?;
    const y_ref = f.scratch.y_ref.?;
    const y_cand = f.scratch.y_cand.?;
    const ev = &sl.evolved.?;
    var wide = ev.*;
    wide.max_rows = sl.widen.capacity;
    if (ev.max_rows < top) {
        switch (try bench.checkRows(f.queue, sl.key, sl.baseline, wide, wts[0], x, xs, y_ref, y_cand, ev.max_rows + 1, top, yield_hook)) {
            .equal => ev.max_rows = top,
            .yielded => return .yielded,
            .differ => |err| return .{ .differs = err },
        }
    }
    const tm = try bench.timePair(f.queue, sl.baseline, wide, wts, x, xs, y_ref, y_cand, top, 0, yield_hook);
    if (tm.yielded) return .yielded;
    return .{ .timed = .{ tm.base_us, tm.cand_us } };
}
