//! DFlash2 context absorption and GPU hold readback.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const Model = @import("model.zig").Model;
const plan = @import("../dflash2_plan.zig");
const df2_q8 = @import("dflash2_q8.zig");
const df2_fuse = @import("dflash2_fuse.zig");
const df2_tree = @import("../dflash2_tree.zig");
const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = @import("state.zig").Ref;
const base = @import("dflash2.zig");
const dfl = @import("dflash2_load.zig");
const Drafter = base.Drafter;
const Lane = base.Lane;
const HeldSlot = base.HeldSlot;
const Blk = Drafter.Blk;
const B = dfl.B;
const b = dfl.b;
const bo = dfl.bo;
const t = dfl.t;
const A = dfl.A;
const batch = dfl.batch;
const max_block = dfl.max_block;
const absorb_rows = dfl.absorb_rows;
const now = base.now;
const at = Drafter.at;
const cast = Drafter.cast;
const failed = Drafter.failed;
const glue = Drafter.glue;
const threads = Drafter.threads;
const NArgs = Drafter.NArgs;
const PArgs = Drafter.PArgs;
const VArgs = Drafter.VArgs;
const MArgs = Drafter.MArgs;
const CArgs = Drafter.CArgs;

/// The context rows [p0, p0 + rows) from `src` (taps x hidden bf16 each) into every layer's ring.
pub fn absorbRows(d: *const Drafter, e: mtl.ComputeEncoder, l: *const Lane, src: Ref, p0: u64, rows: usize) void {
    if (d.fuse_ops) |*fo| {
        const width: usize = d.config.taps.len * d.config.hidden * 2;
        var done: usize = 0;
        while (done < rows) {
            const n: u32 = @intCast(@min(@as(usize, df2_fuse.plan.max_batch_rows), rows - done));
            const one = [_]df2_fuse.AbsorbItem(*const Drafter){.{ .lane = l, .src = .{ .buf = src.buf, .off = src.off + done * width }, .pos0 = p0 + done, .rows = n }};
            fo.encodeAbsorbBatch(d, e, &one);
            done += n;
        }
        return;
    }
    const c = &d.config;
    const kvw = c.kv_heads * 128;
    d.projectSlot(e, df2_q8.Slot.fc, d.w.fc, src, at(d.buf("fcx"), 0), rows);
    glue(e, d.pipe(.norm16), NArgs{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 0 }, &.{ b(d.buf("fcx")), t(d.w.hidden_norm), A, b(d.buf("hctx")) }, .{ rows, 1, 1 }, .{ 256, 1, 1 });
    d.projectSlot(e, df2_q8.Slot.ctx_kv, d.w.ctx_kv, at(d.buf("hctx"), 0), at(d.buf("kv"), 0), rows);
    for (0..c.layers) |i| {
        const pa = PArgs{ .rows = @intCast(rows), .heads = 0, .kv_heads = c.kv_heads, .pos0 = @intCast(p0), .stride = c.layers * 2 * kvw, .q_off = 0, .k_off = @intCast(i * 2 * kvw), .v_off = @intCast(i * 2 * kvw + kvw), .ring = c.ring(), .eps = c.eps, .theta = c.theta };
        glue(e, d.pipe(.prep), pa, &.{ b(d.buf("kv")), t(d.w.layers[i].q_norm), t(d.w.layers[i].k_norm), A, b(d.buf("q")), b(l.k[i]), b(l.v[i]) }, .{ c.kv_heads, rows, 1 }, .{ 32, 1, 1 });
    }
}

/// Rows [start, start + rows) replace the context from `start`; rows older than a window and a block are skipped.
pub fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
    const d = cast(ptr);
    const c = &d.config;
    try d.settleHold();
    try d.settle();
    if (items.len == 0) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const width: usize = c.taps.len * c.hidden * 2;
    // every item is checked before the encoder opens.
    for (items) |it| try d.validateAbsorb(it, width);
    var any_work = false;
    for (items) |it| {
        const end = it.start + it.features.rows;
        const keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| (c.window + c.block)) else it.start;
        if (keep_from < end) {
            any_work = true;
            break;
        }
    }
    if (!any_work) {
        for (items) |it| {
            const l = d.lanes.get(it.stream).?;
            l.end = it.start + it.features.rows;
            l.held_len = 0;
        }
        return;
    }
    const cb = d.target.commandBuffer();
    const e = cb.compute(.serial);
    d.encodeAbsorbs(e, items);
    e.end();
    cb.commit();
    d.pending = cb.retain(); // the queue runs the next hold after it: no wait here
}

pub fn validateAbsorb(d: *const Drafter, it: dr.Absorb, width: usize) !void {
    if (!d.lanes.contains(it.stream)) return error.DraftStreamUnknown;
    const f = it.features;
    if (f.space != .device or f.dtype != .bf16 or f.row_bytes != width) return error.DraftFeaturesUnsupported;
    if (it.rows) |rows| {
        if (rows.len == 0 or rows.len > df2_tree.max_width) return error.DraftRowsUnsupported;
        for (rows) |row_idx| if (row_idx >= f.rows) return error.DraftRowsUnsupported;
    }
}

pub fn observeAbsorbTree(l: *Lane, it: dr.Absorb) void {
    if (!it.prompt and it.start == l.end and l.tree_len > 0) {
        var lin_rows: [df2_tree.max_width]u32 = undefined;
        const kept: []const u32 = if (it.rows) |rs| rs else blk: {
            const n = @min(@as(usize, it.features.rows), df2_tree.max_width);
            for (0..n) |i| lin_rows[i] = @intCast(i);
            break :blk lin_rows[0..n];
        };
        const offered: usize = if (it.offered > 0) it.offered else l.tree_len;
        l.calib.observeRound(l.tree_parents[0..l.tree_len], l.tree_depths[0..l.tree_len], l.tree_q[0..l.tree_len], offered, kept);
    }
    l.tree_len = 0;
}

pub fn encodeAbsorbs(d: *Drafter, e: mtl.ComputeEncoder, items: []const dr.Absorb) void {
    const c = &d.config;
    const width: usize = c.taps.len * c.hidden * 2;
    if (d.fuse_ops) |*fo| {
        const max_gather: usize = @min(@as(usize, df2_fuse.plan.max_batch_rows), d.buf("gu").length() / width);
        var segs: [df2_fuse.plan.max_absorb_segs]df2_fuse.AbsorbItem(*const Drafter) = undefined;
        var n_segs: usize = 0;
        var batch_rows: usize = 0;
        for (items) |it| {
            const l = d.lanes.get(it.stream).?;
            const f = it.features;
            observeAbsorbTree(l, it);
            if (d.conf_log and !it.prompt and it.start == l.end) {
                const nn = @min(l.conf_len, it.follow.len);
                for (0..nn) |j| {
                    const hit = l.held[j] == it.follow[j];
                    std.debug.print("DF2CONF j={d} p={d:.5} hit={d} of={d}\n", .{ j, l.conf[j], @intFromBool(hit), l.conf_len });
                    if (!hit) break;
                }
            }
            l.conf_len = 0;
            const src = mtl.Buffer{ .id = @ptrFromInt(f.buffer) };
            if (it.rows) |rows| {
                var ri: usize = 0;
                while (ri < rows.len) {
                    var rj = ri + 1;
                    while (rj < rows.len and rows[rj] == rows[rj - 1] + 1) : (rj += 1) {}
                    const run_n: usize = rj - ri;
                    var dup = false;
                    for (segs[0..n_segs]) |prev| if (prev.lane == l) {
                        dup = true;
                        break;
                    };
                    if (n_segs > 0 and (dup or n_segs == df2_fuse.plan.max_absorb_segs or batch_rows + run_n > max_gather)) {
                        fo.encodeAbsorbBatch(d, e, segs[0..n_segs]);
                        n_segs = 0;
                        batch_rows = 0;
                    }
                    segs[n_segs] = .{ .lane = l, .src = .{ .buf = src, .off = f.offset + @as(usize, rows[ri]) * width }, .pos0 = it.start + ri, .rows = @intCast(run_n) };
                    n_segs += 1;
                    batch_rows += run_n;
                    ri = rj;
                }
                l.end = it.start + rows.len;
                l.held_len = 0;
                continue;
            }
            const end = it.start + f.rows;
            const keep_from = if (it.prompt) @max(it.start, (it.stream.prompt_len -| (c.window + c.block))) else it.start;
            if (it.start > l.end) l.from = keep_from;
            if (keep_from < l.from) l.from = keep_from;
            var at_: u64 = keep_from;
            while (at_ < end) {
                const rem: usize = @intCast(end - at_);
                const take_n: usize = @min(max_gather, rem);
                var dup = false;
                for (segs[0..n_segs]) |prev| if (prev.lane == l) {
                    dup = true;
                    break;
                };
                if (n_segs > 0 and (dup or n_segs == df2_fuse.plan.max_absorb_segs or batch_rows + take_n > max_gather)) {
                    fo.encodeAbsorbBatch(d, e, segs[0..n_segs]);
                    n_segs = 0;
                    batch_rows = 0;
                }
                segs[n_segs] = .{ .lane = l, .src = .{ .buf = src, .off = f.offset + @as(usize, @intCast(at_ - it.start)) * width }, .pos0 = at_, .rows = @intCast(take_n) };
                n_segs += 1;
                batch_rows += take_n;
                at_ += take_n;
            }
            l.end = end;
            l.held_len = 0;
        }
        if (n_segs > 0) fo.encodeAbsorbBatch(d, e, segs[0..n_segs]);
        return;
    }
    for (items) |it| {
        const l = d.lanes.get(it.stream).?;
        const f = it.features;
        observeAbsorbTree(l, it);
        if (d.conf_log and !it.prompt and it.start == l.end) {
            const nn = @min(l.conf_len, it.follow.len);
            for (0..nn) |j| {
                const hit = l.held[j] == it.follow[j];
                std.debug.print("DF2CONF j={d} p={d:.5} hit={d} of={d}\n", .{ j, l.conf[j], @intFromBool(hit), l.conf_len });
                if (!hit) break;
            }
        }
        l.conf_len = 0;
        const src = mtl.Buffer{ .id = @ptrFromInt(f.buffer) };
        if (it.rows) |rows| {
            var ri: usize = 0;
            while (ri < rows.len) {
                var rj = ri + 1;
                while (rj < rows.len and rows[rj] == rows[rj - 1] + 1) : (rj += 1) {}
                d.absorbRows(e, l, .{ .buf = src, .off = f.offset + @as(usize, rows[ri]) * width }, it.start + ri, rj - ri);
                ri = rj;
            }
            l.end = it.start + rows.len;
            l.held_len = 0;
            continue;
        }
        const end = it.start + f.rows;
        const keep_from = if (it.prompt) @max(it.start, (it.stream.prompt_len -| (c.window + c.block))) else it.start;
        if (it.start > l.end) l.from = keep_from;
        if (keep_from < l.from) l.from = keep_from;
        var at_: u64 = keep_from;
        while (at_ < end) {
            const n: usize = @intCast(@min(absorb_rows, end - at_));
            d.absorbRows(e, l, .{ .buf = src, .off = f.offset + @as(usize, @intCast(at_ - it.start)) * width }, at_, n);
            at_ += n;
        }
        l.end = end;
        l.held_len = 0;
    }
}

/// Waits for absorb's command buffer and reports its failure, before anything reads what it wrote.
pub fn settle(d: *Drafter) !void {
    const cb = d.pending orelse return;
    d.pending = null;
    defer cb.release();
    cb.wait();
    if (cb.failure()) |msg| return failed(msg);
}

pub fn readBackSlots(d: *Drafter, slots: []const HeldSlot, read_conf: bool) !void {
    const seq = d.buf("seq").slice(u32, batch.max_slots * 16);
    const uv = d.buf("uv").slice(f32, batch.max_blocks * max_block * 32);
    const ui = d.buf("ui").slice(u32, batch.max_blocks * max_block * 32);
    for (slots) |st| {
        const l = st.lane;
        l.gpu_slot = null;
        l.tree_len = 0;
        for (seq[batch.seqAt(st.slot) + 1 ..][0..st.depth], l.held[0..st.depth]) |x, *y| {
            if (x >= d.vocab) return error.DraftNonfinite;
            y.* = x;
        }
        l.held_len = st.depth;
        l.conf_len = 0;
        if (read_conf) {
            if (st.sampling) |samp| {
                const gctx = d.makeGumbelCtx(samp, st.pos0);
                for (0..st.depth) |j| {
                    const v = uv[(st.pass_row + j) * 32 ..][0..32];
                    const ids = ui[(st.pass_row + j) * 32 ..][0..32];
                    l.conf[j] = df2_tree.coupledUnaryConf(gctx, j, v, ids, d.config.selector_softcap, d.vocab, l.held[j]);
                }
            } else {
                for (0..st.depth) |j| {
                    const v = uv[(st.pass_row + j) * 32 ..][0..32];
                    const ids = ui[(st.pass_row + j) * 32 ..][0..32];
                    var hi: f32 = -std.math.inf(f32);
                    for (v) |x| hi = @max(hi, x);
                    var sum: f32 = 0;
                    var mine: f32 = 0;
                    for (v, ids) |x, id| {
                        const ex = @exp(x - hi);
                        sum += ex;
                        if (id == l.held[j]) mine = ex;
                    }
                    l.conf[j] = if (sum > 0 and std.math.isFinite(sum)) mine / sum else 0;
                }
            }
            l.conf_len = st.depth;
        }
    }
}

/// Waits for an in-flight async hold CB and materializes seq (and chances when active) into each lane.
pub fn settleHold(d: *Drafter) !void {
    const cb = d.hold_cb orelse return;
    const ahead = d.hold_ahead;
    const count = d.hold_count;
    const has_conf = d.hold_has_conf;
    d.hold_cb = null;
    d.hold_ahead = null;
    d.hold_count = 0;
    d.hold_has_conf = false;
    defer cb.release();
    defer if (ahead) |a| a.release();
    if (ahead) |a| {
        a.wait();
        if (a.failure()) |msg| {
            for (d.hold_slots[0..count]) |st| st.lane.gpu_slot = null;
            cb.wait();
            return failed(msg);
        }
    }
    cb.wait();
    if (cb.failure()) |msg| {
        for (d.hold_slots[0..count]) |st| st.lane.gpu_slot = null;
        return failed(msg);
    }
    try d.readBackSlots(d.hold_slots[0..count], has_conf);
}
