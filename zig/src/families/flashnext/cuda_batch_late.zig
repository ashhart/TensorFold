//! Pending DeltaNet rows (TF_FLASHNEXT_KEEP_LATE): a window's rows into its stream's log, its chain after them.
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const parts = @import("cuda_batch_state.zig");
const Layer = @import("cuda_prompt_load.zig").Layer;

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// fn_gdn_front_log: q as fn_gdn_front's, the rows' k, v and gates into `keep`'s log after its pending rows.
pub fn front(k: anytype, stream: cuda.Stream, lw: *const Layer, proj: u64, conv: u64, rows: usize, gq: u64, keep: parts.LayerKeep) !void {
    var f: cuda.Args = .{};
    f.add(proj);
    f.add(conv);
    f.add(lw.cw.ptr);
    f.add(lw.a_log.ptr);
    f.add(lw.dt.ptr);
    f.add(gq);
    f.add(keep.log);
    f.add(keep.log_ctl);
    f.add(cint(parts.late_rows));
    try cuda.launch.launch(k.front_log, .{ .grid = .{ .x = @intCast(rows), .y = gdn.nk + gdn.nv }, .block = .{ .x = 256 } }, stream, &f);
}

/// fn_gdn_rows_late: the pending rows on `state`, then the window's rows into ys, the end to keep.state_out.
pub fn chain(k: anytype, stream: cuda.Stream, gq: u64, keep: parts.LayerKeep, state: u64, rows: usize, ys: u64) !void {
    if (keep.state_out == 0) return error.UnexpectedTensor;
    var a: cuda.Args = .{};
    a.add(gq);
    a.add(keep.log);
    a.add(keep.log_ctl);
    a.add(cint(parts.late_rows));
    a.add(cint(parts.late_store));
    a.add(state);
    a.add(keep.state_out);
    a.add(cint(rows));
    a.add(ys);
    try cuda.launch.launch(k.chain_late, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, stream, &a);
}

/// Solo pending-row verify: uses Thor RecoverSSM (read-only state + fused keep/shift) when state_out == 0.
pub fn runSolo(self: anytype, lw: *const Layer, li: usize, keep: parts.LayerKeep) !void {
    const s = self.s;
    const n = self.rows;
    try front(self.k, self.stream, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, keep);
    if (keep.state_out == 0) {
        const rec = self.k.gdn_recover orelse return error.UnexpectedTensor;
        try rec.soloChain(self.stream, s.gq, keep.log, keep.log_ctl, self.seq.state[li].ptr, n, s.ys);
        try rec.keepShiftSolo(self.stream, s.proj, self.seq.conv[li].ptr, keep.proj, keep.hist, n);
        return;
    }
    try chain(self.k, self.stream, s.gq, keep, self.seq.state[li].ptr, n, s.ys);
}

/// Per-lane shared-round fallback when gdn_lanes.once does not run (TP, >16 lanes, or TF_FLASHNEXT_GDN_LANES=0).
pub fn sharedFallback(self: anytype, g: anytype, lw: *const Layer, layer: usize, li: usize) !void {
    const s = self.s;
    const h = lw.heads;
    const pw = h.projWidth();
    const cd = h.convDim();
    var row0: usize = 0;
    for (self.lanes) |l| {
        const lk: parts.LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
        const proj = s.proj + row0 * pw * 2;
        const qk = row0 * h.nk * gdn.dk * 4;
        const v = row0 * h.valueDim() * 4;
        const gb = row0 * h.nv * 2 * 4;
        if (lk.log != 0 and lk.state_out == 0) {
            const rec = self.k.gdn_recover orelse return error.UnexpectedTensor;
            try front(self.k, self.stream, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, lk);
            try rec.soloChain(self.stream, s.gq + qk, lk.log, lk.log_ctl, l.seq.state[li].ptr, l.rows, s.ys + v);
            try rec.keepShiftSolo(self.stream, proj, l.seq.conv[li].ptr, lk.proj, lk.hist, l.rows);
            row0 += l.rows;
            continue;
        }
        try self.copy(lk.proj, proj, l.rows * pw * 2);
        try self.copy(lk.hist, l.seq.conv[li].ptr, (gdn.taps - 1) * cd * 2);
        if (lk.log != 0) {
            try front(self.k, self.stream, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, lk);
            try chain(self.k, self.stream, s.gq + qk, lk, l.seq.state[li].ptr, l.rows, s.ys + v);
        } else {
            try self.gdnFront(g, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, s.gk + qk, s.gv + v, s.ggb + gb);
            try self.gdnChain(g, h, s.gq + qk, s.gk + qk, s.gv + v, s.ggb + gb, l.seq.state[li].ptr, lk.state_out, l.rows, s.ys + v);
        }
        try self.shiftWindow(l.seq.conv[li].ptr, proj, pw, l.rows, gdn.taps - 1, cd);
        row0 += l.rows;
    }
}
