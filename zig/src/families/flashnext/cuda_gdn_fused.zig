//! The prompt GDN block's launches: fn_gdn_fused (front, chain, gated norm in one kernel a value head), the gated norm.
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const Heads = @import("cuda_heads.zig").Heads;
const parts = @import("cuda_batch_state.zig");
const eps = @import("cuda_prompt_wt.zig").eps;

/// One kernel a value head for a lone stream's pass, unless TF_FLASHNEXT_GDN_FUSED=0 (three launches, the same bits).
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_FUSED", true) catch true;
}

/// fn_gdn_fused's inputs: projection rows, conv window and taps, gate parameters, the state and where it goes.
pub const In = struct { proj: u64, conv: u64, cw: u64, a_log: u64, dt: u64, state: u64, state_out: u64, norm: u64, heads: Heads, cuts: [2]Cut = .{ .{}, .{} } };

/// A prompt cache mark inside the pass: the state after `row` rows (1 .. rows) also into `state` (and shifted `conv`); row 0: none.
pub const Cut = struct { row: u32 = 0, state: u64 = 0, conv: u64 = 0 };

/// fn_gdn_front, fn_gdn_chain_tpr and fn_gdn_norm over `rows` rows in one launch (their bits): out and xs.
pub fn launch(f: cuda.Function, stream: cuda.Stream, in: In, rows: usize, out: u64, xs: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
    a.add(@as(c_int, @intCast(rows)));
    a.add(in.norm);
    a.add(eps);
    for ([_]u64{ out, xs, 0 }) |v| a.add(v); // no fp32 readouts kept
    // the marks run with whole heads only: a rank's half set (fn_gdn_fused_h8) takes none
    std.debug.assert(in.heads.nv == gdn.nv or (in.cuts[0].row == 0 and in.cuts[1].row == 0));
    if (in.heads.nv == gdn.nv) for (in.cuts) |c| {
        a.add(@as(c_int, @intCast(c.row)));
        a.add(c.state);
    };
    try cuda.launch.launch(f, .{ .grid = .{ .x = in.heads.nv }, .block = .{ .x = parts.gdn_fused_threads }, .shared = parts.gdn_fused_smem }, stream, &a);
}

/// Host-split fallback for `fn_gdn_fused` when compact GDN state (`fmt != .f32`) has active prompt-cache marks.
/// Guarantees FP32 `fn_gdn_fused` NEVER writes 2 MiB FP32 state directly into a 1 MiB FP16/BF16 snapshot cut slot.
pub fn launchCompactCuts(
    f: cuda.Function,
    stream: cuda.Stream,
    in: In,
    rows: usize,
    out: u64,
    xs: u64,
    rec: @import("cuda_gdn_recover.zig").RecoverSsm,
    fmt: @import("cuda_seq_bytes.zig").GdnStateFmt,
) !void {
    if (fmt == .f32) return launch(f, stream, in, rows, out, xs);
    var active: [2]Cut = undefined;
    var nc: usize = 0;
    for (in.cuts) |c| {
        if (c.row == 0) continue;
        if (c.conv == 0 or c.state == 0 or c.row > rows) return error.UnexpectedTensor;
        active[nc] = c;
        nc += 1;
    }
    if (nc == 0) return launch(f, stream, in, rows, out, xs);
    if (nc == 2 and active[1].row < active[0].row) std.mem.swap(Cut, &active[0], &active[1]);
    const state_elems: usize = in.heads.nv * gdn.dv * gdn.dk;
    const pw = in.heads.projWidth();
    const vd = in.heads.valueDim();
    var start: usize = 0;
    var cur_state = in.state;
    var cur_conv = in.conv;
    for (active[0..nc], 0..) |c, ci| {
        const stop: usize = c.row;
        if (stop > start) {
            const len = stop - start;
            var seg = in;
            seg.proj = in.proj + start * pw * 2;
            seg.conv = cur_conv;
            seg.state = cur_state;
            seg.state_out = in.state_out;
            seg.cuts = .{ .{}, .{} };
            try launch(f, stream, seg, len, out + start * vd * 2, xs + start * (vd / 32) * 4);
            cur_state = in.state_out;
        }
        try rec.convertF32ToCompact(stream, fmt, cur_state, c.state, state_elems);
        const dup_next = ci + 1 < nc and active[ci + 1].row == stop;
        if (stop < rows and !dup_next) {
            try rec.convertCompactToF32(stream, fmt, c.state, in.state_out, state_elems);
            cur_state = in.state_out;
        }
        start = stop;
        cur_conv = c.conv;
    }
    if (start < rows) {
        var seg = in;
        seg.proj = in.proj + start * pw * 2;
        seg.conv = cur_conv;
        seg.state = cur_state;
        seg.state_out = in.state_out;
        seg.cuts = .{ .{}, .{} };
        try launch(f, stream, seg, rows - start, out + start * vd * 2, xs + start * (vd / 32) * 4);
    } else if (in.state_out != cur_state) {
        try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(in.state_out, cur_state, state_elems * 4, stream.handle), "cuMemcpyDtoDAsync");
    }
}

/// fn_gdn_norm over `rows` readouts ys: the gated norm into out, its sums into xs.
pub fn norm(f: cuda.Function, stream: cuda.Stream, ys: u64, proj: u64, norm_w: u64, out: u64, xs: u64, rows: usize, heads: Heads) !void {
    var b: cuda.Args = .{};
    for ([_]u64{ ys, proj, norm_w }) |v| b.add(v);
    b.add(eps);
    for ([_]u64{ out, xs }) |v| b.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = heads.nv }, .block = .{ .x = gdn.dv } }, stream, &b);
}
