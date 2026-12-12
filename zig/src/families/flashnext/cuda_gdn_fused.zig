const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The prompt GDN block's launches: fn_gdn_fused (one kernel a value head), the norm.
        const std = @import("std");
        const cuda = @import("cuda");
        const gdn = @import("cuda_gdn.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const parts = @import("cuda_batch_state.zig").NS(S);
        const eps = @import("cuda_prompt_wt.zig").NS(S).eps;

        /// One kernel a value head for a lone stream's pass, unless GDN_FUSED=0.
        pub fn on() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_FUSED", true) catch true;
        }

        /// fn_gdn_fused's inputs: projection rows, conv window and taps, gate parameters, the state and where it goes.
        pub const In = struct { proj: u64, conv: u64, cw: u64, a_log: u64, dt: u64, state: u64, state_out: u64, norm: u64, heads: Heads, cuts: [2]Cut = .{ .{}, .{} } };

        /// A prompt cache mark inside the pass: the state after `row` rows (1 .. rows) also into `state`; row 0: none.
        pub const Cut = struct { row: u32 = 0, state: u64 = 0 };

        /// fn_gdn_front, fn_gdn_chain_tpr and fn_gdn_norm over `rows` rows in one launch (their bits): out and xs.
        pub fn launch(f: cuda.Function, pdl: bool, stream: cuda.Stream, in: In, rows: usize, out: u64, xs: u64) !void {
            var a: cuda.Args = .{};
            for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
            a.add(@as(c_int, @intCast(rows)));
            a.add(in.norm);
            a.add(eps);
            for ([_]u64{ out, xs, 0 }) |v| a.add(v); // no fp32 readouts kept
            // the marks run with whole heads only: fn_gdn_fused_h8 (half) omits the cut args, batch_h4 keeps them at 0
            std.debug.assert(in.heads.nv == gdn.nv or (in.cuts[0].row == 0 and in.cuts[1].row == 0));
            if (!in.heads.eql(.half)) for (in.cuts) |c| {
                a.add(@as(c_int, @intCast(c.row)));
                a.add(c.state);
            };
            try cuda.launch.launch(f, .{ .pdl = pdl, .grid = .{ .x = in.heads.nv }, .block = .{ .x = parts.gdn_fused_threads }, .shared = parts.gdn_fused_smem }, stream, &a);
        }

        /// fn_gdn_norm over `rows` readouts ys: the gated norm into out, its sums into xs.
        pub fn norm(f: cuda.Function, pdl: bool, stream: cuda.Stream, ys: u64, proj: u64, norm_w: u64, out: u64, xs: u64, rows: usize, heads: Heads) !void {
            var b: cuda.Args = .{};
            for ([_]u64{ ys, proj, norm_w }) |v| b.add(v);
            b.add(eps);
            for ([_]u64{ out, xs }) |v| b.add(v);
            try cuda.launch.launch(f, .{ .pdl = pdl, .grid = .{ .x = @intCast(rows), .y = heads.nv }, .block = .{ .x = gdn.dv } }, stream, &b);
        }
    };
}
