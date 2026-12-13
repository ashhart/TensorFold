const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Pending DeltaNet rows (TF_FLASHNEXT_KEEP_LATE): a window's rows into its stream's log, its chain after them.
        const cuda = @import("cuda");
        const gdn = @import("cuda_gdn.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const Layer = @import("cuda_prompt_load.zig").NS(S).Layer;

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        /// fn_gdn_front_log: q as fn_gdn_front's, k/v/gates into `keep`'s log, and conv channels/history for rollback.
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
            f.add(keep.proj);
            f.add(keep.hist);
            try cuda.launch.launch(k.front_log, .{ .pdl = k.pdl, .grid = .{ .x = @intCast(rows), .y = gdn.nk + gdn.nv }, .block = .{ .x = 256 } }, stream, &f);
        }

        /// fn_gdn_rows_late with no window: the pending rows applied to `state` in place.
        pub fn flush(k: anytype, stream: cuda.Stream, keep: parts.LayerKeep, state: u64) !void {
            var a: cuda.Args = .{};
            a.add(@as(u64, 0));
            a.add(keep.log);
            a.add(keep.log_ctl);
            a.add(cint(parts.late_rows));
            a.add(cint(parts.late_rows));
            a.add(state);
            a.add(state);
            a.add(cint(0));
            a.add(@as(u64, 0));
            try cuda.launch.launch(k.chain_late, .{ .pdl = k.pdl, .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, stream, &a);
        }

        /// fn_gdn_rows_late_2 (or fn_gdn_rows_late): pending rows on `state`, window into ys; state_out=0 skips write.
        pub fn chain(k: anytype, stream: cuda.Stream, gq: u64, keep: parts.LayerKeep, state: u64, rows: usize, ys: u64) !void {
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
            if (@hasField(@TypeOf(k.*), "chain_late_2")) {
                try cuda.launch.launch(k.chain_late_2, .{ .pdl = k.pdl, .grid = .{ .x = gdn.nv, .y = gdn.dv / 8 }, .block = .{ .x = 128 } }, stream, &a);
                return;
            }
            try cuda.launch.launch(k.chain_late, .{ .pdl = k.pdl, .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, stream, &a);
        }

        test {
            _ = @import("cuda_replayssm_test.zig").NS(S);
        }
    };
}
