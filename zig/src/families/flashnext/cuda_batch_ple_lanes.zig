const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Batched multi-lane PLE conv, tail shift, and tap copy using device-staged lane descriptors.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);

        pub const max_lanes = parts.attn_lanes;
        pub const Lane = extern struct { tail: u64 = 0, row0: c_int = 0, rows: c_int = 0 };

        comptime {
            std.debug.assert(@sizeOf(Lane) == parts.ple_lane_bytes and @sizeOf(Lane) == 16);
        }

        /// Bucket small <=8-row lane grids so shared graphs replay across mixed draft lengths.
        pub fn gridRows(widest: usize) usize {
            return if (widest <= 8) 8 else widest;
        }

        /// Stages PLE lane descriptors into `s.ple_lanes` once per pass (replaces per-lane launches).
        pub fn stage(self: anytype) !bool {
            self.ple_lanes_widest = 0;
            if (comptime !@hasDecl(@TypeOf(self.tri), "pleConvLanesFn")) return false;
            if (self.lanes.len < 2 or self.lanes.len > max_lanes) return false;
            if (self.tri.pleConvLanesFn() == null) return false;
            const s = self.s;
            const raw = s.hostPleLanes();
            const tab: []Lane = @alignCast(std.mem.bytesAsSlice(Lane, raw));
            var row0: usize = 0;
            var widest: usize = 0;
            for (self.lanes, tab[0..self.lanes.len]) |l, *x| {
                x.* = .{ .tail = l.seq.tail.ptr, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
                widest = @max(widest, l.rows);
                row0 += l.rows;
            }
            try self.upload(s.ple_lanes, raw[0 .. self.lanes.len * @sizeOf(Lane)]);
            self.ple_lanes_widest = widest;
            return true;
        }

        /// Batched multi-lane PLE conv + tail shift; false falls back to per-lane launches.
        pub fn once(self: anytype, lw: anytype) !bool {
            if (comptime !@hasDecl(@TypeOf(self.tri), "pleConvLanesFn")) return false;
            if (!self.ple_lanes_staged or self.lanes.len < 2 or self.lanes.len > max_lanes) return false;
            const conv_fn = self.tri.pleConvLanesFn() orelse return false;
            const s = self.s;
            const rows_grid = gridRows(self.ple_lanes_widest);
            var a: cuda.Args = .{};
            for ([_]u64{ s.ple_gated, s.ple_pss, lw.nc.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow }) |p| a.add(p);
            a.add(wt.eps);
            for ([_]usize{ wt.dims, wt.streams, 4, 3 }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(s.ple_lanes);
            const n_lanes: u32 = @intCast(self.lanes.len);
            try cuda.launch.launch(conv_fn, .{ .pdl = self.k.pdl, .grid = .{ .x = @intCast(rows_grid), .y = @intCast((wt.wide + 511) / 512), .z = n_lanes }, .block = .{ .x = 512 } }, self.stream, &a);
            var sh: cuda.Args = .{};
            sh.add(s.ple_nrow);
            sh.add(@as(i64, @intCast(wt.wide)));
            sh.add(@as(c_int, @intCast(wt.ple_tail_n)));
            sh.add(@as(c_int, @intCast(wt.wide)));
            sh.add(s.ple_lanes);
            try cuda.launch.launch(self.k.ple_shift_lanes, .{ .pdl = self.k.pdl, .grid = .{ .x = @intCast((wt.wide + 255) / 256), .y = n_lanes }, .block = .{ .x = 256 } }, self.stream, &sh);
            return true;
        }

        /// Stages per-lane tap destinations into `s.tap_lanes` once per pass when taps are active.
        pub fn stageTaps(self: anytype) !bool {
            self.tap_lanes_widest = 0;
            if (self.hooks.taps.count == 0 or self.lanes.len < 2 or self.lanes.len > max_lanes) return false;
            const s = self.s;
            const raw = s.hostTapLanes();
            const tab: []Lane = @alignCast(std.mem.bytesAsSlice(Lane, raw));
            var row0: usize = 0;
            var widest: usize = 0;
            for (self.lanes, tab[0..self.lanes.len]) |l, *x| {
                x.* = .{ .tail = l.taps, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
                widest = @max(widest, l.rows);
                row0 += l.rows;
            }
            try self.upload(s.tap_lanes, raw[0 .. self.lanes.len * @sizeOf(Lane)]);
            self.tap_lanes_widest = widest;
            return true;
        }

        /// Batched multi-lane tap copy for tap index `ti` (bit-exact with per-lane fn_copy_cols).
        pub fn copyTaps(self: anytype, ti: usize, pitch: usize) !bool {
            if (!self.tap_lanes_staged or self.lanes.len < 2 or self.lanes.len > max_lanes) return false;
            const s = self.s;
            const rows_grid = gridRows(self.tap_lanes_widest);
            var a: cuda.Args = .{};
            a.add(s.mixed);
            a.add(@as(i64, @intCast(ti * wt.dims)));
            a.add(@as(i64, @intCast(pitch)));
            a.add(@as(c_int, @intCast(wt.dims)));
            a.add(s.tap_lanes);
            try cuda.launch.launch(self.k.copy_taps_lanes, .{ .pdl = self.k.pdl, .grid = .{ .x = @intCast((wt.dims + 255) / 256), .y = @intCast(rows_grid), .z = @intCast(self.lanes.len) }, .block = .{ .x = 256 } }, self.stream, &a);
            return true;
        }

        test {
            _ = @import("cuda_batch_ple_lanes_test.zig").NS(S);
        }
    };
}
