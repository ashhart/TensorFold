const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A shared pass's DeltaNet steps over its lanes in one launch each (fn_gdn_lanes_*).
        const std = @import("std");
        const cuda = @import("cuda");
        const gdn = @import("cuda_gdn.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const ple_lanes = @import("cuda_batch_ple_lanes.zig").NS(S);
        const LayerKeep = parts.LayerKeep;
        const Layer = @import("cuda_prompt_load.zig").NS(S).Layer;

        /// A shared pass's lane descriptor for fn_gdn_lanes_* (fn_lanes::Lane, device-staged).
        pub const GdnLane = extern struct { proj: u64 = 0, conv: u64 = 0, state: u64 = 0, state_out: u64 = 0, log: u64 = 0, ctl: u64 = 0, keep_proj: u64 = 0, keep_hist: u64 = 0, row0: c_int = 0, rows: c_int = 0 };
        pub const gdn_lanes_max = parts.attn_lanes;

        comptime {
            std.debug.assert(@sizeOf(GdnLane) == parts.gdn_lane_bytes and @sizeOf(GdnLane) == 72);
            std.debug.assert(wt.linear_n <= 64);
        }

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        /// TF_FLASHNEXT_GDN_LANES=0: a shared pass's DeltaNet steps a lane at a time (default: one launch a step).
        pub fn on() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_LANES", true) catch true;
        }

        /// Stages all linear layers' lane descriptors into `s.gdn_lanes` once per pass (replaces by-value struct args).
        pub fn stage(self: anytype) !bool {
            self.gdn_lanes_widest = 0;
            self.gdn_lanes_keeps = 0;
            if (!on() or self.lanes.len < 2 or self.lanes.len > gdn_lanes_max or self.m.collective != null) return false;
            var has_linear = false;
            for (self.m.layers) |*lw| {
                if (!lw.linear) continue;
                has_linear = true;
                if (!lw.heads.eql(.full)) return false;
            }
            if (!has_linear) return false;
            const s = self.s;
            var row0_chk: usize = 0;
            var widest: usize = 0;
            for (self.lanes) |l| {
                if (l.rows >= 64) return false;
                if ((s.proj + row0_chk * gdn.proj_width * 2) % 16 != 0) return false;
                widest = @max(widest, l.rows);
                row0_chk += l.rows;
            }
            const raw = s.hostGdnLanes();
            const tab: []GdnLane = @alignCast(std.mem.bytesAsSlice(GdnLane, raw));
            var keeps_mask: u64 = 0;
            for (self.m.layers, 0..) |*lw, layer| {
                if (!lw.linear) continue;
                const li = wt.linearIndex(layer);
                const dst = tab[li * gdn_lanes_max ..][0..self.lanes.len];
                var row0: usize = 0;
                var keeps = false;
                for (self.lanes, dst) |l, *x| {
                    if (li >= l.seq.conv.len or li >= l.seq.state.len) return false;
                    const lk: LayerKeep = if (l.keep) |kp| kp.layers[layer] else .{};
                    if (lk.log != 0 and lk.state_out == 0) return error.UnexpectedTensor;
                    const proj = s.proj + row0 * gdn.proj_width * 2;
                    for ([_]u64{ l.seq.conv[li].ptr, lk.proj, lk.hist }) |p| if (p % 16 != 0) return false;
                    x.* = .{ .proj = proj, .conv = l.seq.conv[li].ptr, .state = l.seq.state[li].ptr, .state_out = lk.state_out, .log = lk.log, .ctl = lk.log_ctl, .keep_proj = lk.proj, .keep_hist = lk.hist, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
                    keeps = keeps or lk.proj != 0 or lk.hist != 0;
                    row0 += l.rows;
                }
                if (keeps) keeps_mask |= @as(u64, 1) << @intCast(li);
            }
            try self.upload(s.gdn_lanes, raw);
            self.gdn_lanes_widest = widest;
            self.gdn_lanes_keeps = keeps_mask;
            return true;
        }

        /// A shared pass's DeltaNet steps, one launch each; false: the caller loops.
        pub fn once(self: anytype, lw: *const Layer, layer: usize, li: usize) !bool {
            _ = layer;
            if (!self.gdn_lanes_staged or !on() or self.lanes.len < 2 or self.lanes.len > gdn_lanes_max or self.m.collective != null or !lw.heads.eql(.full)) return false;
            const s = self.s;
            const n: u32 = @intCast(self.lanes.len);
            const dev_lanes: u64 = s.gdn_lanes + li * gdn_lanes_max * @sizeOf(GdnLane);
            const keeps = ((self.gdn_lanes_keeps >> @intCast(li)) & 1) != 0;
            if (keeps) {
                var a: cuda.Args = .{};
                a.add(dev_lanes);
                try cuda.launch.launch(self.k.lanes_keep, .{ .pdl = self.k.pdl, .grid = .{ .x = 64, .y = n }, .block = .{ .x = 256 } }, self.stream, &a);
            }
            const grid_rows = ple_lanes.gridRows(self.gdn_lanes_widest);
            var f: cuda.Args = .{};
            f.add(lw.cw.ptr);
            f.add(lw.a_log.ptr);
            f.add(lw.dt.ptr);
            f.add(s.gq);
            f.add(s.gk);
            f.add(s.gv);
            f.add(s.ggb);
            f.add(cint(parts.late_rows));
            f.add(dev_lanes);
            try cuda.launch.launch(self.k.lanes_front, .{ .pdl = self.k.pdl, .grid = .{ .x = @intCast(grid_rows), .y = gdn.nk + gdn.nv, .z = n }, .block = .{ .x = 256 } }, self.stream, &f);
            var c: cuda.Args = .{};
            c.add(s.gq);
            c.add(s.gk);
            c.add(s.gv);
            c.add(s.ggb);
            c.add(s.ys);
            c.add(cint(parts.late_rows));
            c.add(cint(parts.late_store));
            c.add(dev_lanes);
            try cuda.launch.launch(self.k.lanes_chain, .{ .pdl = self.k.pdl, .grid = .{ .x = gdn.nv, .y = gdn.dv / 16, .z = n }, .block = .{ .x = 128 } }, self.stream, &c);
            var w: cuda.Args = .{};
            w.add(dev_lanes);
            try cuda.launch.launch(self.k.lanes_shift, .{ .pdl = self.k.pdl, .grid = .{ .x = @intCast((gdn.conv_dim + 255) / 256), .y = n }, .block = .{ .x = 256 } }, self.stream, &w);
            return true;
        }

        test {
            _ = @import("cuda_batch_gdn_lanes_test.zig").NS(S);
        }
    };
}
