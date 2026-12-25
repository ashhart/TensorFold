const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Host contract and negative-control tests for device-staged PleLanes and TapLanes.
        const std = @import("std");
        const t = std.testing;
        const cuda = @import("cuda");
        const parts = @import("cuda_batch_state.zig").NS(S);
        const ple_lanes = @import("cuda_batch_ple_lanes.zig").NS(S);

        const Mock = struct {
            var calls: usize = 0;
            var last_gx: c_uint = 0;
            var last_gy: c_uint = 0;
            var last_gz: c_uint = 0;
            fn launch(_: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
                calls += 1;
                last_gx = gx;
                last_gy = gy;
                last_gz = gz;
                return 0;
            }
        };

        const Scratch = struct {
            ple_gated: u64 = 0x1000,
            ple_pss: u64 = 0x2000,
            h: u64 = 0x3000,
            ple_nrow: u64 = 0x4000,
            mixed: u64 = 0x5000,
            ple_lanes: u64 = 0x6000,
            tap_lanes: u64 = 0x7000,
            ple_buf: [parts.ple_lanes_bytes]u8 align(8) = @splat(0),
            tap_buf: [parts.tap_lanes_bytes]u8 align(8) = @splat(0),
            pub fn hostPleLanes(s: *Scratch) []u8 {
                return &s.ple_buf;
            }
            pub fn hostTapLanes(s: *Scratch) []u8 {
                return &s.tap_buf;
            }
        };

        const Tri = struct {
            fn_opt: ?cuda.Function,
            pub fn pleConvLanesFn(tr: Tri) ?cuda.Function {
                return tr.fn_opt;
            }
        };

        const Pass = struct {
            lanes: []const parts.Lane,
            s: *Scratch,
            tri: Tri,
            k: struct { pdl: bool = false, ple_shift_lanes: cuda.Function, copy_taps_lanes: cuda.Function },
            hooks: parts.Hooks = .{},
            stream: cuda.Stream,
            ple_lanes_staged: bool = false,
            ple_lanes_widest: usize = 0,
            tap_lanes_staged: bool = false,
            tap_lanes_widest: usize = 0,
            uploads: usize = 0,
            pub fn upload(self: *Pass, _: u64, _: []const u8) !void {
                self.uploads += 1;
            }
        };

        var history: [2]i64 = .{ 0, 0 };

        fn mkLane(d: *const cuda.Driver, tail: u64, rows: usize, taps: u64) parts.Lane {
            return .{
                .seq = .{ .conv = &.{}, .state = &.{}, .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = d, .ptr = tail, .len = 0 }, .history = &history, .cap = 4096, .scores = 0 },
                .pos = 0,
                .rows = rows,
                .taps = taps,
            };
        }

        test "PleLanes and TapLanes: ABI layout, grid bucketing, descriptor staging, and negative controls" {
            try t.expectEqual(@as(usize, 16), @sizeOf(ple_lanes.Lane));
            for (1..9) |r| try t.expectEqual(@as(usize, 8), ple_lanes.gridRows(r));
            try t.expectEqual(@as(usize, 9), ple_lanes.gridRows(9));
            try t.expectEqual(@as(usize, 16), ple_lanes.gridRows(16));

            var d: cuda.Driver = undefined;
            d.api.cuLaunchKernel = Mock.launch;
            const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
            var sc: Scratch = .{};
            var lw: struct { nc: cuda.DeviceBuffer, ple_cw: cuda.DeviceBuffer } = .{
                .nc = .{ .d = &d, .ptr = 0xA000, .len = 0 },
                .ple_cw = .{ .d = &d, .ptr = 0xB000, .len = 0 },
            };

            const ls = [_]parts.Lane{ mkLane(&d, 0x10000, 3, 0x80000), mkLane(&d, 0x20000, 5, 0x90000) };
            var p: Pass = .{
                .lanes = &ls,
                .s = &sc,
                .tri = .{ .fn_opt = f },
                .k = .{ .ple_shift_lanes = f, .copy_taps_lanes = f },
                .hooks = .{ .taps = .{ .count = 5 } },
                .stream = .{ .d = &d, .handle = null },
            };
            p.ple_lanes_staged = try ple_lanes.stage(&p);
            try t.expect(p.ple_lanes_staged);
            try t.expectEqual(@as(usize, 5), p.ple_lanes_widest);
            try t.expectEqual(@as(usize, 1), p.uploads);
            const ple_tab: []const ple_lanes.Lane = @alignCast(std.mem.bytesAsSlice(ple_lanes.Lane, sc.hostPleLanes()));
            try t.expectEqual(@as(u64, 0x10000), ple_tab[0].tail);
            try t.expectEqual(@as(c_int, 0), ple_tab[0].row0);
            try t.expectEqual(@as(c_int, 3), ple_tab[0].rows);
            try t.expectEqual(@as(u64, 0x20000), ple_tab[1].tail);
            try t.expectEqual(@as(c_int, 3), ple_tab[1].row0);
            try t.expectEqual(@as(c_int, 5), ple_tab[1].rows);

            Mock.calls = 0;
            try t.expect(try ple_lanes.once(&p, &lw));
            try t.expectEqual(@as(usize, 2), Mock.calls);

            p.tap_lanes_staged = try ple_lanes.stageTaps(&p);
            try t.expect(p.tap_lanes_staged);
            const tap_tab: []const ple_lanes.Lane = @alignCast(std.mem.bytesAsSlice(ple_lanes.Lane, sc.hostTapLanes()));
            try t.expectEqual(@as(u64, 0x80000), tap_tab[0].tail);
            try t.expectEqual(@as(u64, 0x90000), tap_tab[1].tail);
            Mock.calls = 0;
            try t.expect(try ple_lanes.copyTaps(&p, 2, 10240));
            try t.expectEqual(@as(usize, 1), Mock.calls);
            try t.expectEqual(@as(c_uint, 8), Mock.last_gy);
            try t.expectEqual(@as(c_uint, 2), Mock.last_gz);

            // negative controls: lone lane, >max_lanes, missing pleConvLanesFn, zero taps, unstaged once/copyTaps
            var lone = p;
            lone.lanes = ls[0..1];
            lone.uploads = 0;
            try t.expect(!try ple_lanes.stage(&lone));
            try t.expect(!try ple_lanes.stageTaps(&lone));
            try t.expectEqual(@as(usize, 0), lone.uploads);

            var no_fn = p;
            no_fn.tri = .{ .fn_opt = null };
            no_fn.ple_lanes_staged = false;
            try t.expect(!try ple_lanes.stage(&no_fn));
            Mock.calls = 0;
            try t.expect(!try ple_lanes.once(&no_fn, &lw));
            try t.expectEqual(@as(usize, 0), Mock.calls);

            var no_taps = p;
            no_taps.hooks.taps.count = 0;
            no_taps.tap_lanes_staged = false;
            try t.expect(!try ple_lanes.stageTaps(&no_taps));
            Mock.calls = 0;
            try t.expect(!try ple_lanes.copyTaps(&no_taps, 0, 10240));
            try t.expectEqual(@as(usize, 0), Mock.calls);

            try t.expectEqual(@as(usize, 64), ple_lanes.max_lanes);
            var too_many: [ple_lanes.max_lanes + 1]parts.Lane = undefined;
            for (&too_many, 0..) |*l, i| l.* = mkLane(&d, 0x10000 + i * 0x100, 2, 0x80000 + i * 0x100);
            for ([_]usize{ 33, ple_lanes.max_lanes }) |n| {
                var wide = p;
                wide.lanes = too_many[0..n];
                wide.uploads = 0;
                wide.ple_lanes_staged = try ple_lanes.stage(&wide);
                try t.expect(wide.ple_lanes_staged);
                wide.tap_lanes_staged = try ple_lanes.stageTaps(&wide);
                try t.expect(wide.tap_lanes_staged);
                const wide_ple: []const ple_lanes.Lane = @alignCast(std.mem.bytesAsSlice(ple_lanes.Lane, sc.hostPleLanes()));
                const wide_tap: []const ple_lanes.Lane = @alignCast(std.mem.bytesAsSlice(ple_lanes.Lane, sc.hostTapLanes()));
                for (32..n) |i| {
                    try t.expectEqual(@as(u64, 0x10000 + i * 0x100), wide_ple[i].tail);
                    try t.expectEqual(@as(c_int, @intCast(i * 2)), wide_ple[i].row0);
                    try t.expectEqual(@as(c_int, 2), wide_ple[i].rows);
                    try t.expectEqual(@as(u64, 0x80000 + i * 0x100), wide_tap[i].tail);
                }
                Mock.calls = 0;
                try t.expect(try ple_lanes.copyTaps(&wide, 2, 10240));
                try t.expectEqual(@as(c_uint, @intCast(n)), Mock.last_gz);
            }
            var over = p;
            over.lanes = &too_many;
            try t.expect(!try ple_lanes.stage(&over));
            try t.expect(!try ple_lanes.stageTaps(&over));
        }
    };
}
