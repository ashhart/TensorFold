const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! cuda_batch_gdn_lanes.once with a driver that counts launches.
        const std = @import("std");
        const t = std.testing;
        const cuda = @import("cuda");
        const env = @import("sys").env;
        const parts = @import("cuda_batch_state.zig").NS(S);
        const lanes = @import("cuda_batch_gdn_lanes.zig").NS(S);
        const Layer = @import("cuda_prompt_load.zig").NS(S).Layer;

        const Mock = struct {
            var calls: usize = 0;
            var front_grid_x: c_uint = 0;
            fn launch(_: cuda.abi.Function, gx: c_uint, _: c_uint, gz: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
                calls += 1;
                if (gz > 1 and front_grid_x == 0) front_grid_x = gx;
                return 0;
            }
        };

        const Scratch = struct {
            proj: u64,
            gdn_lanes: u64 = 0x90000,
            gq: u64 = 0x10000,
            gk: u64 = 0x20000,
            gv: u64 = 0x30000,
            ggb: u64 = 0x40000,
            ys: u64 = 0x50000,
            host_buf: [parts.gdn_lanes_bytes]u8 align(8) = @splat(0),
            pub fn hostGdnLanes(s: *Scratch) []u8 {
                return &s.host_buf;
            }
        };
        const Kernels = struct { pdl: bool = false, lanes_keep: cuda.Function, lanes_front: cuda.Function, lanes_chain: cuda.Function, lanes_shift: cuda.Function };
        const Collective = struct { id: u32 = 0 };

        /// What stage() and once() read of a batch.Pass: lanes, scratch, kernels, stream, model.
        const Pass = struct {
            lanes: []const parts.Lane,
            s: *Scratch,
            k: Kernels,
            stream: cuda.Stream,
            m: struct { collective: ?*const Collective = null, layers: []const Layer },
            gdn_lanes_staged: bool = false,
            gdn_lanes_widest: usize = 0,
            gdn_lanes_keeps: u64 = 0,
            uploads: usize = 0,
            pub fn upload(self: *Pass, _: u64, _: []const u8) !void {
                self.uploads += 1;
            }
        };

        var history: [2]i64 = .{ 0, 0 };

        fn buf(d: *const cuda.Driver, ptr: u64) cuda.DeviceBuffer {
            return .{ .d = d, .ptr = ptr, .len = 0 };
        }

        /// out.len lanes of `rows` rows each, every lane with its own conv window and state.
        fn round(d: *const cuda.Driver, conv: []cuda.DeviceBuffer, state: []cuda.DeviceBuffer, out: []parts.Lane, rows: usize, keep: ?*const parts.Keep) []parts.Lane {
            for (out, 0..) |*l, i| {
                conv[i] = buf(d, 0x100000 + i * 0x1000);
                state[i] = buf(d, 0x200000 + i * 0x1000);
                l.* = .{ .seq = .{ .conv = conv[i .. i + 1], .state = state[i .. i + 1], .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = buf(d, 0), .history = &history, .cap = 4096, .scores = 0 }, .pos = 0, .rows = rows, .keep = keep };
            }
            return out;
        }

        fn pass(d: *const cuda.Driver, sc: *Scratch, ls: []const parts.Lane, layers: []const Layer, proj: u64) Pass {
            sc.proj = proj;
            const f: cuda.Function = .{ .d = d, .handle = @ptrFromInt(1) };
            return .{ .lanes = ls, .s = sc, .k = .{ .lanes_keep = f, .lanes_front = f, .lanes_chain = f, .lanes_shift = f }, .stream = .{ .d = d, .handle = null }, .m = .{ .layers = layers } };
        }

        /// stage() + once() on `p` answers `took` and launches `launches` kernels.
        fn expectOnce(p: *Pass, lw: *const Layer, took: bool, launches: usize) !void {
            Mock.calls = 0;
            Mock.front_grid_x = 0;
            p.gdn_lanes_staged = try lanes.stage(p);
            try t.expectEqual(took, p.gdn_lanes_staged);
            try t.expectEqual(@as(usize, if (took) 1 else 0), p.uploads);
            try t.expectEqual(took, try lanes.once(p, lw, 0, 0));
            try t.expectEqual(launches, Mock.calls);
        }

        test "lanes' DeltaNet steps: device-staged descriptors, <=8-row grid bucketing, and negative controls" {
            var d: cuda.Driver = undefined;
            d.api.cuLaunchKernel = Mock.launch;
            var lw: Layer = undefined;
            @memset(std.mem.asBytes(&lw), 0);
            lw.linear = true;
            lw.heads = .full;
            const layers = [_]Layer{lw};
            const sc = try t.allocator.create(Scratch);
            defer t.allocator.destroy(sc);
            sc.* = .{ .proj = 0x400000 };
            var conv: [lanes.gdn_lanes_max + 1]cuda.DeviceBuffer = undefined;
            var state: [lanes.gdn_lanes_max + 1]cuda.DeviceBuffer = undefined;
            var ls: [lanes.gdn_lanes_max + 1]parts.Lane = undefined;
            _ = env.unsetenv("TF_FLASHNEXT_GDN_LANES");

            // controls: 2 lanes up to gdn_lanes_max (64), <=8 rows bucketed to 8, >8 rows exact
            try t.expectEqual(@as(usize, 64), lanes.gdn_lanes_max);
            for ([_]usize{ 2, 3, 33, 48, lanes.gdn_lanes_max }) |n| {
                var p = pass(&d, sc, round(&d, &conv, &state, ls[0..n], 5, null), &layers, 0x400000);
                try expectOnce(&p, &lw, true, 3);
                try t.expectEqual(@as(c_uint, 8), Mock.front_grid_x);
                const tab: []const lanes.GdnLane = @alignCast(std.mem.bytesAsSlice(lanes.GdnLane, sc.hostGdnLanes()));
                if (n >= 33) for (32..n) |i| {
                    try t.expectEqual(conv[i].ptr, tab[i].conv);
                    try t.expectEqual(state[i].ptr, tab[i].state);
                    try t.expectEqual(@as(c_int, @intCast(i * 5)), tab[i].row0);
                    try t.expectEqual(@as(c_int, 5), tab[i].rows);
                };
            }
            var p9 = pass(&d, sc, round(&d, &conv, &state, ls[0..2], 9, null), &layers, 0x400000);
            try expectOnce(&p9, &lw, true, 3);
            try t.expectEqual(@as(c_uint, 9), Mock.front_grid_x);
            var keep: parts.Keep = .{};
            keep.layers[0] = .{ .proj = 0x600000, .hist = 0x700000, .state_out = 0x800000 };
            var kept = pass(&d, sc, round(&d, &conv, &state, ls[0..2], 9, &keep), &layers, 0x400000);
            try expectOnce(&kept, &lw, true, 4);
            try t.expectEqual(@as(u64, 1), kept.gdn_lanes_keeps);
            var logged: parts.Keep = .{};
            logged.layers[0] = .{ .proj = 0x600000, .hist = 0x700000, .log = 0x900000, .log_ctl = 0x900100 };
            var kept_logged = pass(&d, sc, round(&d, &conv, &state, ls[0..2], 8, &logged), &layers, 0x400000);
            try expectOnce(&kept_logged, &lw, true, 3); // ReplaySSM: front folds keep, chain skips state_out
            try t.expectEqual(@as(u64, 0), kept_logged.gdn_lanes_keeps);
            const mixed_lanes = round(&d, &conv, &state, ls[0..2], 8, &logged);
            mixed_lanes[1].keep = &keep;
            var kept_mixed = pass(&d, sc, mixed_lanes, &layers, 0x400000);
            try expectOnce(&kept_mixed, &lw, true, 4); // mixed logged + unlogged kept lanes still run lanes_keep
            try t.expectEqual(@as(u64, 1), kept_mixed.gdn_lanes_keeps);

            // fallbacks & negative controls: false and 0 launches
            var one = pass(&d, sc, round(&d, &conv, &state, ls[0..1], 9, null), &layers, 0x400000);
            try expectOnce(&one, &lw, false, 0);
            var one_kept = pass(&d, sc, round(&d, &conv, &state, ls[0..1], 9, &keep), &layers, 0x400000);
            try expectOnce(&one_kept, &lw, false, 0);
            var many = pass(&d, sc, round(&d, &conv, &state, ls[0 .. lanes.gdn_lanes_max + 1], 9, null), &layers, 0x400000);
            try expectOnce(&many, &lw, false, 0);
            var wide = pass(&d, sc, round(&d, &conv, &state, ls[0..2], 64, null), &layers, 0x400000);
            try expectOnce(&wide, &lw, false, 0);
            var odd = pass(&d, sc, round(&d, &conv, &state, ls[0..2], 9, null), &layers, 0x400008);
            try expectOnce(&odd, &lw, false, 0);
            var odd_keep = keep;
            odd_keep.layers[0].hist = 0x700004;
            var odd_hist = pass(&d, sc, round(&d, &conv, &state, ls[0..2], 9, &odd_keep), &layers, 0x400000);
            try expectOnce(&odd_hist, &lw, false, 0);
            const collective: Collective = .{};
            var tp = pass(&d, sc, round(&d, &conv, &state, ls[0..2], 9, null), &layers, 0x400000);
            tp.m.collective = &collective;
            try expectOnce(&tp, &lw, false, 0);
            var half = lw;
            half.heads = .half;
            const half_layers = [_]Layer{half};
            var halved = pass(&d, sc, round(&d, &conv, &state, ls[0..2], 9, null), &half_layers, 0x400000);
            try expectOnce(&halved, &half, false, 0);

            _ = env.setenv("TF_FLASHNEXT_GDN_LANES", "0", 1);
            defer _ = env.unsetenv("TF_FLASHNEXT_GDN_LANES");
            var off = pass(&d, sc, round(&d, &conv, &state, ls[0..2], 9, null), &layers, 0x400000);
            try expectOnce(&off, &lw, false, 0);
        }
    };
}
