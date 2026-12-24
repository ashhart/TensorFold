const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! ReplaySSM host tests: folded keeps, null state_out, compact roll, loop adapters, pointer stability.
        const std = @import("std");
        const cuda = @import("cuda");
        const parts = @import("cuda_batch_state.zig").NS(S);
        const late = @import("cuda_batch_late.zig").NS(S);
        const roll = @import("cuda_mtp_roll.zig").NS(S);
        const Draft = @import("cuda_mtp.zig").NS(S).Draft;
        const Extra = @import("cuda_loop_draft.zig").NS(S).Extra;
        const gdn = @import("cuda_gdn.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const Layer = @import("cuda_prompt_load.zig").NS(S).Layer;
        const la = @import("loop_adapter.zig");
        const ls = @import("cuda_loop_state.zig");
        const t = std.testing;

        test {
            _ = @import("cuda_replayssm_math_test.zig").NS(S);
        }

        const Mock = struct {
            var launches: usize = 0;
            var last_fn: usize = 0;
            var last_gx: u32 = 0;
            var last_gy: u32 = 0;
            var last_arg6: u64 = 0;
            var last_arg9: u64 = 0;
            var last_arg10: u64 = 0;
            var roll_strides: [64]c_longlong = @splat(0);
            var roll_jobs: usize = 0;

            fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
                launches += 1;
                last_fn = @intFromPtr(f);
                last_gx = gx;
                last_gy = gy;
                if (last_fn == 10) {
                    last_arg9 = @as(*const u64, @ptrCast(@alignCast(args.?[9].?))).*;
                    last_arg10 = @as(*const u64, @ptrCast(@alignCast(args.?[10].?))).*;
                } else if (last_fn == 11 or last_fn == 12) {
                    last_arg6 = @as(*const u64, @ptrCast(@alignCast(args.?[6].?))).*;
                } else if (last_fn == 13) {
                    const jobs = @as(*const parts.RollJobs, @ptrCast(@alignCast(args.?[0].?)));
                    const n: usize = @intCast(jobs.n);
                    for (0..n) |i| if (roll_jobs < roll_strides.len) {
                        roll_strides[roll_jobs] = jobs.j[i].stride;
                        roll_jobs += 1;
                    };
                }
                return 0;
            }

            var blocks: [64]?[]u8 = @splat(null);
            fn alloc(out: *u64, n: usize) callconv(.c) c_int {
                const b = std.heap.page_allocator.alloc(u8, n) catch return 2;
                for (&blocks) |*x| if (x.* == null) {
                    x.* = b;
                    out.* = @intFromPtr(b.ptr);
                    return 0;
                };
                std.heap.page_allocator.free(b);
                return 2;
            }
            fn free(p: u64) callconv(.c) c_int {
                for (&blocks) |*x| if (x.*) |b| if (@intFromPtr(b.ptr) == p) {
                    std.heap.page_allocator.free(b);
                    x.* = null;
                };
                return 0;
            }
            fn memset(p: u64, v: u8, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                const d: [*]u8 = @ptrFromInt(p);
                @memset(d[0..n], v);
                return 0;
            }
            fn driver() cuda.Driver {
                var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
                d.api.cuLaunchKernel = launch;
                d.api.cuMemAlloc_v2 = alloc;
                d.api.cuMemFree_v2 = free;
                d.api.cuMemsetD8Async = memset;
                return d;
            }
        };

        fn twoPassLoop() ls.Loop {
            const cfg: la.Config = .{};
            const geo: la.Geometry = .{};
            var l: ls.Loop = undefined;
            l.cfg = cfg;
            l.passes = 2;
            const ex = la.extraSlots(cfg, geo, 2);
            l.slots = .{ .linear = ex.linear, .attn = ex.attn };
            l.lin_n = 0;
            l.att_n = 0;
            var first_li: ?usize = null;
            for (cfg.core_start..cfg.core_end) |layer| {
                if (geo.isAttn(layer)) l.att_n += 1 else {
                    if (first_li == null) first_li = wt.linearIndex(layer);
                    l.lin_n += 1;
                }
            }
            l.li0 = first_li.?;
            return l;
        }

        test "ReplaySSM: late.front folds keep_proj/keep_hist, late.chain accepts null state_out on late_2, and lateRoll uses compact conv_dim stride including loop adapters" {
            const geo: la.Geometry = .{};
            if (wt.layers_n != geo.layers) return error.SkipZigTest;
            const d = Mock.driver();
            const st: cuda.Stream = .{ .d = &d, .handle = null };
            const K2 = struct { pdl: bool = false, front_log: cuda.Function, chain_late: cuda.Function, chain_late_2: cuda.Function, late_roll: cuda.Function };
            const k2: K2 = .{ .front_log = .{ .d = &d, .handle = @ptrFromInt(10) }, .chain_late = .{ .d = &d, .handle = @ptrFromInt(11) }, .chain_late_2 = .{ .d = &d, .handle = @ptrFromInt(12) }, .late_roll = .{ .d = &d, .handle = @ptrFromInt(13) } };
            var lw: Layer = undefined;
            @memset(std.mem.asBytes(&lw), 0);
            const keep: parts.LayerKeep = .{ .proj = 0xAA00, .hist = 0xBB00, .log = 0xCC00, .log_ctl = 0xDD00, .state_out = 0 };

            Mock.launches = 0;
            try late.front(&k2, st, &lw, 0x1000, 0x2000, 8, 0x3000, keep);
            try t.expectEqual(@as(usize, 10), Mock.last_fn);
            try t.expectEqual(@as(u64, 0xAA00), Mock.last_arg9);
            try t.expectEqual(@as(u64, 0xBB00), Mock.last_arg10);

            try late.chain(&k2, st, 0x3000, keep, 0x4000, 8, 0x5000);
            try t.expectEqual(@as(usize, 12), Mock.last_fn);
            try t.expectEqual(@as(u32, gdn.nv), Mock.last_gx);
            try t.expectEqual(@as(u32, gdn.dv / 8), Mock.last_gy);
            try t.expectEqual(@as(u64, 0), Mock.last_arg6);

            const K1 = struct { pdl: bool = false, chain_late: cuda.Function };
            const k1: K1 = .{ .chain_late = .{ .d = &d, .handle = @ptrFromInt(11) } };
            try late.chain(&k1, st, 0x3000, keep, 0x4000, 8, 0x5000);
            try t.expectEqual(@as(usize, 11), Mock.last_fn);
            try t.expectEqual(@as(u32, gdn.dv / 16), Mock.last_gy);

            const lp = twoPassLoop();
            const lay = Draft.Layout.of(.full);
            var extra_on = try Extra.init(t.allocator, &d, st, &lp, .{ .conv = 96, .rows = 4, .proj = 32, .state = 160 }, 0x3000_0000);
            defer extra_on.deinit(t.allocator);
            try t.expect(extra_on.spare == null and extra_on.log != null);

            var convs: [wt.linear_n + 12]cuda.DeviceBuffer = undefined;
            var states: [wt.linear_n + 12]cuda.DeviceBuffer = undefined;
            for (&convs, 0..) |*b, i| b.* = .{ .d = &d, .ptr = 0x5000_0000 + i * 0x1000, .len = lay.conv, .borrowed = true };
            for (&states, 0..) |*b, i| b.* = .{ .d = &d, .ptr = 0x6000_0000 + i * 0x10000, .len = lay.state, .borrowed = true };
            var seq: prompt.Seq = undefined;
            seq.conv = &convs;
            seq.state = &states;
            seq.tail = .{ .d = &d, .ptr = 0x7000_0000, .len = 64, .borrowed = true };

            const MockLayer = struct { linear: bool };
            var layers: [wt.layers_n]MockLayer = undefined;
            for (&layers, 0..) |*l, i| l.linear = wt.linearLayer(i);
            var engine = struct { layers: []const MockLayer, n_layers: usize, batch_k: K2, stream: *const cuda.Stream }{ .layers = &layers, .n_layers = wt.layers_n, .batch_k = k2, .stream = &st };
            const o = .{ .e = &engine };

            var dr: Draft = .{ .gen = 1, .gpa = t.allocator, .cap = 0, .rows_cap = 8, .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = .{ .d = &d, .ptr = 0x2000_0000, .len = lay.saved, .borrowed = true }, .log = .{ .d = &d, .ptr = 0x3000_0000, .len = Draft.logBytes(), .borrowed = true }, .loop = extra_on, .host = &.{}, .layout = lay, .open = true, .rows = 8 };
            defer dr.loop = null;

            Mock.roll_jobs = 0;
            try roll.lateRoll(o, &seq, &dr, 3);
            try t.expectEqual(@as(usize, wt.linear_n + 1 + 12), Mock.roll_jobs);
            for (Mock.roll_strides[0..wt.linear_n]) |s| try t.expectEqual(@as(c_longlong, @intCast(gdn.conv_dim)), s);
            try t.expectEqual(@as(c_longlong, @intCast(wt.wide)), Mock.roll_strides[wt.linear_n]);
            for (Mock.roll_strides[wt.linear_n + 1 .. wt.linear_n + 1 + 12]) |s| try t.expectEqual(@as(c_longlong, @intCast(gdn.conv_dim)), s);

            // Control: unlogged draft uses full proj_width stride.
            dr.log = null;
            Mock.roll_jobs = 0;
            try roll.lateRoll(o, &seq, &dr, 3);
            for (Mock.roll_strides[0..wt.linear_n]) |s| try t.expectEqual(@as(c_longlong, @intCast(gdn.proj_width)), s);
            for (Mock.roll_strides[wt.linear_n + 1 .. wt.linear_n + 1 + 12]) |s| try t.expectEqual(@as(c_longlong, @intCast(gdn.proj_width)), s);
        }

        test "ReplaySSM: pointer stability across settle, partial accept, wrap, drain and loop adapters (vs spare-swap control when unlogged)" {
            const geo: la.Geometry = .{};
            if (wt.layers_n != geo.layers) return error.SkipZigTest;
            const d = Mock.driver();
            const st: cuda.Stream = .{ .d = &d, .handle = null };
            const lp = twoPassLoop();
            const lay = Draft.Layout.of(.full);

            var extra_on = try Extra.init(t.allocator, &d, st, &lp, .{ .conv = 96, .rows = 4, .proj = 32, .state = 160 }, 0x3000_0000);
            defer extra_on.deinit(t.allocator);
            var states: [wt.linear_n + 12]cuda.DeviceBuffer = undefined;
            var orig: [wt.linear_n + 12]u64 = undefined;
            for (&states, &orig, 0..) |*b, *o, i| {
                o.* = 0x6000_0000 + i * 0x10000;
                b.* = .{ .d = &d, .ptr = o.*, .len = lay.state, .borrowed = true };
            }
            var seq: prompt.Seq = undefined;
            seq.state = &states;

            var dr: Draft = .{ .gen = 1, .gpa = t.allocator, .cap = 0, .rows_cap = 8, .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = .{ .d = &d, .ptr = 0x2000_0000, .len = lay.saved, .borrowed = true }, .log = .{ .d = &d, .ptr = 0x3000_0000, .len = Draft.logBytes(), .borrowed = true }, .loop = extra_on, .host = &.{}, .layout = lay };
            defer dr.loop = null;

            for ([_]usize{ 8, 9, 8, 1 }) |rows| {
                dr.open = true;
                dr.rows = rows;
                dr.settle(&seq);
                for (states, orig) |b, o| try t.expectEqual(o, b.ptr);
                for (0..extra_on.slots.len) |j| try t.expectEqual(@as(u64, 0), extra_on.keepOf(j).state_out);
            }
            try t.expectEqual(@as(u32, 0), dr.pending);
            try t.expectEqual(@as(u32, 0), dr.log_first);

            // Control: unlogged draft + loop adapter DOES swap every base and extra seq.state pointer on settle.
            var extra_off = try Extra.init(t.allocator, &d, st, &lp, .{ .conv = 96, .rows = 4, .proj = 32, .state = 160 }, 0);
            defer extra_off.deinit(t.allocator);
            try t.expect(extra_off.spare != null and extra_off.log == null);
            var spares: [wt.linear_n]cuda.DeviceBuffer = undefined;
            for (&spares, 0..) |*b, i| b.* = .{ .d = &d, .ptr = 0x9000_0000 + i * 0x10000, .len = lay.state, .borrowed = true };
            var dr_off: Draft = .{ .gen = 2, .gpa = t.allocator, .cap = 0, .rows_cap = 8, .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = .{ .d = &d, .ptr = 0x2000_0000, .len = lay.saved, .borrowed = true }, .spare = spares, .log = null, .loop = extra_off, .host = &.{}, .layout = lay, .open = true, .rows = 8 };
            defer dr_off.loop = null;
            dr_off.settle(&seq);
            for (states[0..wt.linear_n], orig[0..wt.linear_n]) |b, o| try t.expect(b.ptr != o);
            for (states[wt.linear_n..], orig[wt.linear_n..]) |b, o| try t.expect(b.ptr != o);
        }

        test "ReplaySSM (late_on): skips spare state allocations and settle keeps sequence state pointers stable" {
            const prev = Draft.late_on;
            defer Draft.late_on = prev;
            Draft.late_on = false;
            const off_bytes = Draft.bytes(0, 1, 8, .full);
            const off_parts = Draft.partsBytes(1, 8, .full);
            const off_verify = Draft.verifyOnlyBytes(.full);
            Draft.late_on = true;
            const on_bytes = Draft.bytes(0, 1, 8, .full);
            const on_parts = Draft.partsBytes(1, 8, .full);
            const on_verify = Draft.verifyOnlyBytes(.full);
            const l: Draft.Layout = .of(.full);
            try t.expectEqual(off_bytes - wt.linear_n * l.state + Draft.logBytes(), on_bytes);
            try t.expectEqual(off_verify - wt.linear_n * l.state + Draft.logBytes(), on_verify);
            try t.expect(on_parts < off_parts);
            var drv: cuda.Driver = undefined;
            var states: [wt.linear_n]cuda.DeviceBuffer = undefined;
            for (&states, 0..) |*s, i| s.* = .{ .d = &drv, .ptr = 0x1000_0000 + i * 0x10000, .len = l.state, .borrowed = true };
            var seq: prompt.Seq = undefined;
            seq.state = &states;
            var d: Draft = .{ .gen = 1, .gpa = t.allocator, .cap = 0, .rows_cap = 8, .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .streams = undefined, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = .{ .d = &drv, .ptr = 0x2000_0000, .len = l.saved, .borrowed = true }, .log = .{ .d = &drv, .ptr = 0x3000_0000, .len = Draft.logBytes(), .borrowed = true }, .host = &.{}, .layout = l, .open = true, .rows = 8 };
            d.point();
            for (&d.keep.layers, 0..) |lk, layer| if (wt.linearLayer(layer)) try t.expectEqual(@as(u64, 0), lk.state_out);
            d.settle(&seq);
            try t.expect(!d.open);
            try t.expectEqual(@as(u32, 8), d.pending);
            try t.expectEqual(@as(u64, 0x1000_0000), seq.state[0].ptr);
            d.settle(&seq); // idempotent
            try t.expectEqual(@as(u32, 8), d.pending);
            d.open = true;
            d.rows = 1;
            d.settle(&seq); // 1-row window drains pending rows in place
            try t.expectEqual(@as(u32, 0), d.pending);
            try t.expectEqual(@as(u32, 0), d.log_first);
        }
    };
}
