const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! --loop-adapter graphs and pending rows: the keys' extra values, the slots' logs and the switches' rule.
        const std = @import("std");
        const cuda = @import("cuda");
        const parts = @import("cuda_batch_state.zig").NS(S);
        const st = @import("cuda_loop_state.zig");
        const la = @import("loop_adapter.zig");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const window_graph = @import("cuda_window_graph.zig").NS(S);
        const lg = @import("cuda_loop_graphs.zig").NS(S);
        const Extra = @import("cuda_loop_draft.zig").NS(S).Extra;

        test "loop graphs: every extra Flash Next visit uses its original absolute state slot" {
            const g: la.Geometry = .{};
            if (wt.layers_n != g.layers) return error.SkipZigTest;
            for ([_]la.Config{ .{}, .{ .core_start = 8, .core_end = 24, .t_max = 3 } }) |cfg| {
                var loop: st.Loop = undefined;
                loop.lin_n = 0;
                loop.att_n = 0;
                loop.li0 = wt.linearIndex(cfg.core_start);
                loop.ai0 = wt.attnIndex(cfg.core_start + 3);
                for (cfg.core_start..cfg.core_end) |l| {
                    if (g.isAttn(l)) loop.att_n += 1 else loop.lin_n += 1;
                }
                for (1..la.max_passes + 1) |passes| {
                    const steps = try la.schedule(std.testing.allocator, cfg, g.layers, passes);
                    defer std.testing.allocator.free(steps);
                    var next_linear = wt.linear_n;
                    var next_attn = wt.attn_n;
                    for (steps) |step| {
                        if (step.pass == 0) continue;
                        const layer = step.layer;
                        if (g.isAttn(layer)) {
                            const actual = loop.attnOffset(wt.attn_n, step.pass) + wt.attnIndex(layer);
                            try std.testing.expectEqual(next_attn, actual);
                            next_attn += 1;
                        } else {
                            const actual = loop.linearOffset(wt.linear_n, step.pass) + wt.linearIndex(layer);
                            try std.testing.expectEqual(next_linear, actual);
                            next_linear += 1;
                        }
                    }
                    const slots = la.extraSlots(cfg, g, passes);
                    try std.testing.expectEqual(wt.linear_n + slots.linear, next_linear);
                    try std.testing.expectEqual(wt.attn_n + slots.attn, next_attn);
                }
            }
        }

        test "loop graphs: extend keeps a key's own fields, moves its slot off the stock one and is a function of its inputs" {
            const k: window_graph.RollbackKey = .{ .keep = 3, .shape = 0x1234, .moving = 0x5678 };
            const a = lg.extend(k, 7);
            try std.testing.expectEqual(k.keep, a.keep);
            try std.testing.expect(a.shape != k.shape);
            try std.testing.expect(a.moving != k.moving);
            try std.testing.expect(std.meta.eql(a, lg.extend(k, 7)));
            // other adapter values: same slot (held graph updated in place), another key (no stale replay)
            const b = lg.extend(k, 8);
            try std.testing.expect(std.meta.eql(window_graph.slotOf(a), window_graph.slotOf(b)));
            try std.testing.expect(!std.meta.eql(a, b));
        }

        test "loop graphs: an extra pass's swapped spare, saved rows or log moves the digest; the same Keep digests the same" {
            var extra: [1]parts.Keep = .{.{}};
            extra[0].layers[16] = .{ .proj = 0x1000, .hist = 0x2000, .state_out = 0x3000 };
            const kp: parts.Keep = .{ .loop = &extra };
            const before = digestOf(&kp);
            try std.testing.expectEqual(before, digestOf(&kp));
            inline for (.{ "state_out", "hist", "proj", "log" }) |f| {
                const was = @field(extra[0].layers[16], f);
                @field(extra[0].layers[16], f) = 0x9000;
                try std.testing.expect(digestOf(&kp) != before);
                @field(extra[0].layers[16], f) = was;
            }
            try std.testing.expectEqual(before, digestOf(&kp));
            // no Keep (a pass without rollback) and a Keep with no extra pass differ from it and from each other
            try std.testing.expect(digestOf(null) != before);
            const plain: parts.Keep = .{};
            try std.testing.expect(digestOf(&plain) != digestOf(null));
        }

        fn digestOf(kp: ?*const parts.Keep) u64 {
            var d: lg.Digest = .{};
            d.keep(kp);
            return d.final();
        }

        test "loop graphs: the adapter's scratch grown (new pointers or rows) moves the digest" {
            var l: st.Loop = undefined;
            l.scratch = .{};
            const empty = scratchOf(&l);
            l.scratch.rows = 64;
            l.scratch.anchor = .{ .d = undefined, .ptr = 0x10000, .len = 64, .borrowed = true };
            l.scratch.sh_out16 = .{ .d = undefined, .ptr = 0x20000, .len = 64, .borrowed = true };
            const small = scratchOf(&l);
            try std.testing.expect(small != empty);
            try std.testing.expectEqual(small, scratchOf(&l));
            l.scratch.sh_out16.?.ptr = 0x30000;
            try std.testing.expect(scratchOf(&l) != small);
            l.scratch.sh_out16.?.ptr = 0x20000;
            l.scratch.rows = 128;
            try std.testing.expect(scratchOf(&l) != small);
        }

        fn scratchOf(l: *const st.Loop) u64 {
            var d: lg.Digest = .{};
            d.scratch(l);
            return d.final();
        }

        test "loop graphs: m0 buffer invalidates captures and off preserves the key" {
            var l: st.Loop = undefined;
            l.scratch = .{};
            const off = scratchOf(&l);
            l.scratch.m0_on = true;
            try std.testing.expectEqual(off, scratchOf(&l));
            l.scratch.m0 = .{ .d = undefined, .ptr = 0x10000, .len = 64, .borrowed = true };
            const first = scratchOf(&l);
            try std.testing.expect(first != off);
            l.scratch.m0.?.ptr = 0x20000;
            try std.testing.expect(scratchOf(&l) != first);
            l.scratch.m0 = null;
            try std.testing.expectEqual(off, scratchOf(&l));
        }

        test "loop graphs: pending rows serve on one GPU, at two passes or more only with TF_FLASHNEXT_LOOP_LATE" {
            try std.testing.expect(lg.lateFits(1, false, 2, false));
            try std.testing.expect(lg.lateFits(1, true, 1, false));
            try std.testing.expect(lg.lateFits(1, true, 2, true));
            try std.testing.expect(lg.lateFits(1, true, 3, true));
            try std.testing.expect(!lg.lateFits(1, true, 2, false));
            try std.testing.expect(!lg.lateFits(2, false, 1, true));
            try std.testing.expect(!lg.lateFits(2, true, 2, true));
        }

        /// A driver whose device pointers are host memory (allocations only, and memsets).
        const Host = struct {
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
            fn live() usize {
                var n: usize = 0;
                for (blocks) |x| n += @intFromBool(x != null);
                return n;
            }
            fn driver() cuda.Driver {
                var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
                d.api.cuMemAlloc_v2 = alloc;
                d.api.cuMemFree_v2 = free;
                d.api.cuMemsetD8Async = memset;
                return d;
            }
        };

        /// The adapter's two-pass geometry (cuda_loop.zig attach) on a Loop holding only what Extra.init reads.
        fn twoPass() st.Loop {
            const cfg: la.Config = .{};
            const geo: la.Geometry = .{};
            var l: st.Loop = undefined;
            l.cfg = cfg;
            l.passes = 2;
            const ex = la.extraSlots(cfg, geo, 2);
            l.slots = .{ .linear = ex.linear, .attn = ex.attn };
            l.lin_n = 0;
            l.att_n = 0;
            var first_li: ?usize = null;
            for (cfg.core_start..cfg.core_end) |layer| {
                if (geo.isAttn(layer)) {
                    l.att_n += 1;
                } else {
                    if (first_li == null) first_li = wt.linearIndex(layer);
                    l.lin_n += 1;
                }
            }
            l.li0 = first_li.?;
            return l;
        }

        /// A small draft layout: Extra.init's sizes only.
        const layout = .{ .conv = 96, .rows = 4, .proj = 32, .state = 160 };

        test "loop late: each extra slot keeps its own log under the draft's control word, its bytes counted" {
            const d = Host.driver();
            var s: cuda.Stream = .{ .d = &d, .handle = null };
            _ = &s;
            const l = twoPass();
            const ctl: u64 = 0xC0FFEE00;
            var x = try Extra.init(std.testing.allocator, &d, s, &l, layout, ctl);
            defer x.deinit(std.testing.allocator);
            try std.testing.expectEqual(@as(usize, 12), x.slots.len);
            const base = x.log.?.ptr;
            for (0..x.slots.len) |j| {
                const lk = x.keepOf(j);
                try std.testing.expectEqual(base + j * Extra.logBytes(), lk.log);
                try std.testing.expectEqual(ctl, lk.log_ctl);
                try std.testing.expect(lk.state_out == 0 and lk.hist != 0 and lk.proj != 0);
            }
            try std.testing.expect(Extra.logBytes() >= parts.late_rows * parts.late_row_bytes and Extra.logBytes() % 256 == 0);
            try std.testing.expectEqual(Extra.bytes(&l, layout, false) - x.slots.len * layout.state + x.slots.len * Extra.logBytes(), Extra.bytes(&l, layout, true));
            try std.testing.expectEqual(@as(usize, 0), Extra.bytes(null, layout, true));
        }

        test "loop late: no control word, no logs (a partial keep's replay), and nothing leaks either way" {
            const d = Host.driver();
            const s: cuda.Stream = .{ .d = &d, .handle = null };
            const l = twoPass();
            const live = Host.live();
            {
                var x = try Extra.init(std.testing.allocator, &d, s, &l, layout, 0);
                defer x.deinit(std.testing.allocator);
                try std.testing.expect(x.log == null);
                for (0..x.slots.len) |j| {
                    try std.testing.expectEqual(@as(u64, 0), x.keepOf(j).log);
                    try std.testing.expectEqual(@as(u64, 0), x.keepOf(j).log_ctl);
                }
            }
            try std.testing.expectEqual(live, Host.live());
            {
                var x = try Extra.init(std.testing.allocator, &d, s, &l, layout, 0xC0FFEE00);
                x.deinit(std.testing.allocator);
            }
            try std.testing.expectEqual(live, Host.live());
        }

        test "loop graphs: one pass rejects invalid omega before touching an engine or adapter" {
            const attach = @import("cuda_loop.zig").NS(S).attach;
            var engine: @import("cuda_prompt.zig").NS(S).Engine = undefined;
            const serving: @import("cuda_loop.zig").NS(S).Serving = .{ .drafts = false, .tp = 1, .slide = false, .paging = false, .decode_graph = false, .pockets = false };
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |w| {
                try std.testing.expectError(error.BadLoopCdOmega, attach(&engine, "unused", 1, serving, w, null));
            }
            try std.testing.expectEqual(@as(?*@import("cuda_loop.zig").NS(S).Loop, null), try attach(&engine, "unused", 1, serving, 0, null));
        }
    };
}
