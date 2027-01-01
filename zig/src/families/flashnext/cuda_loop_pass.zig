const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Batched pass with --loop-adapter: looped order, each extra pass on own states, adapter steps.
        const std = @import("std");
        const cuda = @import("cuda");
        const la = @import("loop_adapter.zig");
        const st = @import("cuda_loop_state.zig");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const hc = @import("cuda_batch_hc.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const marks = @import("cuda_batch_marks.zig").NS(S);
        const batch_lanes = @import("cuda_batch_lanes.zig").NS(S);
        const loop_draft = @import("cuda_loop_draft.zig").NS(S);

        const Loop = st.Loop;
        const At = st.At;
        const wide = wt.wide;
        const dims = wt.dims;
        const streams = wt.streams;
        const eps = wt.eps;

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        fn cdiv(a: usize, b: usize) usize {
            return (a + b - 1) / b;
        }

        const stack_lane_cap = 16;

        /// Stack-backed per-pass lane scratch: zero heap allocations up to 16 concurrent lanes, spills cleanly past.
        pub fn LaneScratch(comptime T: type) type {
            return struct {
                stack: [stack_lane_cap]T = undefined,
                heap: ?[]T = null,

                pub fn acquire(s: *@This(), gpa: std.mem.Allocator, len: usize) ![]T {
                    if (len <= stack_lane_cap) return s.stack[0..len];
                    const buf = try gpa.alloc(T, len);
                    s.heap = buf;
                    return buf;
                }

                pub fn deinit(s: *@This(), gpa: std.mem.Allocator) void {
                    if (s.heap) |buf| gpa.free(buf);
                    s.heap = null;
                }
            };
        }

        /// Every layer of the looped order and adapter steps between them; stock per-layer body otherwise.
        pub fn layers(self: anytype, lp: *Loop, ids: []const u32, gather: anytype, thread: *?std.Thread) !void {
            const s = self.s;
            const n = self.rows;
            // what only a stock pass keeps: training's kept layers, in-pass marks, MoE adds, ranks
            if (self.hooks.moe_add != null or self.m.collective != null or marks.inPass(self)) return error.LoopAdapterUnsupportedPass;
            // a drafted window's rollback alone: pass 0 keeps in the window's Keep, each extra pass in its Keep.loop
            if (self.hooks.keep) |kp| if (!batch_lanes.rollbackOnly(kp)) return error.LoopAdapterUnsupportedPass;
            for (self.lanes) |l| if (l.keep) |kp| if (!batch_lanes.rollbackOnly(kp)) return error.LoopAdapterUnsupportedPass;
            try ready(lp, s.cap);
            const base_seq = self.seq;
            const base_lanes = self.lanes;
            const Lane = std.meta.Child(@TypeOf(self.lanes));
            var lane_scratch: LaneScratch(Lane) = .{};
            defer lane_scratch.deinit(self.gpa);
            const lanes_buf = try lane_scratch.acquire(self.gpa, base_lanes.len);
            defer {
                self.seq = base_seq;
                self.lanes = base_lanes;
                self.lora = null;
            }
            var on_pass: usize = 0;
            for (lp.steps) |step| {
                const layer: usize = step.layer;
                const lw = &self.m.layers[layer];
                const keep: parts.LayerKeep = if (self.hooks.keep) |kp| (try loop_draft.passKeep(kp, step.pass)).layers[layer] else .{};
                if (layer == wt.ple_layer) {
                    if (thread.*) |th| th.join();
                    thread.* = null;
                    if (gather.failed) |err| return err;
                    if (!self.staged) {
                        try self.upload(s.ple_emb, std.mem.sliceAsBytes(gather.emb));
                        try self.upload(s.ple_xs, std.mem.sliceAsBytes(gather.xs));
                        if (!self.prepared) try s.uploaded();
                    }
                    if (self.pending != null) try self.writeback(0, n);
                    try self.pleBlock(lw, ids);
                }
                if (step.pass != on_pass) {
                    on_pass = step.pass;
                    self.seq = try view(lp, base_seq, on_pass);
                    for (base_lanes, lanes_buf) |l, *o| {
                        o.* = l;
                        o.seq = try view(lp, l.seq, on_pass);
                        o.keep = if (l.keep) |kp| try loop_draft.passKeep(kp, on_pass) else null;
                    }
                    self.lanes = if (on_pass == 0) base_lanes else lanes_buf;
                }
                if (step.materialize()) try self.writeback(0, n);
                if (step.save_anchor) try self.copy(st.Scratch.ptr(lp.scratch.anchor), s.h, n * wide * 2);
                if (step.save_mprev) try self.copy(st.Scratch.ptr(lp.scratch.m_prev), s.h, n * wide * 2);
                if (step.save_m0) try self.copy(st.Scratch.ptr(lp.scratch.m0), s.h, n * wide * 2);
                if (step.entry) try entry(self, lp, step.pass, n);
                if (step.mixer) try mixer(self, lp, step.pass, step.core_step.?, n);
                if (step.loop_cd) try loopCd(self, lp, n);
                self.lora = if (anyLora(lp, step.pass, layer)) .{ .loop = lp, .pass = step.pass, .layer = layer } else null;
                // stock body from here (cuda_batch.zig chunk), zero slice off: LoRA adds into part slice 0
                if (hc.fuses(self, lw.attn_hc, n, keep.attn_hc)) {
                    try hc.writebackNorm(self, lw.attn_hc, 0, n);
                    try hc.readoutNative(self, lw.attn_hc, 0, n);
                } else {
                    try self.writeback(0, n);
                    try self.readoutKeep(lw.attn_hc, 0, n, keep.attn_hc);
                }
                if (lw.linear) {
                    try self.gdnBlock(lw, layer, wt.linearIndex(layer), keep);
                } else {
                    try self.attnBlockKeep(lw, wt.attnIndex(layer), keep);
                }
                const rs = n * dims;
                if (hc.fuses(self, lw.mlp_hc, n, keep.mlp_hc)) {
                    try self.tri.hcWritebackNorm(s.h, s.h, s.pss, s.part, s.inj, s.dummy, s.dummy, lw.mlp_hc.scale.ptr, s.norm, eps, rs, n, dims, streams, 4, 1, 1, self.out_slices);
                    try hc.readoutNative(self, lw.mlp_hc, 0, n);
                } else {
                    try self.tri.hcWriteback(s.h, s.h, s.pss, s.part, "*fp32", s.inj, s.dummy, "*bf16", s.dummy, "*bf16", rs, n, dims, streams, 4, 1, 1, self.out_slices);
                    try self.readoutKeep(lw.mlp_hc, 0, n, keep.mlp_hc);
                }
                try self.moeBlockKeep(lw, keep);
                if (self.lora) |at| try shared(self, at, lw);
                try self.moeAdds(layer, keep);
                self.pending = layer;
            }
        }

        /// Adapter scratch for `cap` rows before a graph key reads it (no allocation inside a capture).
        pub fn ready(lp: *Loop, cap: usize) !void {
            try lp.scratch.ensure(lp.driver, cap, if (sharedWidth(lp)) |w| w else 32);
        }

        fn sharedWidth(lp: *const Loop) ?usize {
            for (lp.shared) |x| if (x) |sh| return sh.width;
            return null;
        }

        fn anyLora(lp: *const Loop, pass: usize, layer: usize) bool {
            for (0..la.Target.count) |ti| if (lp.lora(pass, layer, @fromBackingInt(@intCast(ti))) != null) return true;
            return false;
        }

        /// Pass `pass` view of a sequence: core layer li uses that pass slices (pass 0: sequence as is).
        fn view(lp: *const Loop, base: anytype, pass: usize) !@TypeOf(base) {
            if (pass == 0) return base;
            if (base.conv.len < wt.linear_n + lp.slots.linear or base.kc.len < wt.attn_n + lp.slots.attn) return error.LoopAdapterSequenceWithoutSlots;
            var v = base;
            const lo = lp.linearOffset(wt.linear_n, pass);
            const ao = lp.attnOffset(wt.attn_n, pass);
            const ln = lp.li0 + lp.lin_n;
            const an = lp.ai0 + lp.att_n;
            v.conv = base.conv[lo..][0..ln];
            v.state = base.state[lo..][0..ln];
            v.kc = base.kc[ao..][0..an];
            v.vc = base.vc[ao..][0..an];
            v.ikc = base.ikc[ao..][0..an];
            v.pooled = base.pooled[ao..][0..an];
            return v;
        }

        // ---- the adapter's own steps ----

        fn launch(self: anytype, f: cuda.Function, grid: cuda.launch.Dim3, a: *cuda.Args) !void {
            try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = 256 } }, self.stream, a);
        }

        /// fp32 out[r, off + c] = gRMS(x)[r, c] * w[c] per stream, and the streams' RMS into `rms` (0: none).
        fn rms(self: anytype, lp: *const Loop, x: u64, w: u64, out: u64, off: usize, rms_out: u64, n: usize) !void {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(@as(c_longlong, wide));
            a.add(w);
            a.add(out);
            a.add(@as(c_longlong, 2 * wide));
            a.add(cint(off));
            a.add(rms_out);
            a.add(cint(dims));
            a.add(@as(f32, la.rms_eps));
            try launch(self, lp.f.rms, .{ .x = @intCast(n), .y = streams }, &a);
        }

        /// t = x A^T (fp32 x when `f32`), then out = t B^T stored (fp32, add 0) or added (fp32 add 1, or bf16 rounded).
        const Out = enum { f32_set, f32_add, bf16_add };

        fn lowRank(self: anytype, lp: *const Loop, x: u64, x_f32: bool, ldx: usize, in: usize, a_ptr: u64, b_ptr: u64, rank: usize, y: u64, ldy: usize, out: usize, kind: Out, n: usize) !void {
            const t = st.Scratch.ptr(lp.scratch.t);
            var d: cuda.Args = .{};
            d.add(x);
            d.add(@as(c_longlong, @intCast(ldx)));
            d.add(a_ptr);
            d.add(t);
            d.add(cint(in));
            try launch(self, if (x_f32) lp.f.down_f32 else lp.f.down_bf16, .{ .x = @intCast(n), .y = @intCast(rank) }, &d);
            var u: cuda.Args = .{};
            u.add(t);
            u.add(b_ptr);
            u.add(y);
            u.add(@as(c_longlong, @intCast(ldy)));
            u.add(cint(out));
            u.add(cint(rank));
            if (kind != .bf16_add) u.add(cint(@intFromBool(kind == .f32_add)));
            try launch(self, if (kind == .bf16_add) lp.f.up_bf16 else lp.f.up_f32, .{ .x = @intCast(n), .y = @intCast(cdiv(out, 256)) }, &u);
        }

        /// A LoRA on (pass, layer, t) over bf16 rows x into y's columns from `col` (bf16 or fp32 elements).
        fn lora(self: anytype, at: At, t: la.Target, x: u64, ldx: usize, y: u64, ldy: usize, col: usize, kind: Out) !void {
            const l = at.loop.lora(at.pass, at.layer, t) orelse return;
            const elem: usize = if (kind == .bf16_add) 2 else 4;
            try lowRank(self, at.loop, x, false, ldx, l.in, l.a.ptr, l.b.ptr, l.rank, y + col * elem, ldy, l.out, kind, self.rows);
        }

        fn entry(self: anytype, lp: *const Loop, pass: usize, n: usize) !void {
            const sc = &lp.scratch;
            const e = lp.entry(pass);
            const norm = st.Scratch.ptr(sc.norm);
            const anchor = st.Scratch.ptr(sc.anchor);
            const delta = st.Scratch.ptr(sc.delta);
            try rms(self, lp, st.Scratch.ptr(sc.m_prev), e.norm_s, norm, 0, 0, n);
            try rms(self, lp, anchor, e.norm_a, norm, wide, st.Scratch.ptr(sc.rms), n);
            try lowRank(self, lp, norm, true, 2 * wide, 2 * wide, e.a, e.b, e.rank, delta, wide, wide, .f32_set, n);
            var a: cuda.Args = .{};
            a.add(anchor);
            a.add(norm);
            a.add(st.Scratch.ptr(sc.rms));
            a.add(delta);
            a.add(e.gs.ptr);
            a.add(e.gm.ptr);
            a.add(self.s.h);
            a.add(cint(wide));
            a.add(cint(dims));
            try launch(self, lp.f.entry, .{ .x = @intCast(n), .y = wide / 256 }, &a);
        }

        fn mixer(self: anytype, lp: *const Loop, pass: usize, core_step: usize, n: usize) !void {
            const sc = &lp.scratch;
            const m = lp.mixer(pass, core_step);
            const norm = st.Scratch.ptr(sc.norm);
            const delta = st.Scratch.ptr(sc.delta);
            try rms(self, lp, st.Scratch.ptr(sc.m_prev), m.norm, norm, 0, 0, n);
            try lowRank(self, lp, norm, true, 2 * wide, wide, m.a, m.b, m.rank, delta, wide, wide, .f32_set, n);
            var a: cuda.Args = .{};
            a.add(self.s.h);
            a.add(delta);
            a.add(m.g.ptr);
            a.add(m.dk.ptr);
            a.add(cint(wide));
            try launch(self, lp.f.mixer, .{ .x = @intCast(n), .y = wide / 256 }, &a);
        }

        /// LoopCD-Hidden on coda streams: h + omega (h - ref), RMS-matched to h; ref is m_{T-2} or m_0.
        fn loopCd(self: anytype, lp: *const Loop, n: usize) !void {
            var a: cuda.Args = .{};
            a.add(self.s.h);
            a.add(st.Scratch.ptr(if (lp.cfg.cd_ref_first) lp.scratch.m0 else lp.scratch.m_prev));
            a.add(@as(f32, lp.cfg.cd_omega));
            a.add(cint(@intFromBool(lp.cfg.cd_rms_match)));
            a.add(cint(wide));
            a.add(@as(f32, la.rms_eps));
            try launch(self, lp.f.cd, .{ .x = @intCast(n), .y = 1 }, &a);
        }

        // ---- hooks the stock blocks call when the step has LoRAs ----

        /// A DeltaNet layer's fused projection [qkv | z | b | a] (bf16, raw) plus its LoRAs, from the normed rows.
        pub fn gdnProj(self: anytype, at: At, pw: usize) !void {
            const s = self.s;
            const qkv = la.targetDims(.gdn_qkv)[1];
            const z = la.targetDims(.gdn_z)[1];
            const b = la.targetDims(.gdn_b)[1];
            if (qkv + z + b + la.targetDims(.gdn_a)[1] != pw) return error.LoopAdapterHeads;
            try lora(self, at, .gdn_qkv, s.mixed, dims, s.proj, pw, 0, .bf16_add);
            try lora(self, at, .gdn_z, s.mixed, dims, s.proj, pw, qkv, .bf16_add);
            try lora(self, at, .gdn_b, s.mixed, dims, s.proj, pw, qkv + z, .bf16_add);
            try lora(self, at, .gdn_a, s.mixed, dims, s.proj, pw, qkv + z + b, .bf16_add);
        }

        /// An attention layer's projection [q|gate | k | v | indexer] (bf16) plus the q, k and v LoRAs.
        pub fn attnProj(self: anytype, at: At, pn: usize) !void {
            const s = self.s;
            const q = la.targetDims(.qsa_q)[1];
            const k = la.targetDims(.qsa_k)[1];
            try lora(self, at, .qsa_q, s.mixed, dims, s.proj, pn, 0, .bf16_add);
            try lora(self, at, .qsa_k, s.mixed, dims, s.proj, pn, q, .bf16_add);
            try lora(self, at, .qsa_v, s.mixed, dims, s.proj, pn, q + k, .bf16_add);
        }

        /// The out projection's LoRA (DeltaNet out_proj or attention o_proj) added once its K slices are one fp32 sum.
        pub fn outProj(self: anytype, at: At, x: u64, linear: bool) !void {
            const t: la.Target = if (linear) .gdn_out else .qsa_o;
            // the lane tile leaves out_sk slices, the prompt tile one fold: sum first so a cut equals 64 rows
            if (self.out_slices > 1) {
                try self.sumSlices(self.s.part, self.s.part, false, self.rows * dims, self.out_slices);
                self.out_slices = 1;
            }
            try lora(self, at, t, x, la.targetDims(t)[0], self.s.part, dims, 0, .f32_add);
        }

        /// The router's LoRA added into its fp32 logits [rows, experts + 1] before the top-k reads them.
        pub fn router(self: anytype, at: At) !void {
            try lora(self, at, .moe_gate, self.s.mixed, dims, self.s.router_l, wt.experts_n + 1, 0, .f32_add);
        }

        /// Shared expert recomputed with its LoRAs into the last expert slot (shared one), before read.
        fn shared(self: anytype, at: At, lw: anytype) !void {
            _ = lw;
            const sh = at.loop.shared[at.layer] orelse return;
            const s = self.s;
            const n = self.rows;
            const sc = &at.loop.scratch;
            const w = sh.width;
            const g = st.Scratch.ptr(sc.sh_g);
            const u = st.Scratch.ptr(sc.sh_u);
            const act = st.Scratch.ptr(sc.sh_act);
            const xs = st.Scratch.ptr(sc.sh_xs);
            const out = st.Scratch.ptr(sc.sh_out);
            _ = try self.lane(s.mixed, s.xsm, sh.gate, g, s.dummy, n, 1);
            _ = try self.lane(s.mixed, s.xsm, sh.up, u, s.dummy, n, 1);
            try lora(self, at, .sh_gate, s.mixed, dims, g, w, 0, .bf16_add);
            try lora(self, at, .sh_up, s.mixed, dims, u, w, 0, .bf16_add);
            var a: cuda.Args = .{};
            a.add(g);
            a.add(u);
            a.add(act);
            a.add(xs);
            a.add(cint(w));
            try launch(self, at.loop.f.swiglu, .{ .x = @intCast(n) }, &a);
            // one K slice: lane writes bf16 out (not part fp32 slices), widened to fp32 for LoRA and slot
            const out16 = st.Scratch.ptr(sc.sh_out16);
            if (try self.lane(act, xs, sh.down, out16, s.dummy, n, 1) != 1) return error.LoopAdapterSharedSlices;
            var wa: cuda.Args = .{};
            wa.add(out16);
            wa.add(out);
            wa.add(cint(dims));
            try launch(self, at.loop.f.widen, .{ .x = @intCast(n), .y = @intCast(cdiv(dims, 256)) }, &wa);
            try lora(self, at, .sh_down, act, w, out, dims, 0, .f32_add);
            // fp32 rows as pairs of 16-bit words into slot `slots - 1` of each row's [slots, dims]
            try self.copyCols(out, dims * 2, s.y + (s.slots - 1) * dims * 4, s.slots * dims * 2, dims * 2, n);
        }

        test "flashnext cuda loop pass: LaneScratch avoids heap allocations up to 16 lanes and spills cleanly" {
            const t = std.testing;
            var zero_alloc = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
            for ([_]usize{ 0, 1, 8, 16 }) |n| {
                var sc: LaneScratch(u64) = .{};
                defer sc.deinit(zero_alloc.allocator());
                const slice = try sc.acquire(zero_alloc.allocator(), n);
                try t.expectEqual(n, slice.len);
                for (slice, 0..) |*v, i| v.* = i + 1;
                if (n > 0) try t.expectEqual(@as(u64, n), slice[n - 1]);
            }
            try t.expectEqual(@as(usize, 0), zero_alloc.allocations);

            var fail_spill: LaneScratch(u64) = .{};
            defer fail_spill.deinit(zero_alloc.allocator());
            try t.expectError(error.OutOfMemory, fail_spill.acquire(zero_alloc.allocator(), 17));

            var tracked = t.FailingAllocator.init(t.allocator, .{});
            var spill: LaneScratch(u64) = .{};
            {
                defer spill.deinit(tracked.allocator());
                const slice = try spill.acquire(tracked.allocator(), 17);
                try t.expectEqual(@as(usize, 1), tracked.allocations);
                try t.expectEqual(@as(usize, 17), slice.len);
                for (slice, 0..) |*v, i| v.* = i * 3;
                try t.expectEqual(@as(u64, 48), slice[16]);
            }
            try t.expectEqual(@as(usize, 1), tracked.deallocations);
        }
    };
}
