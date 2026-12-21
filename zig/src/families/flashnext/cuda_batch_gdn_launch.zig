const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The batched pass's DeltaNet launches over a block of rows: fn_gdn_front, then fn_gdn_rows or its forms.
        const std = @import("std");
        const cuda = @import("cuda");
        const gdn = @import("cuda_gdn.zig").NS(S);
        const gdn_fused = @import("cuda_gdn_fused.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const Gdn = @import("cuda_batch_kernels.zig").NS(S).Gdn;
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        /// fn_gdn_front over `rows` projection rows after the conv window `conv`.
        pub fn front(self: anytype, g: *const Gdn, lw: anytype, proj: u64, conv: u64, rows: usize, gq: u64, gk: u64, gv: u64, ggb: u64) !void {
            var f: cuda.Args = .{};
            f.add(proj);
            f.add(conv);
            f.add(lw.cw.ptr);
            f.add(lw.a_log.ptr);
            f.add(lw.dt.ptr);
            f.add(gq);
            f.add(gk);
            f.add(gv);
            f.add(ggb);
            try cuda.launch.launch(g.front, .{ .pdl = self.k.pdl, .grid = .{ .x = @intCast(rows), .y = lw.heads.nk + lw.heads.nv }, .block = .{ .x = 256 } }, self.stream, &f);
        }

        /// fn_gdn_rows over `rows` rows from `state`, in place or (state_out) to fn_gdn_rows_to's; readouts into ys.
        pub fn chain(self: anytype, g: *const Gdn, h: Heads, gq: u64, gk: u64, gv: u64, ggb: u64, state: u64, state_out: u64, rows: usize, ys: u64) !void {
            var a: cuda.Args = .{};
            a.add(gq);
            a.add(gk);
            a.add(gv);
            a.add(ggb);
            a.add(state);
            const form = gdn.chainForm(rows, state_out, self.k.forms.gdn_chain_tpr);
            if (form == .chain_tpr) {
                // two threads a state row (fn_gdn_chain_tpr), fn_gdn_rows' bits; in place without a rollback copy
                a.add(if (state_out != 0) state_out else state);
                a.add(cint(rows));
                a.add(ys);
                return cuda.launch.launch(g.chain_tpr, .{ .pdl = self.k.pdl, .grid = .{ .x = h.nv }, .block = .{ .x = 256 }, .shared = parts.chain_tpr_smem }, self.stream, &a);
            }
            if (state_out != 0) a.add(state_out);
            a.add(cint(rows));
            a.add(ys);
            try cuda.launch.launch(if (form == .chain_to) g.chain_to else g.chain, .{ .pdl = self.k.pdl, .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, self.stream, &a);
        }

        /// Parallel-V bit-exact GDN prefill chain (`fn_gdn_chain_v8`, grid 32x8x1 = 256 blocks).
        pub fn vsplit(self: anytype, gq: u64, gk: u64, gv: u64, ggb: u64, state: u64, state_out: u64, rows: usize, ys: u64, cuts: [parts.max_marks]gdn_fused.Cut) !void {
            const vs_mod = @import("cuda_gdn_vsplit.zig");
            const vs = &self.k.gdn_vsplit.?;
            const dst_state: u64 = if (state_out != 0) state_out else state;
            const gr = vs_mod.grid();
            var a: cuda.Args = .{};
            a.add(gq);
            a.add(gk);
            a.add(gv);
            a.add(ggb);
            a.add(state);
            a.add(dst_state);
            a.add(cint(rows));
            a.add(ys);
            a.add(@as(c_int, @intCast(cuts[0].row)));
            a.add(cuts[0].state);
            a.add(@as(c_int, @intCast(cuts[1].row)));
            a.add(cuts[1].state);
            try cuda.launch.launch(vs.chain_v8, .{ .pdl = self.k.pdl, .grid = .{ .x = gr[0], .y = gr[1], .z = gr[2] }, .block = .{ .x = vs_mod.threads }, .shared = vs_mod.smem_bytes }, self.stream, &a);
        }

        /// Bytes per row needed in s.y to stage chunkwise WY W, U and G without extra VRAM.
        pub const wy_row_bytes: usize = 2 * gdn.value_dim * 4 + gdn.nv * 4;
        pub const wy_recur_smem: u32 = 3 * 32 * 132 * 4 + 2 * 32 * 36 * 4 + 32 * 4;

        /// True only when TF_FLASHNEXT_GDN_FAST_WY is opted in and all single-lane WY prompt preconditions hold.
        pub fn useFastWy(opt_in: bool, lone: bool, rows: usize, in_pass_marks: bool, log_off: bool, full_nv: bool, has_kernels: bool, scratch_bytes: usize) bool {
            const need = std.math.mul(usize, rows, wy_row_bytes) catch return false;
            return opt_in and lone and rows >= 64 and !in_pass_marks and log_off and full_nv and has_kernels and scratch_bytes >= need;
        }

        /// Opt-in lossy TF32/logf/expf chunkwise WY GDN recurrence (TF_FLASHNEXT_GDN_FAST_WY=1), reusing s.y.
        pub fn wy(self: anytype, g: *const Gdn, lw: anytype, li: usize, state_out: u64, n: usize) !void {
            const s = self.s;
            const h = lw.heads;
            try front(self, g, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, s.gk, s.gv, s.ggb);
            const w_buf = s.y;
            const u_buf = w_buf + n * gdn.value_dim * 4;
            const g_buf = u_buf + n * gdn.value_dim * 4;
            var pa: cuda.Args = .{};
            for ([_]u64{ s.gk, s.gv, s.ggb }) |v| pa.add(v);
            pa.add(cint(n));
            for ([_]u64{ w_buf, u_buf, g_buf }) |v| pa.add(v);
            try cuda.launch.launch(self.k.gdn_wy_prep.?, .{ .grid = .{ .x = @intCast((n + 31) / 32), .y = h.nv }, .block = .{ .x = 256 } }, self.stream, &pa);
            var ra: cuda.Args = .{};
            const st = self.seq.state[li].ptr;
            for ([_]u64{ s.gq, s.gk, w_buf, u_buf, g_buf, st, if (state_out != 0) state_out else st }) |v| ra.add(v);
            ra.add(cint(n));
            ra.add(s.ys);
            try cuda.launch.launch(self.k.gdn_wy_recur.?, .{ .grid = .{ .x = h.nv, .y = 4 }, .block = .{ .x = 256 }, .shared = wy_recur_smem }, self.stream, &ra);
        }

        /// High-occupancy 128-block exact prompt GDN recurrence (used when TF_FLASHNEXT_GDN_FUSED=0).
        pub fn rowsPrompt(self: anytype, g: *const Gdn, lw: anytype, li: usize, state_out: u64, n: usize) !void {
            const s = self.s;
            const h = lw.heads;
            try front(self, g, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, s.gk, s.gv, s.ggb);
            var a: cuda.Args = .{};
            const st = self.seq.state[li].ptr;
            for ([_]u64{ s.gq, s.gk, s.gv, s.ggb, st, if (state_out != 0) state_out else st }) |v| a.add(v);
            a.add(cint(n));
            a.add(s.ys);
            try cuda.launch.launch(self.k.gdn_prompt.?, .{ .grid = .{ .x = h.nv, .y = 4 }, .block = .{ .x = 512 } }, self.stream, &a);
        }
    };
}
