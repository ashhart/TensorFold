const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The batched pass's DeltaNet launches over a block of rows: fn_gdn_front, then fn_gdn_rows or its forms.
        const cuda = @import("cuda");
        const gdn = @import("cuda_gdn.zig").NS(S);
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
    };
}
