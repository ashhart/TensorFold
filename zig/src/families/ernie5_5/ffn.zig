//! One feed-forward pass over a prompt chunk or the concatenated rows of verify windows.
const Model = @import("model.zig").Model;
const forward = @import("forward.zig");
const hca_local = @import("hca_local.zig");
const moe_local = @import("moe_local.zig");
const Plan = @import("hca_rows.zig").Plan;
const L2pf = @import("l2pf.zig").L2pf;

pub fn run(m: *const Model, k: forward.Kernels, li: usize, n: usize, local: ?Plan, ahead: ?*const L2pf) !void {
    const c = &m.w.config;
    const s = m.s;
    switch (m.w.layers[li].ffn) {
        .dense => |*f| if (!m.split) {
            try forward.denseFfn(k, s, c, f, m.fb, m.h, m.x, n);
        } else if (local) |p| {
            const peer = m.peer.?;
            try moe_local.dense(k, s, c, f, m.fr[peer.rank], m.sb, m.h, m.x, p);
            try hca_local.gather(peer.comm, s.handle, m.x, p);
        } else {
            for (m.fr, 0..) |r, i| if (m.mine(i)) try forward.denseRank(k, s, c, f, r, m.sb, m.h, i, n);
            if (ahead) |p| try p.fork(s, li, .c);
            try m.gather(m.sb.halves, n * @as(usize, c.hidden));
            try forward.addRanks(k, s, c, m.sb, m.x, n);
        },
        .moe => |*f| {
            const x = m.moeKernels();
            if (!m.split) return forward.moeFfn(k, x, s, c, f, m.mb, m.h, m.x, n);
            try forward.moeShared(k, x, s, c, f, m.mb, m.h, n);
            if (local) |p| {
                const peer = m.peer.?;
                const wire: moe_local.Wire = .{ .rank = peer.rank, .world = peer.comm.world(), .rows = p.slot, .total = n, .latent = c.moe.latent };
                try moe_local.parts(x, s, c, f, m.mb, wire);
                try moe_local.trade(peer.comm, s.handle, m.mb.halves, wire);
                try moe_local.finish(k, x, s, c, f, m.mb, m.h, m.x, p);
                return hca_local.gather(peer.comm, s.handle, m.x, p);
            }
            for (0..2) |i| if (m.mine(i)) try forward.moeRank(k, x, s, c, f, m.mb, i, n);
            if (ahead) |p| try p.fork(s, li, .c);
            try m.gather(m.mb.halves, n * @as(usize, c.moe.latent));
            try forward.moeBack(k, s, c, f, m.mb, n);
            for (0..2) |i| if (m.mine(i)) try forward.moeSharedRank(k, s, c, f, m.mb, m.h, i, n);
            try m.gather(m.mb.shalves, n * @as(usize, c.hidden));
            try forward.moeFinish(k, x, s, c, m.mb, m.x, n);
        },
    }
}
