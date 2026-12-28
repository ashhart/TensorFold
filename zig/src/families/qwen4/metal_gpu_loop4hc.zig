//! Loop4HC Metal dispatch wrappers extracted from metal_gpu.zig's Gpu.
const Loop4Hc = @import("metal_loop4hc.zig");

pub fn workspaceEntry(g: anytype, w: anytype, p_idx: usize, base: anytype, prevs: anytype, tilde: anytype, cat: anytype, base_rms: anytype, mid: anytype, out: anytype) !void {
    const G = @TypeOf(g.*);
    const V = Loop4Hc.Kernels(G.Metal).View;
    const k = if (g.loop4hc) |*v| v else return error.Qwen4Loop4HcMissing;
    if (prevs.len == 0 or prevs.len > 3) return error.Qwen4Loop4HcShape;
    var pv: [3]V = undefined;
    for (prevs, 0..) |t, i| pv[i] = try G.view(V, t);
    try k.encodeWorkspaceEntry(try g.encoder(), w.adapter, base.rows, w.buffer, w.layout, p_idx, try G.view(V, base), pv[0..prevs.len], .{ .tilde = try G.view(V, tilde), .cat = try G.view(V, cat), .base_rms = try G.view(V, base_rms), .mid = try G.view(V, mid) }, try G.view(V, out));
}

pub fn crossPassMixer(g: anytype, w: anytype, mixer_idx: usize, p_idx: usize, base: anytype, prevs: anytype, tilde: anytype, cat: anytype, base_rms: anytype, mid: anytype, out: anytype) !void {
    const G = @TypeOf(g.*);
    const V = Loop4Hc.Kernels(G.Metal).View;
    const k = if (g.loop4hc) |*v| v else return error.Qwen4Loop4HcMissing;
    if (prevs.len == 0 or prevs.len > 3) return error.Qwen4Loop4HcShape;
    var pv: [3]V = undefined;
    for (prevs, 0..) |t, i| pv[i] = try G.view(V, t);
    try k.encodeCrossPassMixer(try g.encoder(), w.adapter, base.rows, w.buffer, w.layout, mixer_idx, p_idx, try G.view(V, base), pv[0..prevs.len], .{ .tilde = try G.view(V, tilde), .cat = try G.view(V, cat), .base_rms = try G.view(V, base_rms), .mid = try G.view(V, mid) }, try G.view(V, out));
}

pub fn cdHidden(g: anytype, final_s: anytype, ref_s: anytype, omega: f32, eps: f32, out: anytype) !void {
    const G = @TypeOf(g.*);
    const V = Loop4Hc.Kernels(G.Metal).View;
    const k = if (g.loop4hc) |*v| v else return error.Qwen4Loop4HcMissing;
    try k.encodeCdHidden(try g.encoder(), final_s.rows, g.c.streams, g.c.hidden, omega, eps, try G.view(V, final_s), try G.view(V, ref_s), try G.view(V, out));
}
