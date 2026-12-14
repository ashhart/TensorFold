//! Metal GPU dispatch for Loop4-HC passes: the workspace entry (`mixer` null) or one cross-pass mixer.
fn view(comptime V: type, t: anytype) !V {
    return .{ .buffer = t.buffer, .offset = t.offset, .len = try t.bytes() };
}

/// One Loop4-HC pass over `base` and up to three earlier exits `prevs`, into `out`.
pub fn pass(comptime V: type, g: anytype, w: anytype, mixer: ?usize, p_idx: usize, base: anytype, prevs: anytype, tilde: anytype, cat: anytype, base_rms: anytype, mid: anytype, out: anytype) !void {
    const k = if (g.loop4hc) |*v| v else return error.Qwen4Loop4HcMissing;
    if (prevs.len == 0 or prevs.len > 3) return error.Qwen4Loop4HcShape;
    var pv: [3]V = undefined;
    for (prevs, 0..) |t, i| pv[i] = try view(V, t);
    const e = try g.encoder();
    const b = try view(V, base);
    const o = try view(V, out);
    if (mixer) |m| return k.encodeCrossPassMixer(e, w.adapter, base.rows, w.buffer, w.layout, m, p_idx, b, pv[0..prevs.len], .{ .tilde = try view(V, tilde), .cat = try view(V, cat), .base_rms = try view(V, base_rms), .mid = try view(V, mid) }, o);
    return k.encodeWorkspaceEntry(e, w.adapter, base.rows, w.buffer, w.layout, p_idx, b, pv[0..prevs.len], .{ .tilde = try view(V, tilde), .cat = try view(V, cat), .base_rms = try view(V, base_rms), .mid = try view(V, mid) }, o);
}
