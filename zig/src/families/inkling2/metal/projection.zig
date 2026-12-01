//! Opt-in one-row projection dispatch; all fallback routing belongs to main's attention projector.
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const plan = @import("../decode_projection_plan.zig");
const Ref = @import("state.zig").Ref;

fn outputLen(weight: ck.Tensor) u32 {
    return @intCast(weight.shape[weight.rank - 2]);
}

fn inputLen(weight: ck.Tensor) u32 {
    return @intCast(weight.shape[weight.rank - 1]);
}

/// The opt-in launch rebinds the same three inputs, six weights and six outputs; host tests can record this ABI.
pub fn encodeFused(comptime Encoder: type, m: anytype, e: Encoder, w: anytype, s: anytype, knorm: Ref, vnorm: Ref) void {
    const args = plan.makeArgs(
        .{ outputLen(w.wq), outputLen(w.wk), outputLen(w.wv), outputLen(w.wr), outputLen(w.sink), outputLen(w.gate) },
        .{ inputLen(w.wq), inputLen(w.wk), inputLen(w.wv), inputLen(w.wr), inputLen(w.sink), inputLen(w.gate) },
    );
    e.setPipeline(m.decode_projections.?);
    inline for (.{ Ref{ .buf = s.q_norm, .off = 0 }, knorm, vnorm }, 0..) |input, i| e.setBuffer(input.buf, input.off, i);
    inline for (.{ w.wq, w.wk, w.wv, w.wr, w.sink, w.gate }, 0..) |weight, i| e.setBuffer(weight.buffer, weight.offset, i + 3);
    inline for (.{ s.q_raw, s.k_raw, s.v_raw, s.rel_raw, s.sink, s.gate }, 0..) |out, i| e.setBuffer(out, 0, i + 9);
    e.setValue(args, 15);
    e.dispatchGroups(mtl.Size.of(args.group_starts[6], 1, 1), mtl.Size.of(256, 1, 1));
}

/// A disabled pipeline and every multi-row call retain the complete main dispatcher and its explain callbacks.
pub fn preAttention(comptime Encoder: type, m: anytype, e: Encoder, w: anytype, s: anytype, knorm: Ref, vnorm: Ref, rows: usize, comptime main: anytype, comptime projectOne: anytype) void {
    if (m.decode_projections != null and rows == 1) return encodeFused(Encoder, m, e, &w.attn, s, knorm, vnorm);
    main(m, e, w, s, knorm, vnorm, rows, projectOne);
}
