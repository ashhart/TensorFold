//! The geometry of a dense Qwen3.8-27B run as Looped Qwen3.8-27B: its loop schedule over the same weights.
const geometry = @import("cuda_geometry.zig");
const looped = @import("looped_config.zig");

/// `g` at `passes` loops of the adapter's core; the base must be the BF16 27B, with widths `d`.
pub fn apply(g: geometry.Geometry, a: looped.Adapter, d: @import("looped_dims.zig").Dims, passes: usize) !geometry.Geometry {
    if (g.loop != null or g.whole != 0 or g.first != 0 or g.layers != looped.base_layers or !g.bf16) return error.UnsupportedLoopedBase;
    if (g.hidden != d.hidden or g.intermediate != d.intermediate or g.q_heads * geometry.head_dim * 2 != d.q_out or g.kv_heads * geometry.head_dim != d.kv_out or g.v_heads != d.gate_out or g.moe())
        return error.UnsupportedLoopedBase;
    for (g.linear[0..looped.base_layers], 0..) |is_delta, i| if (is_delta != (i % 4 != 3)) return error.UnsupportedLoopedBase;
    var out = g;
    // the adapter's device weights at this loop count, counted once here for the weight total
    out.looped_bytes = try @import("looped_memory.zig").weightBytes(a, d, try looped.passes(a, passes));
    out.loop = .{ .start = a.core_start, .end = a.core_end, .count = try looped.passes(a, passes), .mhc = null };
    const s = try @import("loop_schedule.zig").build(out.linear[0..out.layers], out.loop);
    out.loop_deltas = s.deltas;
    out.loop_attentions = s.attentions;
    return out;
}
