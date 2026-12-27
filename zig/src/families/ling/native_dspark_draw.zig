//! A sampled stream's draft chain: each draft is the target's keyed draw at its position, over the drafter's logits.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const sources = @import("ling_sources");
const io_mod = @import("native_dspark_io.zig");
const Ref = @import("native_kernels.zig").Ref;

/// The target's sampler reading float rows.
pub fn loadSampler(device: mtl.Device) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, sources.nemotron_sample, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, "tf_sample_full_f32", false);
}

/// The sampling a chain draws with; null for a greedy stream.
pub fn sampled(s: ?lanes.Sampling) ?lanes.Sampling {
    const x = s orelse return null;
    return if (x.temperature > 0) x else null;
}

/// One block's chain: seq[s + 1] is drawn from logits[s] plus the Markov row of seq[s].
pub const Chain = struct {
    row_pipe: mtl.Pipeline,
    sample_pipe: mtl.Pipeline,
    logits: Ref,
    w1: Ref,
    w2: Ref,
    seq: Ref,
    row: Ref,
    vocab: u32,
    rank: u32,

    /// Encodes `depth` drafts; `position` is the first one's absolute position, as the target's own draw takes it.
    pub fn encode(c: Chain, enc: mtl.ComputeEncoder, s: lanes.Sampling, position: u64, depth: u32) void {
        const rule = lanes.gpu_rule.rule(s);
        for (0..depth) |step| {
            const args: io_mod.MarkovArgs = .{ .vocab = c.vocab, .rank = c.rank, .step = @intCast(step) };
            enc.setPipeline(c.row_pipe);
            for ([_]Ref{ c.logits, c.w1, c.w2, c.seq, c.row }, 0..) |r, i| enc.setBuffer(r.buf, r.off, @intCast(i));
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(mtl.Size.of((c.vocab + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
            enc.barrier();

            enc.setPipeline(c.sample_pipe);
            enc.setBuffer(c.row.buf, c.row.off, 0);
            enc.setBytes(std.mem.asBytes(&rule.seedHalves()), 1);
            enc.setBytes(std.mem.asBytes(&@as(u32, @intCast(position + step))), 2);
            enc.setBytes(std.mem.asBytes(&rule.cfg()), 3);
            enc.setBytes(std.mem.asBytes(&rule.top_k), 4);
            const out = c.seq.at((step + 1) * 4);
            enc.setBuffer(out.buf, out.off, 5);
            enc.setBuffer(out.buf, out.off, 6);
            enc.setBytes(std.mem.asBytes(&c.vocab), 7);
            enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
            enc.barrier();
        }
    }
};
