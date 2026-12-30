//! A sampled stream's draft chain: the target's keyed draw at each position, over the drafter's logits.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const sources = @import("ling_sources");
const io_mod = @import("native_dspark_io.zig");
const Ref = @import("native_kernels.zig").Ref;

/// The slices, threads a slice and widest top_k of tf_topk_slices, and the values a thread of it holds.
const slices_n = 32;
const slice_threads = 512;
const slice_values = 16;
const top_k_most = 64;

/// The target's sampler, and the shorter way to the same token for a top_k it can hold.
pub const Sampler = struct {
    full: mtl.Pipeline,
    slices: mtl.Pipeline,
    race: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Sampler {
        const lib = try mtl.Library.fromSource(device, sources.nemotron_sample, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const full = try mtl.Pipeline.init(device, lib, "tf_sample_full", false);
        errdefer full.deinit();
        const slices = try mtl.Pipeline.init(device, lib, "tf_topk_slices", false);
        errdefer slices.deinit();
        return .{ .full = full, .slices = slices, .race = try mtl.Pipeline.init(device, lib, "tf_topk_race", false) };
    }

    pub fn deinit(s: Sampler) void {
        for ([_]mtl.Pipeline{ s.race, s.slices, s.full }) |p| p.deinit();
    }
};

/// Bytes of the slices' sorted keys, and of their ids.
pub const top_bytes = slices_n * top_k_most * 4;

/// The sampling a chain draws with; null for a greedy stream.
pub fn sampled(s: ?lanes.Sampling) ?lanes.Sampling {
    const x = s orelse return null;
    return if (x.temperature > 0) x else null;
}

/// One block's chain: seq[s + 1] is drawn from logits[s] plus the Markov row of seq[s].
pub const Chain = struct {
    row_pipe: mtl.Pipeline,
    sampler: Sampler,
    logits: Ref,
    w1: Ref,
    w2: Ref,
    seq: Ref,
    row: Ref,
    top_keys: Ref,
    top_ids: Ref,
    vocab: u32,
    rank: u32,

    /// Encodes `depth` drafts; `position` is the first one's absolute position, as the target's own draw takes it.
    pub fn encode(c: Chain, enc: mtl.ComputeEncoder, s: lanes.Sampling, position: u64, depth: u32) void {
        const rule = lanes.gpu_rule.rule(s);
        const short = rule.top_k > 0 and rule.top_k <= top_k_most and rule.top_k < c.vocab and
            c.vocab <= slices_n * slice_threads * slice_values;
        for (0..depth) |step| {
            const args: io_mod.MarkovArgs = .{ .vocab = c.vocab, .rank = c.rank, .step = @intCast(step) };
            enc.setPipeline(c.row_pipe);
            for ([_]Ref{ c.logits, c.w1, c.w2, c.seq, c.row }, 0..) |r, i| enc.setBuffer(r.buf, r.off, @intCast(i));
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(mtl.Size.of((c.vocab + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
            enc.barrier();

            enc.setBuffer(c.row.buf, c.row.off, 0);
            enc.setBytes(std.mem.asBytes(&rule.seedHalves()), 1);
            enc.setBytes(std.mem.asBytes(&@as(u32, @intCast(position + step))), 2);
            enc.setBytes(std.mem.asBytes(&rule.cfg()), 3);
            enc.setBytes(std.mem.asBytes(&rule.top_k), 4);
            const out = c.seq.at((step + 1) * 4);
            enc.setBuffer(out.buf, out.off, 5);
            enc.setBuffer(out.buf, out.off, 6);
            enc.setBytes(std.mem.asBytes(&c.vocab), 7);
            if (short) {
                enc.setBuffer(c.top_keys.buf, c.top_keys.off, 8);
                enc.setBuffer(c.top_ids.buf, c.top_ids.off, 9);
                enc.setPipeline(c.sampler.slices);
                enc.dispatchGroups(mtl.Size.of(slices_n, 1, 1), mtl.Size.of(slice_threads, 1, 1));
                enc.barrier();
            }
            enc.setPipeline(if (short) c.sampler.race else c.sampler.full);
            enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
            enc.barrier();
        }
    }
};
