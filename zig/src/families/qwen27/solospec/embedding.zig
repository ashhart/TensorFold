//! Learned-head embeddings use the target's own BF16 or affine embedding dispatch and rounding.
const mtl = @import("metal");
const Target = @import("../model.zig").Model;
const bf16 = @import("bf16_round");
const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const Lookup = struct {
    ids: mtl.Buffer,
    row: mtl.Buffer,

    pub fn init(target: *Target) !Lookup {
        const ids = try target.device.buffer(4, opts);
        errdefer ids.deinit();
        return .{ .ids = ids, .row = try target.device.buffer(target.config.hidden * 2, opts) };
    }

    pub fn deinit(l: Lookup) void {
        l.row.deinit();
        l.ids.deinit();
    }

    pub fn read(l: Lookup, target: *Target, token: u32, out: []f32) !void {
        if (token >= target.config.vocab or out.len != target.config.hidden) return error.InvalidTokenEmbedding;
        l.ids.slice(u32, 1)[0] = token;
        const cb = target.queue.commandBuffer();
        const enc = cb.compute(.serial);
        var ended = false;
        errdefer if (!ended) enc.end();
        if (target.weights.embed_bf16) |t| {
            try target.glue.embeddingBf16(enc, out.len, target.config.vocab, .{ .buffer = t.buffer, .offset = t.offset }, .{ .buffer = l.ids }, .{ .buffer = l.row }, 1);
        } else {
            try target.glue.embedding(enc, target.config, target.weights.embed, .{ .buffer = l.ids }, .{ .buffer = l.row }, 1);
        }
        enc.end();
        ended = true;
        cb.commit();
        cb.wait();
        if (@import("../decode_round.zig").gpuFailed(cb, "a SoloSpec embedding")) return error.TokenEmbeddingGpuFailure;
        for (l.row.slice(u16, out.len), out) |bits, *dst| dst.* = bf16.value(bits);
    }
};
