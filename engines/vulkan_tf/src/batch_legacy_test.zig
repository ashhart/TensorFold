const std = @import("std");
const owner = @import("batch.zig");
const samp_mod = @import("sampler.zig");
const StreamSpec = owner.StreamSpec;
const StreamTokenCallback = owner.StreamTokenCallback;
const max_streams = 16;
pub const WaveStats = struct {
    num_streams: usize = 0,
    prefix_tokens: usize = 0,
    cached_tokens: usize = 0,
    total_generated: usize = 0,
    prefill_ms: f64 = 0.0,
    fork_ms: f64 = 0.0,
    delta_prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    decode_steps: usize = 0,
    per_stream_tokens: [max_streams]usize = @splat(0),

    pub fn decodeTokPerSec(self: WaveStats) f64 {
        return if (self.decode_ms > 0.0)
            @as(f64, @floatFromInt(self.total_generated)) / (self.decode_ms / 1e3)
        else
            0.0;
    }

    pub fn e2eTokPerSec(self: WaveStats) f64 {
        const total = self.prefill_ms + self.fork_ms + self.delta_prefill_ms + self.decode_ms;
        return if (total > 0.0)
            @as(f64, @floatFromInt(self.total_generated)) / (total / 1e3)
        else
            0.0;
    }
};

pub fn runWave(
    self: anytype,
    shared_prefix: []const u32,
    specs: []const StreamSpec,
    out_lists: ?[]std.ArrayList(u32),
    out_alloc: std.mem.Allocator,
    on_token: ?StreamTokenCallback,
    cb_ctx: ?*anyopaque,
) !WaveStats {
    const n = specs.len;
    if (n == 0 or n > self.capacity_streams) return error.InvalidBatchSize;
    const m = self.m;

    var stats = WaveStats{
        .num_streams = n,
        .prefix_tokens = shared_prefix.len,
        .cached_tokens = if (n > 1) shared_prefix.len * (n - 1) else 0,
    };

    try m.reset();
    const t0 = self.timeMs();
    var prefix_next_tok: u32 = 0;
    if (shared_prefix.len > 0) {
        prefix_next_tok = try m.prefill(shared_prefix);
    }
    stats.prefill_ms = self.timeMs() - t0;
    const prefix_len: u32 = m.pos;

    const t1 = self.timeMs();
    try self.forkGdnState(n);
    stats.fork_ms = self.timeMs() - t1;

    var pending: [max_streams]u32 = @splat(0);
    var suffix_pos: [max_streams]u32 = @splat(0);
    var done: [max_streams]bool = @splat(false);
    var rngs: [max_streams]samp_mod.Rng = undefined;

    const t2 = self.timeMs();
    for (0..n) |sid| {
        rngs[sid] = samp_mod.Rng.init(specs[sid].sampling.seed +% sid);
        if (specs[sid].max_tokens == 0) {
            done[sid] = true;
            continue;
        }
        const first_tok = if (specs[sid].delta_tokens.len > 0) blk: {
            const ft = try self.prefillStreamDelta(sid, prefix_len, specs[sid].delta_tokens, specs[sid].sampling, &rngs[sid]);
            suffix_pos[sid] = @intCast(specs[sid].delta_tokens.len);
            break :blk ft;
        } else blk: {
            if (specs[sid].sampling.temperature > 1e-6 and shared_prefix.len > 0) {
                break :blk try m.sampleLogits(specs[sid].sampling, &rngs[sid], null);
            }
            break :blk prefix_next_tok;
        };

        if (m.c.isEos(first_tok)) {
            done[sid] = true;
            continue;
        }
        if (out_lists) |lists| try lists[sid].append(out_alloc, first_tok);
        if (on_token) |cb| {
            if (!cb(cb_ctx, sid, first_tok)) {
                done[sid] = true;
                continue;
            }
        }
        stats.per_stream_tokens[sid] += 1;
        stats.total_generated += 1;
        pending[sid] = first_tok;
        if (stats.per_stream_tokens[sid] >= specs[sid].max_tokens or suffix_pos[sid] + 1 >= self.max_suffix) {
            done[sid] = true;
        }
    }
    stats.delta_prefill_ms = self.timeMs() - t2;

    const t3 = self.timeMs();
    var active_sids: [max_streams]u32 = undefined;
    var active_toks: [max_streams]u32 = undefined;
    var active_spos: [max_streams]u32 = undefined;

    while (true) {
        var b: usize = 0;
        for (0..n) |sid| {
            if (!done[sid]) {
                active_sids[b] = @intCast(sid);
                active_toks[b] = pending[sid];
                active_spos[b] = suffix_pos[sid];
                b += 1;
            }
        }
        if (b == 0) break;

        try self.forwardBatch(prefix_len, active_sids[0..b], active_toks[0..b], active_spos[0..b]);
        stats.decode_steps += 1;

        for (0..b) |row| {
            const sid = active_sids[row];
            suffix_pos[sid] += 1;
            const next_tok = try self.sampleRow(row, specs[sid].sampling, &rngs[sid]);
            if (m.c.isEos(next_tok)) {
                done[sid] = true;
                continue;
            }
            if (out_lists) |lists| try lists[sid].append(out_alloc, next_tok);
            if (on_token) |cb| {
                if (!cb(cb_ctx, sid, next_tok)) {
                    done[sid] = true;
                    continue;
                }
            }
            stats.per_stream_tokens[sid] += 1;
            stats.total_generated += 1;
            pending[sid] = next_tok;
            if (stats.per_stream_tokens[sid] >= specs[sid].max_tokens or suffix_pos[sid] + 1 >= self.max_suffix) {
                done[sid] = true;
            }
        }
    }
    stats.decode_ms = self.timeMs() - t3;
    return stats;
}
