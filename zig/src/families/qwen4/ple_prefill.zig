//! CUDA gathers causal PLE windows once per forward; only the state owner commits token history.
const std = @import("std");
const ngram = @import("hybrid_ngram");

pub const IdCounts = struct { attempted: usize = 0, completed: usize = 0 };

pub const History = struct {
    shifted: [128][16]u32 = undefined,
    spill: ?[][16]u32 = null,
    allocator: std.mem.Allocator = undefined,
    count: usize = 0,
    order: usize = 0,
    eos: u32 = 0,
    vocab: usize = 0,

    pub fn clear(h: *History) void {
        const shifted = h.spill orelse &h.shifted;
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(shifted[0..h.count]));
        if (h.spill) |owned| h.allocator.free(owned);
        h.spill = null;
        h.count = 0;
    }

    fn windows(h: *const History) []const [16]u32 {
        return h.spill orelse &h.shifted;
    }

    pub fn gather(h: *History, a: std.mem.Allocator, c: anytype, items: anytype, out: []u32) !void {
        h.clear();
        errdefer h.clear();
        if (c.ngram < 2 or c.ngram > 16) return error.InvalidNgramGeometry;
        if (out.len > h.shifted.len) {
            h.spill = try a.alloc([16]u32, out.len);
            h.allocator = a;
        }
        const shifted = h.spill orelse &h.shifted;
        h.order = c.ngram;
        h.eos = @intCast(c.ple_eos);
        h.vocab = c.vocab;
        for (items) |item| {
            if (item.tokens.len > out.len - h.count) return error.WrongTokenCount;
            const history = item.state.history();
            for (item.tokens, 0..) |token, r| {
                if (token >= h.vocab) return error.NgramTokenOutOfRange;
                const row = &shifted[h.count];
                h.count += 1;
                out[h.count - 1] = token;
                row[0] = token;
                var cut = false;
                for (1..h.order) |j| {
                    const old = if (j <= r) item.tokens[r - j] else if (j - r <= history.len)
                        history[history.len - (j - r)]
                    else
                        h.eos;
                    if (old >= h.vocab) return error.NgramTokenOutOfRange;
                    row[j] = if (cut) h.eos else old;
                    cut = cut or old == h.eos;
                }
            }
        }
        if (h.count != out.len) return error.WrongTokenCount;
    }

    pub fn ids(h: *const History, policy: ngram.View, offset: usize, tokens: []const u32, out: []usize) !void {
        return h.idsCounted(policy, offset, tokens, out, null);
    }
    pub fn idsCounted(h: *const History, policy: ngram.View, offset: usize, tokens: []const u32, out: []usize, counts: ?*IdCounts) !void {
        if (offset > h.count or tokens.len > h.count - offset) return error.Qwen4PleHistory;
        const heads = (policy.ngram - 1) * policy.heads_per_ngram;
        if (h.order != policy.ngram or h.eos != policy.eos or h.vocab != policy.vocab or
            out.len != tokens.len * heads) return error.InvalidNgramGeometry;
        for (tokens, 0..) |token, r| {
            const row = h.windows()[offset + r][0..h.order];
            if (row[0] != token) return error.Qwen4PleHistory;
            var hash: u64 = @as(u64, row[0]) *% policy.multipliers[0];
            for (1..policy.ngram) |j| {
                hash ^= @as(u64, row[j]) *% policy.multipliers[j];
                const first = (j - 1) * policy.heads_per_ngram;
                for (first..first + policy.heads_per_ngram) |head| {
                    if (counts) |c| c.attempted += 1;
                    const rem = @mod(@as(i64, @bitCast(hash)), @as(i64, @intCast(policy.sizes[head])));
                    out[r * heads + head] = try std.math.add(usize, policy.offsets[head], @intCast(rem));
                    if (counts) |c| c.completed += 1;
                }
            }
        }
    }
};

pub fn gather(gpu: anytype, verifier: anytype, a: std.mem.Allocator, items: anytype, count: usize) ![]u32 {
    if (comptime @hasField(@TypeOf(gpu.*), "ple_history")) {
        if (gpu.c.ple_count > 0) {
            const out = if (count <= verifier.ids.len) verifier.ids[0..count] else try a.alloc(u32, count);
            errdefer verifier.release(a, out);
            try gpu.ple_history.gather(a, gpu.c, items, out);
            return out;
        }
    }
    return verifier.gather(a, items, count);
}

pub fn release(gpu: anytype, verifier: anytype, a: std.mem.Allocator, tokens: []u32) void {
    if (comptime @hasField(@TypeOf(gpu.*), "ple_history")) gpu.ple_history.clear();
    verifier.release(a, tokens);
}
