const std = @import("std");
const samp_mod = @import("sampler.zig");

pub fn parseLimit(text: []const u8) !usize {
    if (std.mem.eql(u8, text, "auto") or std.mem.eql(u8, text, "unlimited")) return 0;
    return std.fmt.parseInt(u32, text, 10) catch error.InvalidMaxStreams;
}

pub fn admit(limit: usize, requested: usize) !void {
    if (requested == 0 or requested > std.math.maxInt(u32)) return error.InvalidStreamCount;
    if (limit != 0 and requested > limit) return error.MaxStreamsExceeded;
}

pub fn bytes(count: usize, stride: usize) !usize {
    return std.math.mul(usize, count, stride) catch error.StreamMemoryBudgetExceeded;
}

pub fn aligned(n: usize) !usize {
    return (std.math.add(usize, n, 255) catch return error.StreamMemoryBudgetExceeded) & ~@as(usize, 255);
}

pub const CStatsCounts = struct {
    prompt_tokens: u32,
    completion_tokens: u32,
    rounds: u32,
    cached_tokens: u32,
};

pub fn checkedU32(value: usize) !u32 {
    return std.math.cast(u32, value) orelse error.WaveStatsOverflow;
}

pub fn checkedCachedTokens(prefix_tokens: usize, num_streams: usize) !usize {
    if (num_streams <= 1) return 0;
    return std.math.mul(usize, prefix_tokens, num_streams - 1) catch error.WaveStatsOverflow;
}

/// Check before model mutation that the u32 C stats ABI can represent the wave's aggregate totals.
pub fn checkCStatsBudget(prefix_tokens: usize, num_streams: usize, max_tokens_per_stream: anytype) !void {
    _ = try checkedU32(prefix_tokens);
    _ = try checkedU32(try checkedCachedTokens(prefix_tokens, num_streams));
    var max_total: usize = 0;
    var max_rounds: usize = 0;
    for (max_tokens_per_stream) |item| {
        const lim: usize = if (@TypeOf(item) == u32 or @TypeOf(item) == usize) item else item.max_tokens;
        max_total = std.math.add(usize, max_total, lim) catch return error.WaveStatsOverflow;
        if (lim > max_rounds) max_rounds = lim;
    }
    _ = try checkedU32(max_total);
    _ = try checkedU32(max_rounds);
}

/// Convert finalized wave counters to the u32 C ABI without unchecked truncation.
pub fn checkedCStatsCounts(stats: WaveStats) !CStatsCounts {
    return .{
        .prompt_tokens = try checkedU32(stats.prefix_tokens),
        .completion_tokens = try checkedU32(stats.total_generated),
        .rounds = try checkedU32(stats.decode_steps),
        .cached_tokens = try checkedU32(stats.cached_tokens),
    };
}

pub fn chunkEnd(base: usize, count: usize, rows: usize) usize {
    std.debug.assert(base < count and rows > 0);
    return base + @min(count - base, rows);
}

pub fn zeroed(comptime T: type, a: std.mem.Allocator, n: usize) ![]T {
    const result = try a.alloc(T, n);
    @memset(result, std.mem.zeroes(T));
    return result;
}

pub const State = struct {
    pending: []u32,
    suffix_pos: []u32,
    done: []bool,
    rngs: []samp_mod.Rng,
    active_sids: []u32,
    active_toks: []u32,
    active_spos: []u32,

    pub fn init(a: std.mem.Allocator, n: usize) !State {
        try admit(0, n);
        const pending = try zeroed(u32, a, n);
        errdefer a.free(pending);
        const suffix_pos = try zeroed(u32, a, n);
        errdefer a.free(suffix_pos);
        const done = try zeroed(bool, a, n);
        errdefer a.free(done);
        const rngs = try zeroed(samp_mod.Rng, a, n);
        errdefer a.free(rngs);
        const active_sids = try zeroed(u32, a, n);
        errdefer a.free(active_sids);
        const active_toks = try zeroed(u32, a, n);
        errdefer a.free(active_toks);
        const active_spos = try zeroed(u32, a, n);
        errdefer a.free(active_spos);
        return .{ .pending = pending, .suffix_pos = suffix_pos, .done = done, .rngs = rngs, .active_sids = active_sids, .active_toks = active_toks, .active_spos = active_spos };
    }

    pub fn deinit(self: *State, a: std.mem.Allocator) void {
        a.free(self.pending);
        a.free(self.suffix_pos);
        a.free(self.done);
        a.free(self.rngs);
        a.free(self.active_sids);
        a.free(self.active_toks);
        a.free(self.active_spos);
        self.* = undefined;
    }
};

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
    per_stream_tokens: []usize = &.{},

    pub fn deinit(self: *WaveStats, a: std.mem.Allocator) void {
        a.free(self.per_stream_tokens);
        self.per_stream_tokens = &.{};
    }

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
