//! Resolution preserves all effective bits, including signed zero; bias duplicates must have identical FP32 bits.
const std = @import("std");
const defaults = @import("defaults.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const SamplingDigest = [32]u8;
pub const BiasEntry = struct { token_id: u32, bias: f32 };

pub const RequestOverrides = struct {
    sampling: defaults.SamplingDefaults = .{},
    logit_bias: ?[]const BiasEntry = null,
};

pub const ResolvedSampling = struct {
    temperature: f64 = 0,
    top_p: f64 = 1,
    top_k: u32 = 0,
    min_p: f64 = 0,
    repetition_penalty: f32 = 1,
    presence_penalty: f32 = 0,
    frequency_penalty: f32 = 0,
    logit_bias: []const BiasEntry = &.{},

    /// Only resolve's result owns its bias slice; release it once with the same allocator.
    pub fn deinit(s: *ResolvedSampling, a: Allocator) void {
        a.free(s.logit_bias);
        s.* = undefined;
    }

    pub fn validate(s: ResolvedSampling) !void {
        var fields: defaults.SamplingDefaults = .{};
        inline for (@typeInfo(defaults.SamplingDefaults).@"struct".field_names) |field| {
            @field(fields, field) = @field(s, field);
        }
        try fields.validate();
        try validateBias(s.logit_bias);
    }

    /// Versioned little-endian scalar bits, bias count, then ascending (u32 token, u32 bias bits) pairs.
    pub fn digest(s: ResolvedSampling) !SamplingDigest {
        try s.validate();
        var h = Sha256.init(.{});
        h.update("mode-sampling-v1\x00");
        hashInt(&h, u64, @bitCast(s.temperature));
        hashInt(&h, u64, @bitCast(s.top_p));
        hashInt(&h, u32, s.top_k);
        hashInt(&h, u64, @bitCast(s.min_p));
        hashInt(&h, u32, @bitCast(s.repetition_penalty));
        hashInt(&h, u32, @bitCast(s.presence_penalty));
        hashInt(&h, u32, @bitCast(s.frequency_penalty));
        hashInt(&h, u64, @intCast(s.logit_bias.len));
        for (s.logit_bias) |entry| {
            hashInt(&h, u32, entry.token_id);
            hashInt(&h, u32, @bitCast(entry.bias));
        }
        return h.finalResult();
    }

    /// Recompute before execution so a changed field or borrowed bias buffer cannot reuse a stale digest.
    pub fn assertDigest(s: ResolvedSampling, expected: SamplingDigest) !void {
        const actual = try s.digest();
        if (!std.mem.eql(u8, &actual, &expected)) return error.SamplingMismatch;
    }

    /// Repetition sees prompt plus reply; counts see only reply tokens. Bias follows both penalty stages.
    pub fn apply(s: ResolvedSampling, logits: []f32, seen: []const bool, counts: []const u32) !void {
        @setFloatMode(.strict);
        try s.validate();
        if (seen.len != logits.len or counts.len != logits.len) return error.HistoryLengthMismatch;
        try biasBounds(s.logit_bias, logits.len);
        for (logits, seen, counts) |*v, repeated, count| {
            if (repeated and s.repetition_penalty != 1) {
                v.* = if (v.* < 0) v.* * s.repetition_penalty else v.* / s.repetition_penalty;
            }
            if (count > 0 and (s.presence_penalty != 0 or s.frequency_penalty != 0)) {
                const frequency: f32 = s.frequency_penalty * @as(f32, @floatFromInt(count));
                const penalty: f32 = s.presence_penalty + frequency;
                v.* = v.* - penalty;
            }
        }
        addBias(s.logit_bias, logits);
    }
};

/// Missing card fields use the server's neutral defaults; an explicit request zero is never omission.
pub fn resolve(a: Allocator, request: RequestOverrides, card: defaults.CardDefaults, mode: defaults.Mode) !ResolvedSampling {
    try request.sampling.validate();
    try card.validate();
    const selected = defaults.overlay(card.forMode(mode), request.sampling);
    var out: ResolvedSampling = .{};
    inline for (@typeInfo(defaults.SamplingDefaults).@"struct".field_names) |field| {
        if (@field(selected, field)) |v| @field(out, field) = v;
    }
    out.logit_bias = try canonicalizeBias(a, request.logit_bias orelse &.{});
    return out;
}

/// Returns an owned sorted slice; equal-bit duplicates collapse and conflicting duplicates fail closed.
pub fn canonicalizeBias(a: Allocator, entries: []const BiasEntry) ![]BiasEntry {
    const owned = try a.dupe(BiasEntry, entries);
    errdefer a.free(owned);
    for (owned) |entry| try validBias(entry.bias);
    std.mem.sort(BiasEntry, owned, {}, lessThan);
    var n: usize = 0;
    for (owned) |entry| {
        if (n > 0 and owned[n - 1].token_id == entry.token_id) {
            if (@as(u32, @bitCast(owned[n - 1].bias)) != @as(u32, @bitCast(entry.bias)))
                return error.ConflictingBias;
        } else {
            owned[n] = entry;
            n += 1;
        }
    }
    return try a.realloc(owned, n);
}

/// Canonical input and all bounds are checked before the first FP32 addition; invalid rows remain unchanged.
pub fn applyLogitBias(entries: []const BiasEntry, logits: []f32) !void {
    try validateBias(entries);
    try biasBounds(entries, logits.len);
    addBias(entries, logits);
}

fn addBias(entries: []const BiasEntry, logits: []f32) void {
    @setFloatMode(.strict);
    for (entries) |entry| logits[entry.token_id] = logits[entry.token_id] + entry.bias;
}

fn validBias(v: f32) !void {
    if (!std.math.isFinite(v) or v < -100 or v > 100) return error.InvalidBias;
}

fn validateBias(entries: []const BiasEntry) !void {
    var previous: ?u32 = null;
    for (entries) |entry| {
        try validBias(entry.bias);
        if (previous) |id| if (entry.token_id <= id) return error.NonCanonicalBias;
        previous = entry.token_id;
    }
}

fn biasBounds(entries: []const BiasEntry, width: usize) !void {
    for (entries) |entry| if (entry.token_id >= width) return error.BiasTokenOutOfRange;
}

fn lessThan(_: void, lhs: BiasEntry, rhs: BiasEntry) bool {
    return lhs.token_id < rhs.token_id;
}

fn hashInt(h: *Sha256, comptime T: type, value: T) void {
    var bytes: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &bytes, value, .little);
    h.update(&bytes);
}
