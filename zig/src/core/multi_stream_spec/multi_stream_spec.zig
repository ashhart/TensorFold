//! Exact multi-stream speculative decoding: shared stream, outcome and receipt types for one verify round.
const std = @import("std");

pub const horizon = @import("horizon.zig");
pub const batch_verify = @import("batch_verify.zig");

/// Deepest draft one stream may carry in a round; it sizes every fixed outcome buffer.
pub const max_depth = 16;
/// Most streams one verify round admits.
pub const max_batch = 64;
/// Widest vocabulary a round admits, so packed row sizes stay far from overflow.
pub const max_vocab = 1 << 24;

pub const Mode = enum(u8) { greedy, sample };

pub const StopReason = enum(u8) { none, eos, max_tokens, cancelled };

/// How the round's last emitted token was chosen; `.none` when a stop came on an accepted draft token.
pub const Tail = enum(u8) { none, bonus, correction, residual };

/// Why one stream's round was refused; a refusal never touches any other stream's result.
pub const VerifyError = error{
    DraftTooLong,
    RowShape,
    DraftTokenOutOfRange,
    NonFinite,
    NegativeProbability,
    ImpossibleDraft,
    ZeroSum,
};

/// One stream's round: its draft, its keyed draw stream `(seed, step_index, id)` and its own stop bounds.
pub const Stream = struct {
    id: u64,
    seed: u64 = 0,
    step_index: u64 = 0,
    mode: Mode = .greedy,
    draft: []const u32 = &.{},
    eos: []const u32 = &.{},
    max_new_tokens: u32 = std.math.maxInt(u32),
    cancelled: bool = false,
};

/// What one stream emits this round; bytes past `len` stay zero so whole-struct comparison is exact.
pub const Outcome = struct {
    tokens: [max_depth + 1]u32 = @splat(0),
    len: u8 = 0,
    accepted: u8 = 0,
    tail: Tail = .none,
    stop: StopReason = .none,
    tail_draw: u64 = 0,

    pub fn emitted(o: *const Outcome) []const u32 {
        return o.tokens[0..o.len];
    }
};

pub const Result = union(enum) {
    ok: Outcome,
    refused: VerifyError,

    /// Bit-level equality of two results: tokens, counts, tail, stop reason, raw draw and refusal reason.
    pub fn same(a: Result, b: Result) bool {
        return switch (a) {
            .refused => |e| b == .refused and b.refused == e,
            .ok => |x| b == .ok and std.mem.eql(u8, std.mem.asBytes(&x.tokens), std.mem.asBytes(&b.ok.tokens)) and
                x.len == b.ok.len and x.accepted == b.ok.accepted and x.tail == b.ok.tail and
                x.stop == b.ok.stop and x.tail_draw == b.ok.tail_draw,
        };
    }
};

/// Round totals plus a digest that is a wrapping sum of per-stream hashes, so batch order cannot move it.
pub const Receipt = struct {
    streams: u32 = 0,
    emitted: u32 = 0,
    accepted: u32 = 0,
    refused: u32 = 0,
    stops: [4]u32 = @splat(0),
    digest: u64 = 0,
};

pub fn receipt(streams: []const Stream, results: []const Result) error{LengthMismatch}!Receipt {
    if (streams.len != results.len) return error.LengthMismatch;
    var r: Receipt = .{ .streams = @intCast(streams.len) };
    for (streams, results) |s, res| {
        var h = mix(s.id +% 0xA0761D6478BD642F);
        switch (res) {
            .ok => |o| {
                r.emitted += o.len;
                r.accepted += o.accepted;
                r.stops[@backingInt(o.stop)] += 1;
                for (o.tokens) |t| h = mix(h ^ t);
                const meta = [4]u8{ o.len, o.accepted, @backingInt(o.tail), @backingInt(o.stop) };
                h = mix(h ^ std.mem.readInt(u32, &meta, .little));
                h = mix(h ^ o.tail_draw);
            },
            .refused => |e| {
                r.refused += 1;
                for (@errorName(e)) |c| h = mix(h ^ c ^ 0x100);
            },
        }
        r.digest +%= h;
    }
    return r;
}

/// One 64-bit draw keyed by `(seed, step_index, stream_id, slot)`: counter-based, so batch order never moves it.
pub fn draw(seed: u64, step_index: u64, stream_id: u64, slot: u64) u64 {
    var h = mix(seed +% 0x9E3779B97F4A7C15);
    h = mix(h ^ mix(step_index +% 0xD1B54A32D192ED03));
    h = mix(h ^ mix(stream_id +% 0x8CB92BA72F3D8DD7));
    return mix(h ^ mix(slot +% 0xF1357AEA2E62A9C5));
}

/// The top 53 bits of a draw as a uniform value in [0, 1); exact in f64.
pub fn unit(bits: u64) f64 {
    return @as(f64, @floatFromInt(bits >> 11)) * 0x1p-53;
}

fn mix(x: u64) u64 {
    var z = x;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

test "unit maps the draw range onto [0, 1) exactly" {
    try std.testing.expectEqual(@as(f64, 0), unit(0));
    try std.testing.expectEqual(1.0 - 0x1p-53, unit(std.math.maxInt(u64)));
    try std.testing.expect(draw(1, 2, 3, 4) != draw(1, 2, 3, 5));
}
