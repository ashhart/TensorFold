//! Typed tuning knobs and the packed, self-checking identity of one candidate configuration.

const std = @import("std");
const Backend = @import("fingerprint.zig").Backend;

pub const PrefillChunk = enum(u2) {
    c512,
    c1024,
    c2048,
    c4096,

    pub fn tokens(self: PrefillChunk) u32 {
        return @as(u32, 512) << @backingInt(self);
    }
};

pub const TrafficDomain = enum(u2) { code, json, prose, mixed };

pub const DispatchTag = enum(u3) {
    default,
    cuda_graph,
    metal_nax,
    metal_simd,
    splitk_2,
    splitk_4,
    dedup_4cta,

    /// Whether a backend has this dispatch at all; a tag on the wrong backend is never measured.
    pub fn runsOn(self: DispatchTag, backend: Backend) bool {
        return switch (self) {
            .default => true,
            .cuda_graph, .dedup_4cta => backend == .cuda,
            .metal_nax, .metal_simd => backend == .metal,
            .splitk_2, .splitk_4 => backend == .cuda or backend == .hip or backend == .xpu,
        };
    }
};

pub const Error = error{ DraftDepthRange, ConcurrencyRange, BadCandidateId };

/// Speculative draft horizon, 1 through 16 tokens.
pub const DraftDepth = struct {
    value: u8,

    pub const min: u8 = 1;
    pub const max: u8 = 16;

    pub fn init(value: u32) Error!DraftDepth {
        if (value < min or value > max) return error.DraftDepthRange;
        return .{ .value = @intCast(value) };
    }
};

pub const max_concurrency: u16 = 64;

/// One point in the search space; `canonical` is the default every candidate is proven against.
pub const CandidateConfig = struct {
    prefill_chunk: PrefillChunk,
    domain: TrafficDomain,
    draft_depth: DraftDepth,
    dispatch: DispatchTag,
    concurrency: u16,

    pub const canonical: CandidateConfig = .{
        .prefill_chunk = .c2048,
        .domain = .mixed,
        .draft_depth = .{ .value = 4 },
        .dispatch = .default,
        .concurrency = 1,
    };

    pub fn withDomain(self: CandidateConfig, domain: TrafficDomain) CandidateConfig {
        var out = self;
        out.domain = domain;
        return out;
    }

    pub fn validate(self: CandidateConfig) Error!void {
        if (self.draft_depth.value < DraftDepth.min or self.draft_depth.value > DraftDepth.max)
            return error.DraftDepthRange;
        if (self.concurrency == 0 or self.concurrency > max_concurrency) return error.ConcurrencyRange;
    }

    pub fn id(self: CandidateConfig) Error!CandidateId {
        try self.validate();
        var raw: u32 = @as(u32, CandidateId.tag) << 24;
        raw |= @as(u32, @backingInt(self.prefill_chunk));
        raw |= @as(u32, @backingInt(self.domain)) << 2;
        raw |= @as(u32, self.draft_depth.value - 1) << 4;
        raw |= @as(u32, @backingInt(self.dispatch)) << 8;
        raw |= @as(u32, self.concurrency - 1) << 11;
        return .{ .raw = raw };
    }

    pub fn eql(a: CandidateConfig, b: CandidateConfig) bool {
        return std.meta.eql(a, b);
    }
};

/// A packed config: tag byte 0xa1, then concurrency-1 (7 bits), dispatch (3), depth-1 (4), domain (2), chunk (2).
pub const CandidateId = struct {
    raw: u32,

    pub const tag: u8 = 0xa1;
    pub const text_len: usize = 8;
    const unused_mask: u32 = 0x00fc_0000;

    /// The config an id names, refusing a wrong tag, set unused bits or any out-of-range field.
    pub fn decode(self: CandidateId) Error!CandidateConfig {
        const raw = self.raw;
        if (raw >> 24 != tag or raw & unused_mask != 0) return error.BadCandidateId;
        const dispatch = std.enums.fromInt(DispatchTag, (raw >> 8) & 0x7) orelse return error.BadCandidateId;
        const concurrency: u16 = @intCast(((raw >> 11) & 0x7f) + 1);
        if (concurrency > max_concurrency) return error.BadCandidateId;
        return .{
            .prefill_chunk = @fromBackingInt(@intCast(raw & 0x3)),
            .domain = @fromBackingInt(@intCast((raw >> 2) & 0x3)),
            .draft_depth = .{ .value = @intCast(((raw >> 4) & 0xf) + 1) },
            .dispatch = dispatch,
            .concurrency = concurrency,
        };
    }

    pub fn text(self: CandidateId) [text_len]u8 {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, self.raw, .big);
        return std.fmt.bytesToHex(b, .lower);
    }

    /// Eight lowercase hex digits that decode to a valid config, or `BadCandidateId`.
    pub fn parse(s: []const u8) Error!CandidateId {
        if (s.len != text_len) return error.BadCandidateId;
        var raw: u32 = 0;
        for (s) |c| {
            const digit: u32 = switch (c) {
                '0'...'9' => c - '0',
                'a'...'f' => c - 'a' + 10,
                else => return error.BadCandidateId,
            };
            raw = (raw << 4) | digit;
        }
        const out: CandidateId = .{ .raw = raw };
        _ = try out.decode();
        return out;
    }

    pub fn eql(a: CandidateId, b: CandidateId) bool {
        return a.raw == b.raw;
    }
};
