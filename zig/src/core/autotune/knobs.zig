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

pub const PrefillChunkKnob = PrefillChunk;
pub const PromptDomain = TrafficDomain;

pub const SpecHorizonKnob = struct {
    value: u8,

    pub fn init(value: u32) error{HorizonRange}!SpecHorizonKnob {
        if (value > 16) return error.HorizonRange;
        return .{ .value = @intCast(value) };
    }
};

pub const KernelVariantKnob = union(enum(u3)) {
    default,
    cuda_moe_cta_tile: u8,
    metal_nax_threshold: u8,
    cuda_graph_depth: u8,
    metal_cmdbuf_batch: u8,

    pub fn value(self: KernelVariantKnob) u8 {
        return switch (self) {
            .default => 0,
            inline else => |v| v,
        };
    }

    pub fn valid(self: KernelVariantKnob) bool {
        const v = self.value();
        return switch (self) {
            .default => true,
            .cuda_moe_cta_tile => v > 0 and v <= 16 and std.math.isPowerOfTwo(v),
            .metal_nax_threshold => v > 0 and v <= 31,
            .cuda_graph_depth, .metal_cmdbuf_batch => v > 0 and v <= 16,
        };
    }

    pub fn runsOn(self: KernelVariantKnob, backend: Backend) bool {
        return switch (self) {
            .default => true,
            .cuda_moe_cta_tile, .cuda_graph_depth => backend == .cuda,
            .metal_nax_threshold, .metal_cmdbuf_batch => backend == .metal,
        };
    }
};

pub const BackendKnobs = struct {
    horizon: SpecHorizonKnob,
    kernel: KernelVariantKnob = .default,
};

pub const max_concurrency: u16 = 64;

/// One point in the search space; `canonical` is the default every candidate is proven against.
pub const CandidateConfig = struct {
    prefill_chunk: PrefillChunk,
    domain: TrafficDomain,
    draft_depth: DraftDepth,
    dispatch: DispatchTag,
    concurrency: u16,
    backend_knobs: ?BackendKnobs = null,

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
        if (self.backend_knobs) |b| {
            if (b.horizon.value > 16 or !b.kernel.valid() or self.dispatch != .default or
                self.draft_depth.value != canonical.draft_depth.value) return error.BadCandidateId;
        }
    }

    pub fn id(self: CandidateConfig) Error!CandidateId {
        try self.validate();
        if (self.backend_knobs) |b| return .{ .raw = (@as(u32, CandidateId.backend_tag) << 24) |
            @as(u32, @backingInt(self.prefill_chunk)) | (@as(u32, @backingInt(self.domain)) << 2) |
            (@as(u32, b.horizon.value) << 4) | (@as(u32, @backingInt(std.meta.activeTag(b.kernel))) << 9) |
            (@as(u32, b.kernel.value()) << 12) | (@as(u32, self.concurrency - 1) << 17) };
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
    pub const backend_tag: u8 = 0xa2;
    pub const text_len: usize = 8;
    const unused_mask: u32 = 0x00fc_0000;

    /// The config an id names, refusing a wrong tag, set unused bits or any out-of-range field.
    pub fn decode(self: CandidateId) Error!CandidateConfig {
        const raw = self.raw;
        if (raw >> 24 == backend_tag) return self.decodeBackend();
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

    fn decodeBackend(self: CandidateId) Error!CandidateConfig {
        const raw = self.raw;
        if (raw & 0x0080_0000 != 0) return error.BadCandidateId;
        const v: u8 = @intCast((raw >> 12) & 31);
        const kernel: KernelVariantKnob = switch ((raw >> 9) & 7) {
            0 => if (v == 0) .default else return error.BadCandidateId,
            1 => .{ .cuda_moe_cta_tile = v },
            2 => .{ .metal_nax_threshold = v },
            3 => .{ .cuda_graph_depth = v },
            4 => .{ .metal_cmdbuf_batch = v },
            else => return error.BadCandidateId,
        };
        var cfg = CandidateConfig.canonical;
        cfg.prefill_chunk = @fromBackingInt(@intCast(raw & 3));
        cfg.domain = @fromBackingInt(@intCast((raw >> 2) & 3));
        cfg.concurrency = @intCast(((raw >> 17) & 63) + 1);
        cfg.backend_knobs = .{ .horizon = .{ .value = @intCast((raw >> 4) & 31) }, .kernel = kernel };
        try cfg.validate();
        return cfg;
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

    pub fn assignmentId(self: CandidateId) Error!CandidateId {
        var cfg = try self.decode();
        if (cfg.backend_knobs) |b| {
            if (b.kernel == .default and b.horizon.value >= DraftDepth.min) {
                cfg.draft_depth.value = b.horizon.value;
                cfg.backend_knobs = null;
            }
        }
        return cfg.id();
    }

    pub fn sameAssignment(a: CandidateId, b: CandidateId) bool {
        const lhs = a.assignmentId() catch return false;
        const rhs = b.assignmentId() catch return false;
        return lhs.eql(rhs);
    }
};
