//! Deterministic single-line HUD and RFC 8259 JSON banner formatter with exactness-sealed auto-tune verification.
const std = @import("std");
const roofline = @import("roofline.zig");
const cold_start = @import("cold_start.zig");
const formatting = @import("format.zig");
const writeSanitizedSingleLine = formatting.writeSanitizedSingleLine;
const writeJsonString = formatting.writeJsonString;
const writeJsonStringContent = formatting.writeJsonStringContent;
const writeMilliAsDeci = formatting.writeMilliAsDeci;
const writeUnsignedBpsAsPct1 = formatting.writeUnsignedBpsAsPct1;
const writeSignedBpsAsPct1 = formatting.writeSignedBpsAsPct1;
const writeBandwidthCompactGbps = formatting.writeBandwidthCompactGbps;
const writeBandwidthFixed1Gbps = formatting.writeBandwidthFixed1Gbps;
const boolStr = formatting.boolStr;

pub const schema_version: u32 = 2;
pub const max_profile_id_bytes: usize = 128;
pub const exactness_tag: []const u8 = "SHA-256 exact";
const seal_domain: []const u8 = "tf.autotune.seal.v1\x00";

pub const AutoTuneError = error{
    UnverifiedAutoTune,
    UnsealedAutoTune,
    ExactnessDigestMismatch,
    InvalidReceiptSeal,
    InvalidAutoTuneReceipt,
};

pub const BannerError = AutoTuneError || cold_start.ColdStartError || error{
    NoSpaceLeft,
};

pub const BannerAllocError = AutoTuneError || cold_start.ColdStartError || std.mem.Allocator.Error;

pub const AutoTuneClaim = struct {
    profile_id: []const u8,
    decode_delta_bps: i32,
    prefill_delta_bps: i32,
    baseline_sha256: [32]u8,
    tuned_sha256: [32]u8,
    exact_verified: bool,
    receipt_seal_sha256: [32]u8,

    /// Builds a sealed exactness-verified claim bound to the given baseline SHA-256 digest.
    pub fn sealExact(
        profile_id: []const u8,
        decode_delta_bps: i32,
        prefill_delta_bps: i32,
        baseline_sha256: [32]u8,
    ) AutoTuneError!AutoTuneClaim {
        try validateProfileId(profile_id);
        if (isZeroDigest(baseline_sha256)) return error.UnsealedAutoTune;
        const seal = computeAutoTuneSeal(
            profile_id,
            decode_delta_bps,
            prefill_delta_bps,
            baseline_sha256,
            baseline_sha256,
            true,
        );
        return .{
            .profile_id = profile_id,
            .decode_delta_bps = decode_delta_bps,
            .prefill_delta_bps = prefill_delta_bps,
            .baseline_sha256 = baseline_sha256,
            .tuned_sha256 = baseline_sha256,
            .exact_verified = true,
            .receipt_seal_sha256 = seal,
        };
    }
};

pub const VerifiedAutoTune = struct {
    profile_id: []const u8,
    decode_delta_bps: i32,
    prefill_delta_bps: i32,
    baseline_sha256: [32]u8,
    receipt_seal_sha256: [32]u8,
};

pub const BannerInput = struct {
    model_name: ?[]const u8 = null,
    result: roofline.RooflineResult,
    cold_start: ?cold_start.ColdStartInput = null,
    auto_tune: ?AutoTuneClaim = null,
    expected_baseline_sha256: ?[32]u8 = null,
};

pub fn computeAutoTuneSeal(
    profile_id: []const u8,
    decode_delta_bps: i32,
    prefill_delta_bps: i32,
    baseline_sha256: [32]u8,
    tuned_sha256: [32]u8,
    exact_verified: bool,
) [32]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(seal_domain);
    var len_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_le, @intCast(@min(profile_id.len, std.math.maxInt(u32))), .little);
    hasher.update(&len_le);
    hasher.update(profile_id);
    var dec_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &dec_le, @bitCast(decode_delta_bps), .little);
    hasher.update(&dec_le);
    var pre_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &pre_le, @bitCast(prefill_delta_bps), .little);
    hasher.update(&pre_le);
    hasher.update(&baseline_sha256);
    hasher.update(&tuned_sha256);
    const flag = [_]u8{if (exact_verified) 1 else 0};
    hasher.update(&flag);
    var out: [32]u8 = undefined;
    hasher.final(&out);
    return out;
}

/// Verifies exactness flag, non-zero digests, baseline match, and SHA-256 receipt seal before display.
pub fn verifyAutoTuneReceipt(
    claim: AutoTuneClaim,
    expected_baseline_sha256: ?[32]u8,
) AutoTuneError!VerifiedAutoTune {
    try validateProfileId(claim.profile_id);
    if (!claim.exact_verified) return error.UnverifiedAutoTune;
    if (isZeroDigest(claim.baseline_sha256) or isZeroDigest(claim.receipt_seal_sha256)) {
        return error.UnsealedAutoTune;
    }
    if (!std.crypto.timing_safe.eql([32]u8, claim.baseline_sha256, claim.tuned_sha256)) {
        return error.ExactnessDigestMismatch;
    }
    if (expected_baseline_sha256) |expected| {
        if (isZeroDigest(expected)) return error.UnsealedAutoTune;
        if (!std.crypto.timing_safe.eql([32]u8, claim.baseline_sha256, expected)) {
            return error.ExactnessDigestMismatch;
        }
    }
    const computed_seal = computeAutoTuneSeal(
        claim.profile_id,
        claim.decode_delta_bps,
        claim.prefill_delta_bps,
        claim.baseline_sha256,
        claim.tuned_sha256,
        claim.exact_verified,
    );
    if (!std.crypto.timing_safe.eql([32]u8, claim.receipt_seal_sha256, computed_seal)) {
        return error.InvalidReceiptSeal;
    }
    return .{
        .profile_id = claim.profile_id,
        .decode_delta_bps = claim.decode_delta_bps,
        .prefill_delta_bps = claim.prefill_delta_bps,
        .baseline_sha256 = claim.baseline_sha256,
        .receipt_seal_sha256 = claim.receipt_seal_sha256,
    };
}

fn validateProfileId(profile_id: []const u8) AutoTuneError!void {
    if (profile_id.len == 0 or profile_id.len > max_profile_id_bytes) return error.InvalidAutoTuneReceipt;
    for (profile_id) |ch| {
        if (ch < 0x20 or ch == 0x7f) return error.InvalidAutoTuneReceipt;
    }
}

fn isZeroDigest(digest: [32]u8) bool {
    var acc: u8 = 0;
    for (digest) |b| acc |= b;
    return acc == 0;
}

const BufSink = struct {
    buf: []u8,
    pos: usize = 0,

    pub fn writeAll(self: *BufSink, bytes: []const u8) error{NoSpaceLeft}!void {
        if (bytes.len > self.buf.len - self.pos) return error.NoSpaceLeft;
        @memcpy(self.buf[self.pos .. self.pos + bytes.len], bytes);
        self.pos += bytes.len;
    }

    pub fn writeByte(self: *BufSink, byte: u8) error{NoSpaceLeft}!void {
        if (self.pos >= self.buf.len) return error.NoSpaceLeft;
        self.buf[self.pos] = byte;
        self.pos += 1;
    }

    pub fn print(self: *BufSink, comptime fmt: []const u8, args: anytype) error{NoSpaceLeft}!void {
        const slice = std.fmt.bufPrint(self.buf[self.pos..], fmt, args) catch return error.NoSpaceLeft;
        self.pos += slice.len;
    }

    fn written(self: *const BufSink) []u8 {
        return self.buf[0..self.pos];
    }
};

const CountSink = struct {
    len: usize = 0,

    pub fn writeAll(self: *CountSink, bytes: []const u8) error{Overflow}!void {
        self.len = std.math.add(usize, self.len, bytes.len) catch return error.Overflow;
    }

    pub fn writeByte(self: *CountSink, _: u8) error{Overflow}!void {
        self.len = std.math.add(usize, self.len, 1) catch return error.Overflow;
    }

    pub fn print(self: *CountSink, comptime pattern: []const u8, args: anytype) error{Overflow}!void {
        self.len = std.math.add(usize, self.len, std.fmt.count(pattern, args)) catch return error.Overflow;
    }
};

pub fn formatSingleLineBuf(buf: []u8, input: BannerInput) BannerError![]u8 {
    const verified = try validateInput(input);
    var sink = BufSink{ .buf = buf };
    try writeSingleLineTo(&sink, input, verified);
    return sink.written();
}

pub fn formatSingleLineAlloc(gpa: std.mem.Allocator, input: BannerInput) BannerAllocError![]u8 {
    return formatAlloc(gpa, input, false);
}

pub fn formatJsonBuf(buf: []u8, input: BannerInput) BannerError![]u8 {
    const verified = try validateInput(input);
    var sink = BufSink{ .buf = buf };
    try writeJsonTo(&sink, input, verified);
    return sink.written();
}

pub fn formatJsonAlloc(gpa: std.mem.Allocator, input: BannerInput) BannerAllocError![]u8 {
    return formatAlloc(gpa, input, true);
}

fn formatAlloc(gpa: std.mem.Allocator, input: BannerInput, comptime json: bool) BannerAllocError![]u8 {
    const verified = try validateInput(input);
    var count = CountSink{};
    if (json) try writeJsonTo(&count, input, verified) else try writeSingleLineTo(&count, input, verified);
    const output = try gpa.alloc(u8, count.len);
    errdefer gpa.free(output);
    var sink = BufSink{ .buf = output };
    if (json) {
        writeJsonTo(&sink, input, verified) catch |err| switch (err) {
            error.NoSpaceLeft => unreachable,
            else => return @errorCast(err),
        };
    } else {
        writeSingleLineTo(&sink, input, verified) catch |err| switch (err) {
            error.NoSpaceLeft => unreachable,
            else => return @errorCast(err),
        };
    }
    return output;
}

fn validateInput(input: BannerInput) (AutoTuneError || cold_start.ColdStartError)!?VerifiedAutoTune {
    try input.result.hardware.validate();
    if (input.result.breakdown.total_active_bytes == 0) return error.ZeroActiveBytes;
    if (input.cold_start) |load| _ = try cold_start.estimateColdStart(load);
    if (input.auto_tune) |claim| {
        return try verifyAutoTuneReceipt(claim, input.expected_baseline_sha256);
    }
    return null;
}

fn writeSingleLineTo(sink: anytype, input: BannerInput, verified: ?VerifiedAutoTune) !void {
    if (input.model_name) |model_name| {
        if (model_name.len > 0) {
            try writeSanitizedSingleLine(sink, model_name);
            try sink.writeAll(" | ");
        }
    }
    try writeMilliAsDeci(sink, input.result.observed_tok_s_milli);
    try sink.writeAll(" tok/s (");
    try writeUnsignedBpsAsPct1(sink, input.result.efficiency_bps);
    try sink.writeAll("% of ");
    const hw_label = if (input.result.hardware.label.len > 0) input.result.hardware.label else "Custom";
    try writeSanitizedSingleLine(sink, hw_label);
    try sink.writeByte(' ');
    try writeBandwidthCompactGbps(sink, input.result.hardware.mem_bw_bytes_per_sec);
    if (input.result.compute) |metrics| {
        try sink.print(" GB/s {s} roofline ceiling)", .{@tagName(metrics.regime)});
    } else {
        try sink.writeAll(" GB/s ceiling)");
    }
    if (input.cold_start) |load| {
        const status = try cold_start.estimateColdStart(load);
        try sink.print(" | Load {s} ETA ", .{@tagName(status.state)});
        if (status.eta_ms) |ms| {
            try sink.print("{d}.{d:0>3}s", .{ ms / 1000, ms % 1000 });
        } else {
            try sink.writeAll("unknown");
        }
        if (status.warning_tier) |tier| {
            try sink.print(" [{s}]", .{@tagName(tier)});
        }
    }

    if (verified) |at| {
        try sink.writeAll(" | Auto-tuned ");
        try writeSignedBpsAsPct1(sink, at.decode_delta_bps, true);
        try sink.writeAll("% decode, ");
        try writeSignedBpsAsPct1(sink, at.prefill_delta_bps, true);
        try sink.writeAll("% prefill | ");
        try sink.writeAll(exactness_tag);
    }
}

fn writeJsonTo(sink: anytype, input: BannerInput, verified: ?VerifiedAutoTune) !void {
    const res = input.result;
    const hw = res.hardware;
    const br = res.breakdown;

    try sink.print("{{\"schema_version\":{d},\"model\":", .{schema_version});
    if (input.model_name) |model_name| {
        try writeJsonString(sink, model_name);
    } else {
        try sink.writeAll("null");
    }

    try sink.writeAll(",\"hardware\":{\"preset\":");
    if (hw.preset) |preset| {
        try writeJsonString(sink, preset.slug());
    } else {
        try sink.writeAll("null");
    }
    try sink.writeAll(",\"vendor\":");
    try writeJsonString(sink, hw.vendor.label());
    try sink.writeAll(",\"label\":");
    try writeJsonString(sink, if (hw.label.len > 0) hw.label else "Custom");
    try sink.print(",\"mem_bw_bytes_per_sec\":{d},\"mem_bw_gbps\":", .{hw.mem_bw_bytes_per_sec});
    try writeBandwidthFixed1Gbps(sink, hw.mem_bw_bytes_per_sec);
    try sink.print(",\"custom_bw_override\":{s}}}", .{boolStr(hw.custom_bw_override)});

    try sink.writeAll(",\"geometry\":{\"model_kind\":");
    try writeJsonString(sink, br.model_kind.label());
    try sink.print(
        ",\"context_len\":{d},\"avg_bpw_milli\":{d},\"dense_bytes\":{d},\"routed_expert_bytes\":{d}," ++
            "\"shared_expert_bytes\":{d},\"kv_read_bytes\":{d},\"overhead_bytes\":{d},\"active_bytes_per_token\":{d}}}",
        .{
            br.context_len,
            br.avg_bpw_milli,
            br.dense_bytes,
            br.routed_expert_bytes,
            br.shared_expert_bytes,
            br.kv_read_bytes,
            br.overhead_bytes,
            br.total_active_bytes,
        },
    );

    try sink.print(",\"roofline\":{{\"observed_tok_s_milli\":{d},\"observed_tok_s\":", .{res.observed_tok_s_milli});
    try writeMilliAsDeci(sink, res.observed_tok_s_milli);
    try sink.print(",\"roofline_tok_s_milli\":{d},\"roofline_tok_s\":", .{res.roofline_tok_s_milli});
    try writeMilliAsDeci(sink, res.roofline_tok_s_milli);
    try sink.print(",\"efficiency_bps\":{d},\"efficiency_pct\":", .{res.efficiency_bps});
    try writeUnsignedBpsAsPct1(sink, res.efficiency_bps);
    try sink.print(",\"efficiency_capped\":{s}}}", .{boolStr(res.efficiency_capped)});

    try writeResourceTelemetry(sink, input);

    try sink.writeAll(",\"auto_tune\":");
    if (verified) |at| {
        const base_hex = std.fmt.bytesToHex(at.baseline_sha256, .lower);
        const seal_hex = std.fmt.bytesToHex(at.receipt_seal_sha256, .lower);
        try sink.writeAll("{\"verified\":true,\"exactness_tag\":");
        try writeJsonString(sink, exactness_tag);
        try sink.writeAll(",\"profile_id\":");
        try writeJsonString(sink, at.profile_id);
        try sink.print(",\"decode_delta_bps\":{d},\"decode_delta_pct\":", .{at.decode_delta_bps});
        try writeSignedBpsAsPct1(sink, at.decode_delta_bps, false);
        try sink.print(",\"prefill_delta_bps\":{d},\"prefill_delta_pct\":", .{at.prefill_delta_bps});
        try writeSignedBpsAsPct1(sink, at.prefill_delta_bps, false);
        try sink.writeAll(",\"baseline_sha256\":");
        try writeJsonString(sink, &base_hex);
        try sink.writeAll(",\"receipt_seal_sha256\":");
        try writeJsonString(sink, &seal_hex);
        try sink.writeByte('}');
    } else {
        try sink.writeAll("null");
    }

    try sink.writeAll(",\"banner\":");
    try writeJsonBannerField(sink, input, verified);
    try sink.writeByte('}');
}

fn writeJsonBannerField(sink: anytype, input: BannerInput, verified: ?VerifiedAutoTune) !void {
    const JsonEscapingSink = struct {
        inner: @TypeOf(sink),

        pub fn writeAll(self: *@This(), bytes: []const u8) !void {
            try writeJsonStringContent(self.inner, bytes);
        }

        pub fn writeByte(self: *@This(), byte: u8) !void {
            const single = [_]u8{byte};
            try writeJsonStringContent(self.inner, &single);
        }

        pub fn print(self: *@This(), comptime fmt: []const u8, args: anytype) !void {
            var tmp: [64]u8 = undefined;
            const slice = std.fmt.bufPrint(&tmp, fmt, args) catch unreachable;
            try writeJsonStringContent(self.inner, slice);
        }
    };
    try sink.writeByte('"');
    var esc = JsonEscapingSink{ .inner = sink };
    try writeSingleLineTo(&esc, input, verified);
    try sink.writeByte('"');
}

fn writeResourceTelemetry(sink: anytype, input: BannerInput) !void {
    const res = input.result;
    try sink.print(",\"bandwidth_tok_s_milli\":{d},\"compute\":", .{res.bandwidth_tok_s_milli});
    if (res.compute) |m| {
        const peak = m.peak_flops_per_sec;
        try sink.print(
            "{{\"peak_flops_per_sec\":{d},\"peak_tflops\":{d}.{d:0>12}," ++
                "\"flops_per_token\":{d},\"compute_tok_s_milli\":{d},\"regime\":\"{s}\",",
            .{ peak, peak / 1_000_000_000_000, peak % 1_000_000_000_000, m.flops_per_token, m.compute_tok_s_milli, @tagName(m.regime) },
        );
        try sink.print(
            "\"arithmetic_intensity\":{{\"numerator\":{d},\"denominator\":{d}}}," ++
                "\"ridge_point\":{{\"numerator\":{d},\"denominator\":{d}}}}}",
            .{ m.arithmetic_intensity.numerator, m.arithmetic_intensity.denominator, m.ridge_point.numerator, m.ridge_point.denominator },
        );
    } else {
        try sink.writeAll("null");
    }
    try sink.writeAll(",\"cold_start\":");
    if (input.cold_start) |load| {
        const s = try cold_start.estimateColdStart(load);
        try sink.print(
            "{{\"state\":\"{s}\",\"checkpoint_bytes\":{d},\"loaded_bytes\":{d},\"remaining_bytes\":{d}," ++
                "\"storage_bw_bytes_per_sec\":",
            .{ @tagName(s.state), s.checkpoint_bytes, s.loaded_bytes, s.remaining_bytes },
        );
        try writeOptionalCount(sink, s.storage_bw_bytes_per_sec);
        try sink.writeAll(",\"eta_ms\":");
        try writeOptionalCount(sink, s.eta_ms);
        try sink.writeAll(",\"warning_tier\":");
        if (s.warning_tier) |tier| try writeJsonString(sink, @tagName(tier)) else try sink.writeAll("null");
        try sink.writeByte('}');
    } else {
        try sink.writeAll("null");
    }
}

fn writeOptionalCount(sink: anytype, value: ?u64) !void {
    if (value) |v| try sink.print("{d}", .{v}) else try sink.writeAll("null");
}
