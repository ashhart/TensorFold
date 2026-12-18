//! Exactness-sealed autotune profile receipt verification and roofline banner rendering for `tensorfold tune`.

const std = @import("std");
const tune_profile = @import("core").tune_profile;
const Allocator = std.mem.Allocator;

pub const max_receipt_bytes: usize = 256 * 1024;
pub const max_json_depth: usize = 128;
pub const max_entries: usize = 4096;
pub const max_gain_bps: u32 = 10_000;
pub const schema_version: u32 = 1;
const candidate_tag: u8 = 0xa1;
const backend_candidate_tag: u8 = 0xa2;
const max_concurrency: u16 = 64;

pub const SealStatus = enum {
    verified,
    unverified,
    mismatch,

    pub fn label(self: SealStatus) []const u8 {
        return switch (self) {
            .verified => "verified",
            .unverified => "unverified",
            .mismatch => "mismatch",
        };
    }
};

pub const SourceKind = enum {
    autotune_profile,
    device_profile,

    pub fn label(self: SourceKind) []const u8 {
        return switch (self) {
            .autotune_profile => "autotune_profile",
            .device_profile => "device_profile",
        };
    }
};

pub const RooflineMetrics = struct {
    achieved_gbps: f64,
    ceiling_gbps: f64,
};

pub const VerifiedSummary = struct {
    source: SourceKind,
    hardware: []u8,
    gain_bps: u32,
    decode_gain_bps: ?u32 = null,
    prefill_gain_bps: ?u32 = null,
    seal_sha256: [64]u8,
    winners_count: usize = 0,
    overrides_count: usize = 0,
    roofline_ceiling_pct: ?f64 = null,
    achieved_gbps: ?f64 = null,
    ceiling_gbps: ?f64 = null,

    pub fn deinit(self: *VerifiedSummary, a: Allocator) void {
        a.free(self.hardware);
        self.* = undefined;
    }
};

pub const Refusal = struct {
    status: SealStatus,
    reason: []const u8,
};

pub const ReceiptVerdict = union(enum) {
    sealed: VerifiedSummary,
    refused: Refusal,

    pub fn deinit(self: *ReceiptVerdict, a: Allocator) void {
        switch (self.*) {
            .sealed => |*s| s.deinit(a),
            .refused => {},
        }
    }
};

const CandidateMeta = struct {
    raw: u32,
    canonical_raw: u32,
    domain: u8,
    concurrency: u16,
};

/// Computes bounded silicon-ceiling utilization percentage matching core/verify_seal/hud.zig.
pub fn siliconCeilingPercent(achieved: f64, ceiling: f64) f64 {
    if (!std.math.isFinite(achieved) or !std.math.isFinite(ceiling)) return 0;
    if (achieved <= 0 or ceiling <= 0) return 0;
    if (achieved >= ceiling) return 100;
    return achieved / ceiling * 100;
}

/// Validates a 64-character lowercase hexadecimal SHA-256 digest string.
pub fn isLowerHex64(text: []const u8) bool {
    if (text.len != 64) return false;
    for (text) |c| switch (c) {
        '0'...'9', 'a'...'f' => {},
        else => return false,
    };
    return true;
}

/// Checks iterative string-aware JSON nesting depth up to `max_depth`.
pub fn checkJsonDepth(body: []const u8, max_depth: usize) bool {
    var depth: usize = 0;
    var in_str = false;
    var esc = false;
    for (body) |ch| {
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (ch == '\\') {
                esc = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        switch (ch) {
            '"' => in_str = true,
            '{', '[' => {
                depth += 1;
                if (depth > max_depth) return false;
            },
            '}', ']' => {
                if (depth == 0) return false;
                depth -= 1;
            },
            else => {},
        }
    }
    return !in_str and depth == 0;
}

fn decodeCandidateId(text: []const u8) ?CandidateMeta {
    if (text.len != 8) return null;
    var raw: u32 = 0;
    for (text) |c| {
        const digit: u32 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            else => return null,
        };
        raw = (raw << 4) | digit;
    }
    const tag: u8 = @intCast(raw >> 24);
    if (tag == candidate_tag) {
        if (raw & 0x00fc_0000 != 0) return null;
        if (((raw >> 8) & 0x7) > 6) return null;
        const conc: u16 = @intCast(((raw >> 11) & 0x7f) + 1);
        if (conc > max_concurrency) return null;
        return .{
            .raw = raw,
            .canonical_raw = raw,
            .domain = @intCast((raw >> 2) & 0x3),
            .concurrency = conc,
        };
    }
    if (tag == backend_candidate_tag) {
        if (raw & 0x0080_0000 != 0) return null;
        const horizon: u8 = @intCast((raw >> 4) & 31);
        if (horizon > 16) return null;
        const ktag: u8 = @intCast((raw >> 9) & 7);
        const kval: u8 = @intCast((raw >> 12) & 31);
        const valid_k = switch (ktag) {
            0 => kval == 0,
            1 => kval > 0 and kval <= 16 and std.math.isPowerOfTwo(kval),
            2 => kval > 0 and kval <= 31,
            3, 4 => kval > 0 and kval <= 16,
            else => false,
        };
        if (!valid_k) return null;
        const conc: u16 = @intCast(((raw >> 17) & 63) + 1);
        const dom: u8 = @intCast((raw >> 2) & 3);
        const chunk: u8 = @intCast(raw & 3);
        var canon = raw;
        if (ktag == 0 and horizon >= 1) {
            canon = (@as(u32, candidate_tag) << 24) |
                @as(u32, chunk) |
                (@as(u32, dom) << 2) |
                (@as(u32, horizon - 1) << 4) |
                (@as(u32, conc - 1) << 11);
        }
        return .{ .raw = raw, .canonical_raw = canon, .domain = dom, .concurrency = conc };
    }
    return null;
}

fn isBlacklistVerdict(text: []const u8) bool {
    return std.mem.eql(u8, text, "token_mismatch") or
        std.mem.eql(u8, text, "logit_bit_mismatch") or
        std.mem.eql(u8, text, "non_finite");
}

fn getStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn validateHardware(raw: []const u8) bool {
    return raw.len > 0 and std.unicode.utf8ValidateSlice(raw);
}

fn applyRoofline(summary: *VerifiedSummary, metrics: ?RooflineMetrics) bool {
    const m = metrics orelse return true;
    if (!std.math.isFinite(m.achieved_gbps) or !std.math.isFinite(m.ceiling_gbps)) return false;
    if (m.achieved_gbps <= 0 or m.ceiling_gbps <= 0) return false;
    summary.achieved_gbps = m.achieved_gbps;
    summary.ceiling_gbps = m.ceiling_gbps;
    summary.roofline_ceiling_pct = siliconCeilingPercent(m.achieved_gbps, m.ceiling_gbps);
    return true;
}

fn lowerHex64From(text: []const u8) ?[64]u8 {
    if (text.len != 64) return null;
    var out: [64]u8 = undefined;
    for (text, 0..) |ch, i| {
        if (ch >= '0' and ch <= '9') {
            out[i] = ch;
        } else if (ch >= 'a' and ch <= 'f') {
            out[i] = ch;
        } else if (ch >= 'A' and ch <= 'F') {
            out[i] = ch + ('a' - 'A');
        } else return null;
    }
    return out;
}

/// Evaluates an already-loaded `tune_profile.Profile` fail-closed before claiming any speedup.
pub fn fromDeviceProfile(
    a: Allocator,
    prof: tune_profile.Profile,
    hardware_override: ?[]const u8,
    metrics: ?RooflineMetrics,
) Allocator.Error!ReceiptVerdict {
    tune_profile.verifyProfile(prof, true) catch |e| {
        const st: SealStatus = if (e == error.OrderAffectingBlocked) .mismatch else .unverified;
        return .{ .refused = .{ .status = st, .reason = @errorName(e) } };
    };
    const seal = lowerHex64From(prof.baseline_logit_sha256) orelse
        return .{ .refused = .{ .status = .mismatch, .reason = "InvalidBaselineHash" } };
    if (prof.overrides.len == 0) return .{ .refused = .{ .status = .unverified, .reason = "NoOverrides" } };
    if (!(prof.median_gain_pct > 0.0)) return .{ .refused = .{ .status = .unverified, .reason = "NoMeasuredGain" } };
    if (prof.median_gain_pct > 100.0) return .{ .refused = .{ .status = .mismatch, .reason = "BadGain" } };
    const gain_bps: u32 = @intFromFloat(@floor(prof.median_gain_pct * 100.0));
    if (gain_bps == 0 or gain_bps > max_gain_bps) {
        return .{ .refused = .{ .status = .unverified, .reason = "NoMeasuredGain" } };
    }
    const hw_raw = hardware_override orelse prof.device_fingerprint;
    if (!validateHardware(hw_raw)) return .{ .refused = .{ .status = .unverified, .reason = "InvalidHardware" } };
    var summary: VerifiedSummary = .{
        .source = .device_profile,
        .hardware = try a.dupe(u8, hw_raw),
        .gain_bps = gain_bps,
        .seal_sha256 = seal,
        .overrides_count = prof.overrides.len,
    };
    if (!applyRoofline(&summary, metrics)) {
        summary.deinit(a);
        return .{ .refused = .{ .status = .unverified, .reason = "InvalidRoofline" } };
    }
    return .{ .sealed = summary };
}

fn verifyAutotuneObject(
    a: Allocator,
    obj: std.json.ObjectMap,
    hardware_override: ?[]const u8,
    metrics: ?RooflineMetrics,
) Allocator.Error!ReceiptVerdict {
    const schema_v = obj.get("schema") orelse return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
    if (schema_v != .integer or schema_v.integer != schema_version) {
        return .{ .refused = .{ .status = .unverified, .reason = "UnsupportedSchema" } };
    }
    const hw = getStr(obj, "hw") orelse return .{ .refused = .{ .status = .unverified, .reason = "InvalidDigest" } };
    const model = getStr(obj, "model") orelse return .{ .refused = .{ .status = .unverified, .reason = "InvalidDigest" } };
    const binary = getStr(obj, "binary") orelse return .{ .refused = .{ .status = .unverified, .reason = "InvalidDigest" } };
    if (!isLowerHex64(hw) or !isLowerHex64(model) or !isLowerHex64(binary)) {
        return .{ .refused = .{ .status = .mismatch, .reason = "InvalidDigest" } };
    }
    const poisoned_v = obj.get("poisoned") orelse return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
    if (poisoned_v != .bool) return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
    if (poisoned_v.bool) return .{ .refused = .{ .status = .mismatch, .reason = "ProfilePoisoned" } };

    const bl_v = obj.get("blacklisted") orelse return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
    const win_v = obj.get("winners") orelse return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
    if (bl_v != .array or win_v != .array) return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
    if (bl_v.array.items.len > max_entries or win_v.array.items.len > max_entries) {
        return .{ .refused = .{ .status = .unverified, .reason = "TooManyEntries" } };
    }

    var bl_raws: std.ArrayList(u32) = .empty;
    defer bl_raws.deinit(a);
    var bl_canon: std.ArrayList(u32) = .empty;
    defer bl_canon.deinit(a);
    for (bl_v.array.items) |item| {
        if (item != .object) return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
        const id_s = getStr(item.object, "id") orelse return .{ .refused = .{ .status = .unverified, .reason = "BadCandidateId" } };
        const verd = getStr(item.object, "verdict") orelse return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
        const meta = decodeCandidateId(id_s) orelse return .{ .refused = .{ .status = .unverified, .reason = "BadCandidateId" } };
        if (!isBlacklistVerdict(verd)) return .{ .refused = .{ .status = .unverified, .reason = "InvalidBlacklistVerdict" } };
        for (bl_raws.items) |old| if (old == meta.raw) return .{ .refused = .{ .status = .unverified, .reason = "DuplicateBlacklist" } };
        try bl_raws.append(a, meta.raw);
        try bl_canon.append(a, meta.canonical_raw);
    }

    if (win_v.array.items.len == 0) return .{ .refused = .{ .status = .unverified, .reason = "NoSealedWinner" } };
    var seen_buckets: std.ArrayList(u32) = .empty;
    defer seen_buckets.deinit(a);
    var best_gain: u32 = 0;
    var best_seal: [64]u8 = undefined;
    for (win_v.array.items) |item| {
        if (item != .object) return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
        const id_s = getStr(item.object, "id") orelse return .{ .refused = .{ .status = .unverified, .reason = "BadCandidateId" } };
        const meta = decodeCandidateId(id_s) orelse return .{ .refused = .{ .status = .unverified, .reason = "BadCandidateId" } };
        const ver_v = item.object.get("verified") orelse return .{ .refused = .{ .status = .unverified, .reason = "UnverifiedWinner" } };
        if (ver_v != .bool) return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
        if (!ver_v.bool) return .{ .refused = .{ .status = .unverified, .reason = "UnverifiedWinner" } };
        const ref_s = getStr(item.object, "reference") orelse return .{ .refused = .{ .status = .mismatch, .reason = "InvalidDigest" } };
        const cand_s = getStr(item.object, "candidate") orelse return .{ .refused = .{ .status = .mismatch, .reason = "InvalidDigest" } };
        if (!isLowerHex64(ref_s) or !isLowerHex64(cand_s)) {
            return .{ .refused = .{ .status = .mismatch, .reason = "InvalidDigest" } };
        }
        if (!std.mem.eql(u8, ref_s, cand_s)) {
            return .{ .refused = .{ .status = .mismatch, .reason = "SealMismatch" } };
        }
        const gain_v = item.object.get("gain_bps") orelse return .{ .refused = .{ .status = .unverified, .reason = "BadGain" } };
        if (gain_v != .integer or gain_v.integer <= 0 or gain_v.integer > max_gain_bps) {
            return .{ .refused = .{ .status = .mismatch, .reason = "BadGain" } };
        }
        for (bl_canon.items) |bc| if (bc == meta.canonical_raw) {
            return .{ .refused = .{ .status = .mismatch, .reason = "BlacklistedWinner" } };
        };
        const bucket_key: u32 = (@as(u32, meta.domain) << 16) | meta.concurrency;
        for (seen_buckets.items) |prev| if (prev == bucket_key) {
            return .{ .refused = .{ .status = .unverified, .reason = "DuplicateWinnerBucket" } };
        };
        try seen_buckets.append(a, bucket_key);
        const g: u32 = @intCast(gain_v.integer);
        if (g > best_gain) {
            best_gain = g;
            @memcpy(&best_seal, ref_s);
        }
    }

    const hw_raw = hardware_override orelse hw[0..12];
    if (!validateHardware(hw_raw)) return .{ .refused = .{ .status = .unverified, .reason = "InvalidHardware" } };
    var summary: VerifiedSummary = .{
        .source = .autotune_profile,
        .hardware = try a.dupe(u8, hw_raw),
        .gain_bps = best_gain,
        .seal_sha256 = best_seal,
        .winners_count = win_v.array.items.len,
    };
    if (!applyRoofline(&summary, metrics)) {
        summary.deinit(a);
        return .{ .refused = .{ .status = .unverified, .reason = "InvalidRoofline" } };
    }
    return .{ .sealed = summary };
}

/// Parses and verifies either an Autopilot profile JSON or a device tune profile JSON fail-closed.
pub fn verifyReceiptBytes(
    a: Allocator,
    bytes: []const u8,
    hardware_override: ?[]const u8,
    metrics: ?RooflineMetrics,
) Allocator.Error!ReceiptVerdict {
    if (!checkJsonDepth(bytes, max_json_depth)) {
        return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
    }
    const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } },
    };
    defer parsed.deinit();
    if (parsed.value != .object) return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
    const obj = parsed.value.object;
    if (obj.get("schema") != null) return verifyAutotuneObject(a, obj, hardware_override, metrics);
    if (obj.get("schema_version") != null) {
        var prof = tune_profile.parseJson(a, bytes) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return .{ .refused = .{ .status = .unverified, .reason = @errorName(e) } },
        };
        defer prof.deinit(a);
        return fromDeviceProfile(a, prof, hardware_override, metrics);
    }
    return .{ .refused = .{ .status = .unverified, .reason = "MalformedJson" } };
}

/// Reads and verifies a profile receipt file from disk fail-closed.
pub fn verifyReceiptPath(
    a: Allocator,
    io: std.Io,
    path: []const u8,
    hardware_override: ?[]const u8,
    metrics: ?RooflineMetrics,
) Allocator.Error!ReceiptVerdict {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_receipt_bytes)) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .refused = .{ .status = .unverified, .reason = @errorName(e) } },
    };
    defer a.free(bytes);
    return verifyReceiptBytes(a, bytes, hardware_override, metrics);
}

fn writeEscaped(w: *std.Io.Writer, text: []const u8) !void {
    const hex = "0123456789abcdef";
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        if (c < 0x80) {
            switch (c) {
                '"' => try w.writeAll("\\\""),
                '\\' => try w.writeAll("\\\\"),
                '\n' => try w.writeAll("\\n"),
                '\r' => try w.writeAll("\\r"),
                '\t' => try w.writeAll("\\t"),
                0x08 => try w.writeAll("\\b"),
                0x0c => try w.writeAll("\\f"),
                else => if (c < 0x20 or c == 0x7f) {
                    try w.writeAll(&.{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 15] });
                } else try w.writeByte(c),
            }
            i += 1;
            continue;
        }
        const seq_len = std.unicode.utf8ByteSequenceLength(c) catch 0;
        if (seq_len >= 2 and i + seq_len <= text.len and (std.unicode.utf8Decode(text[i .. i + seq_len]) catch null) != null) {
            try w.writeAll(text[i .. i + seq_len]);
            i += seq_len;
        } else {
            try w.writeAll("\xef\xbf\xbd");
            i += 1;
        }
    }
}

fn writeBpsPercent(w: *std.Io.Writer, bps: u32) !void {
    try w.print("{d}.{d}", .{ bps / 100, (bps % 100) / 10 });
}

/// Formats a verified exactness-sealed banner matching core/autotune/banner.zig conventions.
pub fn writeVerifiedBanner(w: *std.Io.Writer, s: VerifiedSummary) !void {
    try w.writeAll("Auto-tuned for ");
    try writeEscaped(w, s.hardware);
    if (s.decode_gain_bps != null and s.prefill_gain_bps != null) {
        try w.writeAll(" (+");
        try writeBpsPercent(w, s.decode_gain_bps.?);
        try w.writeAll("% decode, +");
        try writeBpsPercent(w, s.prefill_gain_bps.?);
        try w.writeAll("% prefill, SHA-256 exact)");
    } else if (s.source == .autotune_profile) {
        try w.writeAll(" (+");
        try writeBpsPercent(w, s.gain_bps);
        try w.writeAll("% verified speedup, SHA-256 exact)");
    } else {
        try w.writeAll(" (+");
        try writeBpsPercent(w, s.gain_bps);
        try w.writeAll("% median, SHA-256 exact)");
    }
    if (s.roofline_ceiling_pct) |pct| {
        try w.print(" | ceiling={d:.1}%", .{pct});
        if (s.achieved_gbps != null and s.ceiling_gbps != null) {
            try w.print(" ({d:.1}/{d:.1} GB/s)", .{ s.achieved_gbps.?, s.ceiling_gbps.? });
        }
    }
    try w.print(" | seal={s}", .{s.seal_sha256[0..12]});
}

/// Formats a strict JSON summary document; unsealed verdicts emit null gains and never claim speedups.
pub fn formatSummaryJson(a: Allocator, v: ReceiptVerdict, path: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    switch (v) {
        .sealed => |s| {
            var banner_buf: std.Io.Writer.Allocating = .init(a);
            defer banner_buf.deinit();
            try writeVerifiedBanner(&banner_buf.writer, s);
            try w.print("{{\"schema_version\":{d},\"sealed\":true,\"seal_status\":\"verified\",\"exactness\":\"SHA-256 exact\",\"source\":\"{s}\",\"path\":\"", .{
                schema_version, s.source.label(),
            });
            try writeEscaped(w, path);
            try w.writeAll("\",\"hardware\":\"");
            try writeEscaped(w, s.hardware);
            try w.writeAll("\",\"verified_gain_percent\":");
            try writeBpsPercent(w, s.gain_bps);
            try w.print(",\"exactness_seal_sha256\":\"{s}\",\"roofline_ceiling_pct\":", .{&s.seal_sha256});
            if (s.roofline_ceiling_pct) |pct| {
                try w.print("{d:.1}", .{pct});
            } else try w.writeAll("null");
            try w.writeAll(",\"banner\":\"");
            try writeEscaped(w, banner_buf.written());
            try w.writeAll("\"}");
        },
        .refused => |r| {
            try w.print("{{\"schema_version\":{d},\"sealed\":false,\"seal_status\":\"{s}\",\"exactness\":\"unsealed\",\"reason\":\"", .{
                schema_version, r.status.label(),
            });
            try writeEscaped(w, r.reason);
            try w.writeAll("\",\"path\":\"");
            try writeEscaped(w, path);
            try w.writeAll("\",\"verified_gain_percent\":null,\"exactness_seal_sha256\":null,\"roofline_ceiling_pct\":null,\"banner\":null}");
        },
    }
    return out.toOwnedSlice();
}
