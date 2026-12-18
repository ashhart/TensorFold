//! Optional /v1/status roofline, exactness-seal, and autotune receipt parsing and rendering for `tensorfold top`.

const std = @import("std");
const render = @import("top_hud_render.zig");
const Allocator = std.mem.Allocator;

const ansi_reset = "\x1b[0m";
const ansi_bold = "\x1b[1m";
const ansi_cyan = "\x1b[36m";
const ansi_green = "\x1b[32m";
const ansi_yellow = "\x1b[33m";
const ansi_red = "\x1b[31m";

pub const SealState = enum {
    unverified,
    verified,
    mismatch,

    pub fn label(self: SealState) []const u8 {
        return @tagName(self);
    }
};

pub const State = struct {
    silicon_ceiling_pct: ?f64 = null,
    bandwidth_gbps: ?f64 = null,
    ceiling_gbps: ?f64 = null,
    seal_status: SealState = .unverified,
    seal_sha256: ?[64]u8 = null,
    autotune_verified: bool = false,
    autotune_refused: bool = false,
    autotune_state: []u8 = &.{},
    autotune_hardware: []u8 = &.{},
    decode_gain_pct: ?f64 = null,
    prefill_gain_pct: ?f64 = null,
    verified_speedup_pct: ?f64 = null,
    candidates_tested: ?u64 = null,
    candidates_blacklisted: ?u64 = null,
    candidates_promoted: ?u64 = null,

    pub fn deinit(self: *State, a: Allocator) void {
        if (self.autotune_state.len > 0) a.free(self.autotune_state);
        if (self.autotune_hardware.len > 0) a.free(self.autotune_hardware);
        self.autotune_state = &.{};
        self.autotune_hardware = &.{};
    }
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

fn replaceOptOwned(a: Allocator, slot: *[]u8, raw: []const u8) Allocator.Error!void {
    const clean = try render.sanitizeText(a, raw);
    if (slot.*.len > 0) a.free(slot.*);
    slot.* = clean;
}

fn jsonU64(val: ?std.json.Value) ?u64 {
    return switch (val orelse return null) {
        .integer => |n| if (n >= 0) @intCast(n) else null,
        .float => |f| if (std.math.isFinite(f) and f >= 0 and f <= 9.0e18) @intFromFloat(f) else null,
        else => null,
    };
}

fn jsonPosU64(val: ?std.json.Value) ?u64 {
    const n = jsonU64(val) orelse return null;
    return if (n > 0) n else null;
}

fn jsonFiniteNonNeg(val: ?std.json.Value) ?f64 {
    const f: f64 = switch (val orelse return null) {
        .float => |x| x,
        .integer => |n| @floatFromInt(n),
        else => return null,
    };
    return if (std.math.isFinite(f) and f >= 0) f else null;
}

fn jsonGainPct(obj: std.json.ObjectMap, pct_keys: []const []const u8, bps_key: []const u8) ?f64 {
    for (pct_keys) |k| {
        if (jsonFiniteNonNeg(obj.get(k))) |v| {
            return if (v <= 100.0) v else null;
        }
    }
    if (jsonU64(obj.get(bps_key))) |bps| {
        if (bps <= 10_000) return @as(f64, @floatFromInt(bps)) / 100.0;
    }
    return null;
}

fn parseSealTag(val: ?std.json.Value) ?SealState {
    const v = val orelse return null;
    if (v != .string) return null;
    const s = v.string;
    if (std.ascii.eqlIgnoreCase(s, "verified") or std.ascii.eqlIgnoreCase(s, "exact") or
        std.ascii.eqlIgnoreCase(s, "pass") or std.mem.eql(u8, s, "SHA-256 exact")) return .verified;
    if (std.ascii.eqlIgnoreCase(s, "mismatch") or std.ascii.eqlIgnoreCase(s, "failed") or
        std.ascii.eqlIgnoreCase(s, "fail") or std.ascii.eqlIgnoreCase(s, "drift")) return .mismatch;
    if (std.ascii.eqlIgnoreCase(s, "unverified") or std.ascii.eqlIgnoreCase(s, "unsealed") or
        std.ascii.eqlIgnoreCase(s, "pending")) return .unverified;
    return null;
}

fn parseRooflineBlock(snap: *render.Snapshot, obj: std.json.ObjectMap) void {
    const st = &snap.roofline;
    for ([_][]const u8{ "silicon_ceiling_pct", "bandwidth_percent", "bw_pct" }) |k| {
        if (jsonFiniteNonNeg(obj.get(k))) |pct| {
            st.silicon_ceiling_pct = @min(100.0, pct);
            break;
        }
    }
    const bw_bps = jsonFiniteNonNeg(obj.get("bandwidth_bytes_per_second"));
    const ceil_bps = jsonFiniteNonNeg(obj.get("silicon_ceiling_bytes_per_second"));
    if (bw_bps != null and ceil_bps != null and ceil_bps.? > 0) {
        st.bandwidth_gbps = bw_bps.? / 1e9;
        st.ceiling_gbps = ceil_bps.? / 1e9;
        if (st.silicon_ceiling_pct == null) st.silicon_ceiling_pct = siliconCeilingPercent(bw_bps.?, ceil_bps.?);
    }
    const bw_g = jsonFiniteNonNeg(obj.get("bandwidth_gbps")) orelse jsonFiniteNonNeg(obj.get("achieved_gbs"));
    const ceil_g = jsonFiniteNonNeg(obj.get("silicon_ceiling_gbps")) orelse jsonFiniteNonNeg(obj.get("ceiling_gbs"));
    if (bw_g != null and ceil_g != null and ceil_g.? > 0) {
        st.bandwidth_gbps = bw_g;
        st.ceiling_gbps = ceil_g;
        if (st.silicon_ceiling_pct == null) st.silicon_ceiling_pct = siliconCeilingPercent(bw_g.?, ceil_g.?);
    }
    if (parseSealTag(obj.get("seal_status"))) |tag| {
        if (tag == .mismatch) {
            st.seal_status = .mismatch;
            snap.exact_status = .failed;
            clearAutotuneGains(st, true);
        } else if (tag == .verified and st.seal_status != .mismatch and snap.exact_status != .failed) {
            st.seal_status = .verified;
            if (snap.exact_status == .unverified) snap.exact_status = .verified;
        }
    }
    for ([_][]const u8{ "exactness_seal_sha256", "seal_sha256", "receipt_sha256" }) |k| {
        if (obj.get(k)) |v| if (v == .string and isLowerHex64(v.string)) {
            var digest: [64]u8 = undefined;
            @memcpy(&digest, v.string);
            st.seal_sha256 = digest;
            break;
        };
    }
}

fn clearAutotuneGains(st: *State, refused: bool) void {
    st.autotune_verified = false;
    st.decode_gain_pct = null;
    st.prefill_gain_pct = null;
    st.verified_speedup_pct = null;
    if (refused) st.autotune_refused = true;
}

fn parseAutotuneBlock(a: Allocator, snap: *render.Snapshot, obj: std.json.ObjectMap) Allocator.Error!void {
    const st = &snap.roofline;
    if (obj.get("state")) |v| if (v == .string and v.string.len > 0) try replaceOptOwned(a, &st.autotune_state, v.string);
    if (obj.get("hardware")) |v| if (v == .string and v.string.len > 0) try replaceOptOwned(a, &st.autotune_hardware, v.string);
    if (jsonU64(obj.get("candidates_tested"))) |n| st.candidates_tested = n;
    if (jsonU64(obj.get("candidates_blacklisted"))) |n| st.candidates_blacklisted = n;
    if (jsonU64(obj.get("candidates_promoted"))) |n| st.candidates_promoted = n;

    const dec_gain = jsonGainPct(obj, &.{ "decode_gain_percent", "decode_gain_pct" }, "decode_gain_bps");
    const pre_gain = jsonGainPct(obj, &.{ "prefill_gain_percent", "prefill_gain_pct" }, "prefill_gain_bps");
    const spd_gain = jsonGainPct(obj, &.{ "verified_speedup_percent", "median_gain_pct", "verified_gain_percent" }, "gain_bps");
    const has_claimed_gain = (dec_gain orelse 0) > 0 or (pre_gain orelse 0) > 0 or (spd_gain orelse 0) > 0;

    var poisoned = false;
    if (obj.get("poisoned")) |v| if (v != .bool or v.bool) {
        poisoned = true;
    };
    var mismatch = poisoned;
    var explicit_false = false;
    for ([_][]const u8{ "verified", "sealed", "exact_verified" }) |k| {
        if (obj.get(k)) |v| if (v != .bool or !v.bool) {
            explicit_false = true;
        };
    }

    var exactness_banner_ok = false;
    if (obj.get("exactness")) |v| {
        if (v == .string) {
            if (std.mem.eql(u8, v.string, "SHA-256 exact")) {
                exactness_banner_ok = true;
            } else if (parseSealTag(v)) |tag| {
                if (tag == .mismatch) mismatch = true;
                if (tag == .unverified) explicit_false = true;
            }
        }
    }
    if (obj.get("seal_status")) |v| {
        if (parseSealTag(v)) |tag| {
            if (tag == .mismatch) mismatch = true;
            if (tag == .unverified) explicit_false = true;
        } else explicit_false = true;
    }

    var seal_key_seen = false;
    var seal_digest_ok = false;
    var digest_buf: [64]u8 = undefined;
    for ([_][]const u8{ "exactness_seal_sha256", "seal_sha256", "receipt_sha256" }) |k| {
        if (obj.get(k)) |v| {
            seal_key_seen = true;
            if (v == .string and isLowerHex64(v.string)) {
                @memcpy(&digest_buf, v.string);
                seal_digest_ok = true;
            } else if (v == .null) {
                explicit_false = true;
            } else {
                mismatch = true;
            }
            break;
        }
    }

    const ref_v = obj.get("reference");
    const cand_v = obj.get("candidate");
    if (ref_v != null or cand_v != null) {
        seal_key_seen = true;
        const rs = if (ref_v) |v| (if (v == .string) v.string else null) else null;
        const cs = if (cand_v) |v| (if (v == .string) v.string else null) else null;
        if (rs == null or cs == null or !isLowerHex64(rs.?) or !isLowerHex64(cs.?) or !std.mem.eql(u8, rs.?, cs.?)) {
            mismatch = true;
            seal_digest_ok = false;
        } else {
            @memcpy(&digest_buf, rs.?);
            seal_digest_ok = true;
        }
    }

    if (mismatch) {
        st.seal_status = .mismatch;
        snap.exact_status = .failed;
        clearAutotuneGains(st, true);
        return;
    }

    const sealed_proof = !explicit_false and snap.exact_status != .failed and st.seal_status != .mismatch and
        (seal_digest_ok or (!seal_key_seen and exactness_banner_ok));
    if (sealed_proof) {
        st.seal_status = .verified;
        if (seal_digest_ok) st.seal_sha256 = digest_buf;
        if (snap.exact_status == .unverified) snap.exact_status = .verified;
        st.decode_gain_pct = dec_gain;
        st.prefill_gain_pct = pre_gain;
        st.verified_speedup_pct = spd_gain;
        st.autotune_verified = has_claimed_gain;
        st.autotune_refused = false;
    } else if (has_claimed_gain or explicit_false) {
        clearAutotuneGains(st, has_claimed_gain);
    }
}

/// Parses optional roofline and autotune fields from a `/health` or `/v1/status` JSON object.
pub fn parseOptionalObject(a: Allocator, snap: *render.Snapshot, root: std.json.ObjectMap) Allocator.Error!void {
    parseRooflineBlock(snap, root);
    for ([_][]const u8{ "roofline", "speed_hud", "verify_seal" }) |k| {
        if (root.get(k)) |v| if (v == .object) parseRooflineBlock(snap, v.object);
    }
    var has_top_autotune = false;
    for ([_][]const u8{ "decode_gain_percent", "prefill_gain_percent", "verified_speedup_percent", "exactness_seal_sha256", "candidates_promoted", "poisoned" }) |k| {
        if (root.get(k) != null) {
            has_top_autotune = true;
            break;
        }
    }
    if (has_top_autotune) try parseAutotuneBlock(a, snap, root);
    for ([_][]const u8{ "autotune", "autopilot" }) |k| {
        if (root.get(k)) |v| if (v == .object) try parseAutotuneBlock(a, snap, v.object);
    }
    if (snap.exact_status == .failed) {
        snap.roofline.seal_status = .mismatch;
        clearAutotuneGains(&snap.roofline, snap.roofline.autotune_refused);
    }
}

/// Parses optional `/v1/status` JSON into `snap` with bounded nesting depth and zero breaking changes when absent.
pub fn parseStatusJson(a: Allocator, snap: *render.Snapshot, body: []const u8) Allocator.Error!bool {
    if (!render.checkJsonDepth(body, render.max_json_depth)) return false;
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const root = parsed.value.object;
    snap.status_ok = true;

    if (render.isUnknown(snap.model)) if (root.get("model")) |v| if (v == .string and v.string.len > 0) {
        try render.replaceOwned(a, &snap.model, v.string);
    };
    if (render.isUnknown(snap.format)) {
        for ([_][]const u8{ "quant_format", "format" }) |k| {
            if (root.get(k)) |v| if (v == .string) {
                const norm = render.normalizeFormat(v.string);
                if (!render.isUnknown(norm)) {
                    try render.replaceOwned(a, &snap.format, norm);
                    break;
                }
            };
        }
    }
    if (root.get("decode")) |dv| if (dv == .object) {
        if (snap.decode_tok_s == null) snap.decode_tok_s = jsonFiniteNonNeg(dv.object.get("tok_s"));
        if (snap.draft_acceptance_pct == null) if (jsonFiniteNonNeg(dv.object.get("spec_accept_ratio"))) |r| {
            snap.draft_acceptance_pct = @min(100.0, r * 100.0);
        };
    };
    if (root.get("ttft")) |tv| if (tv == .object) {
        if (snap.prefill_tok_s == null) snap.prefill_tok_s = jsonFiniteNonNeg(tv.object.get("effective_prefill_tok_s"));
        if (snap.prefix_cache_hit_pct == null) if (jsonFiniteNonNeg(tv.object.get("cache_hit_pct"))) |p| {
            snap.prefix_cache_hit_pct = @min(100.0, p);
        };
        if (snap.cache_restore_ms == null) snap.cache_restore_ms = jsonFiniteNonNeg(tv.object.get("cache_restore_ms"));
        if (snap.attention_ms == null) snap.attention_ms = jsonFiniteNonNeg(tv.object.get("prefill_compute_ms"));
    };
    if (root.get("residency")) |rv| if (rv == .object) {
        if (snap.memory_used_bytes == null) snap.memory_used_bytes = jsonPosU64(rv.object.get("vram_used_bytes"));
        if (snap.memory_limit_bytes == null) snap.memory_limit_bytes = jsonPosU64(rv.object.get("vram_cap_bytes"));
    };
    if (root.get("exactness")) |ev| if (ev == .object) {
        if (ev.object.get("status")) |sv| if (sv == .string) {
            if (std.mem.eql(u8, sv.string, "bit_exact_default") and snap.exact_status == .unverified) {
                snap.exact_status = .verified;
            } else if (parseSealTag(sv)) |tag| {
                if (tag == .mismatch) {
                    snap.exact_status = .failed;
                    snap.roofline.seal_status = .mismatch;
                }
            }
        };
    };
    try parseOptionalObject(a, snap, root);
    return true;
}

/// Computes effective fail-closed exactness seal state across all telemetry endpoints.
pub fn effectiveSeal(snap: render.Snapshot) SealState {
    if (snap.exact_status == .failed or snap.roofline.seal_status == .mismatch) return .mismatch;
    if (snap.roofline.seal_status == .verified or snap.exact_status == .verified) return .verified;
    return .unverified;
}

fn writeStyled(w: *std.Io.Writer, color: bool, code: []const u8, text: []const u8) !void {
    if (color) try w.writeAll(code);
    try w.writeAll(text);
    if (color) try w.writeAll(ansi_reset);
}

/// Renders the compact live Silicon Ceiling % + Exactness Seal + Auto-Tuned Receipt line in `tensorfold top`.
pub fn renderLine(w: *std.Io.Writer, snap: render.Snapshot, color: bool) !void {
    const r = snap.roofline;
    const seal = effectiveSeal(snap);
    try w.writeAll("  Roofline: Ceiling ");
    if (r.silicon_ceiling_pct) |pct| {
        if (std.math.isFinite(pct)) {
            var pbuf: [24]u8 = undefined;
            const txt = std.fmt.bufPrint(&pbuf, "{d:.1}%", .{@min(100.0, @max(0.0, pct))}) catch "n/a";
            const code = if (pct >= 75.0) ansi_bold ++ ansi_green else if (pct >= 40.0) ansi_yellow else ansi_cyan;
            try writeStyled(w, color, code, txt);
        } else try w.writeAll("n/a");
    } else try w.writeAll("n/a");

    try w.writeAll("   Seal ");
    var sbuf: [32]u8 = undefined;
    const seal_txt: []const u8 = switch (seal) {
        .verified => if (r.seal_sha256) |sha|
            std.fmt.bufPrint(&sbuf, "[VERIFIED:{s}]", .{sha[0..12]}) catch "[VERIFIED]"
        else
            "[VERIFIED]",
        .unverified => "[UNVERIFIED]",
        .mismatch => "[MISMATCH]",
    };
    const seal_code = ([_][]const u8{ ansi_yellow, ansi_bold ++ ansi_green, ansi_bold ++ ansi_red })[@backingInt(seal)];
    try writeStyled(w, color, seal_code, seal_txt);

    try w.writeAll("   Tune ");
    const allow_gain = seal == .verified and r.autotune_verified;
    if (allow_gain) {
        if (color) try w.writeAll(ansi_green);
        if (r.decode_gain_pct != null and r.prefill_gain_pct != null and
            std.math.isFinite(r.decode_gain_pct.?) and std.math.isFinite(r.prefill_gain_pct.?))
        {
            try w.print("+{d:.1}% dec / +{d:.1}% pre", .{ r.decode_gain_pct.?, r.prefill_gain_pct.? });
        } else if (r.decode_gain_pct != null and std.math.isFinite(r.decode_gain_pct.?)) {
            try w.print("+{d:.1}% dec", .{r.decode_gain_pct.?});
        } else if (r.prefill_gain_pct != null and std.math.isFinite(r.prefill_gain_pct.?)) {
            try w.print("+{d:.1}% pre", .{r.prefill_gain_pct.?});
        } else if (r.verified_speedup_pct != null and std.math.isFinite(r.verified_speedup_pct.?)) {
            try w.print("+{d:.1}% verified", .{r.verified_speedup_pct.?});
        } else try w.writeAll("stock");
        if (r.autotune_hardware.len > 0) try w.print(" ({s})", .{r.autotune_hardware});
        if (color) try w.writeAll(ansi_reset);
    } else if (seal == .mismatch or r.autotune_refused) {
        try writeStyled(w, color, ansi_red, "unsealed (refused)");
    } else if (r.autotune_state.len > 0) {
        try w.print("{s} (stock)", .{r.autotune_state});
    } else {
        try w.writeAll("stock");
    }
    try w.writeByte('\n');
}

fn checkOptFinite(val: ?f64) render.RenderError!void {
    if (val) |v| if (!std.math.isFinite(v)) return error.NonFiniteFloat;
}

fn writeOptF64(w: *std.Io.Writer, val: ?f64) render.RenderError!void {
    const v = val orelse return w.writeAll("null") catch return error.WriteFailed;
    if (!std.math.isFinite(v)) return error.NonFiniteFloat;
    w.print("{d:.4}", .{v}) catch return error.WriteFailed;
}

fn writeOptStr(w: *std.Io.Writer, text: []const u8) render.RenderError!void {
    if (text.len == 0) return w.writeAll("null") catch return error.WriteFailed;
    try render.writeJsonString(w, text);
}

fn writeJsonF64Key(w: *std.Io.Writer, prefix: []const u8, val: ?f64) render.RenderError!void {
    w.writeAll(prefix) catch return error.WriteFailed;
    try writeOptF64(w, val);
}

/// Appends additive `"roofline"` and `"autotune"` objects to `tensorfold top --json` fail-closed.
pub fn writeJsonFields(w: *std.Io.Writer, snap: render.Snapshot) render.RenderError!void {
    const r = snap.roofline;
    for ([_]?f64{ r.silicon_ceiling_pct, r.bandwidth_gbps, r.ceiling_gbps, r.decode_gain_pct, r.prefill_gain_pct, r.verified_speedup_pct }) |v| try checkOptFinite(v);
    const seal = effectiveSeal(snap);
    const allow_gain = seal == .verified and r.autotune_verified;
    try writeJsonF64Key(w, ",\"roofline\":{\"silicon_ceiling_pct\":", r.silicon_ceiling_pct);
    try writeJsonF64Key(w, ",\"bandwidth_gbps\":", r.bandwidth_gbps);
    try writeJsonF64Key(w, ",\"ceiling_gbps\":", r.ceiling_gbps);
    w.print(",\"seal_status\":\"{s}\",\"seal_sha256\":", .{seal.label()}) catch return error.WriteFailed;
    if (seal == .verified and r.seal_sha256 != null) try render.writeJsonString(w, &r.seal_sha256.?) else w.writeAll("null") catch return error.WriteFailed;
    w.print("}},\"autotune\":{{\"verified\":{s},\"refused\":{s},\"state\":", .{
        if (allow_gain) "true" else "false",
        if (!allow_gain and (seal == .mismatch or r.autotune_refused)) "true" else "false",
    }) catch return error.WriteFailed;
    try writeOptStr(w, r.autotune_state);
    w.writeAll(",\"hardware\":") catch return error.WriteFailed;
    try writeOptStr(w, r.autotune_hardware);
    try writeJsonF64Key(w, ",\"decode_gain_pct\":", if (allow_gain) r.decode_gain_pct else null);
    try writeJsonF64Key(w, ",\"prefill_gain_pct\":", if (allow_gain) r.prefill_gain_pct else null);
    try writeJsonF64Key(w, ",\"verified_speedup_pct\":", if (allow_gain) r.verified_speedup_pct else null);
    w.writeByte('}') catch return error.WriteFailed;
}

test "top HUD roofline: parses sealed /v1/status roofline and autotune fields cleanly" {
    const a = std.testing.allocator;
    const seal_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const status_body =
        "{\"schema_version\":1,\"model\":\"Qwen3-32B\",\"quant_format\":\"TFQ\"," ++
        "\"roofline\":{\"bandwidth_bytes_per_second\":660000000000,\"silicon_ceiling_bytes_per_second\":800000000000,\"seal_status\":\"verified\"}," ++
        "\"autotune\":{\"state\":\"idle\",\"hardware\":\"M4 Max\",\"decode_gain_percent\":4.5,\"prefill_gain_percent\":6.2," ++
        "\"exactness\":\"SHA-256 exact\",\"exactness_seal_sha256\":\"" ++ seal_hex ++ "\"}}";

    var snap = try render.Snapshot.initEmpty(a);
    defer snap.deinit(a);
    try std.testing.expect(try parseStatusJson(a, &snap, status_body));
    try std.testing.expect(snap.status_ok);
    try std.testing.expectApproxEqAbs(@as(f64, 82.5), snap.roofline.silicon_ceiling_pct.?, 0.01);
    try std.testing.expectEqual(SealState.verified, effectiveSeal(snap));
    try std.testing.expect(snap.roofline.autotune_verified);
    try std.testing.expectEqualStrings(seal_hex, &snap.roofline.seal_sha256.?);

    var plain: std.Io.Writer.Allocating = .init(a);
    defer plain.deinit();
    try render.renderHud(&plain.writer, snap, false);
    try std.testing.expect(std.mem.indexOf(u8, plain.written(), "Roofline: Ceiling 82.5%   Seal [VERIFIED:0123456789ab]   Tune +4.5% dec / +6.2% pre (M4 Max)") != null);
    try std.testing.expect(std.mem.indexOfScalar(u8, plain.written(), 0x1b) == null);

    const js = try render.renderJson(a, snap);
    defer a.free(js);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, js, .{});
    defer parsed.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 82.5), parsed.value.object.get("roofline").?.object.get("silicon_ceiling_pct").?.float, 0.01);
    try std.testing.expect(parsed.value.object.get("autotune").?.object.get("verified").?.bool);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), parsed.value.object.get("autotune").?.object.get("decode_gain_pct").?.float, 0.01);
}

test "top HUD roofline: fails closed on unsealed, poisoned, mismatched, or non-finite telemetry" {
    const a = std.testing.allocator;
    const seal_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const seal_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    const cases = [_][]const u8{
        "{\"autotune\":{\"decode_gain_percent\":9.5,\"prefill_gain_percent\":4.0}}",
        "{\"autotune\":{\"verified_speedup_percent\":7.2,\"exactness_seal_sha256\":null}}",
        "{\"autotune\":{\"verified\":false,\"decode_gain_percent\":9.5,\"exactness\":\"SHA-256 exact\"}}",
        "{\"autotune\":{\"poisoned\":true,\"decode_gain_percent\":9.5,\"exactness_seal_sha256\":\"" ++ seal_a ++ "\"}}",
        "{\"autotune\":{\"decode_gain_percent\":9.5,\"reference\":\"" ++ seal_a ++ "\",\"candidate\":\"" ++ seal_b ++ "\"}}",
    };
    for (cases) |body| {
        var snap = try render.Snapshot.initEmpty(a);
        defer snap.deinit(a);
        try std.testing.expect(try parseStatusJson(a, &snap, body));
        try std.testing.expect(!snap.roofline.autotune_verified);
        try std.testing.expect(snap.roofline.autotune_refused);
        var hud_out: std.Io.Writer.Allocating = .init(a);
        defer hud_out.deinit();
        try render.renderHud(&hud_out.writer, snap, false);
        try std.testing.expect(std.mem.indexOf(u8, hud_out.written(), "unsealed (refused)") != null);
        try std.testing.expect(std.mem.indexOf(u8, hud_out.written(), "+9.5%") == null);
        try std.testing.expect(std.mem.indexOf(u8, hud_out.written(), "+7.2%") == null);

        const js = try render.renderJson(a, snap);
        defer a.free(js);
        const jp = try std.json.parseFromSlice(std.json.Value, a, js, .{});
        defer jp.deinit();
        const at = jp.value.object.get("autotune").?.object;
        try std.testing.expect(!at.get("verified").?.bool);
        try std.testing.expect(at.get("decode_gain_pct").? == .null);
        try std.testing.expect(at.get("verified_speedup_pct").? == .null);
    }

    var snap_nf = try render.Snapshot.initEmpty(a);
    defer snap_nf.deinit(a);
    snap_nf.roofline.silicon_ceiling_pct = std.math.inf(f64);
    try std.testing.expectError(error.NonFiniteFloat, render.renderJson(a, snap_nf));
}

test "top HUD roofline: tier_hud /v1/status without roofline fields degrades gracefully and strips ANSI" {
    const a = std.testing.allocator;
    const status_body =
        "{\"schema_version\":1,\"tick\":4,\"model\":\"Llama-3-8B\",\"quant_format\":\"TFQ\"," ++
        "\"ttft\":{\"cache_restore_ms\":1.5,\"prefill_compute_ms\":8.2,\"cache_hit_pct\":90.0,\"effective_prefill_tok_s\":2100.0}," ++
        "\"decode\":{\"tok_s\":110.5,\"spec_accept_ratio\":0.82},\"exactness\":{\"status\":\"bit_exact_default\",\"profile_prefix\":null}," ++
        "\"autotune\":{\"state\":\"tuning\",\"hardware\":\"Bad\\u001b[31mGPU\"}}";

    var snap = try render.Snapshot.initEmpty(a);
    defer snap.deinit(a);
    try std.testing.expect(try parseStatusJson(a, &snap, status_body));
    try std.testing.expectEqualStrings("Llama-3-8B", snap.model);
    try std.testing.expectApproxEqAbs(@as(f64, 110.5), snap.decode_tok_s.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 82.0), snap.draft_acceptance_pct.?, 0.01);
    try std.testing.expect(snap.roofline.silicon_ceiling_pct == null);
    try std.testing.expectEqual(SealState.verified, effectiveSeal(snap));
    try std.testing.expect(std.mem.indexOfScalar(u8, snap.roofline.autotune_hardware, 0x1b) == null);

    var hud_out: std.Io.Writer.Allocating = .init(a);
    defer hud_out.deinit();
    try render.renderHud(&hud_out.writer, snap, false);
    try std.testing.expect(std.mem.indexOf(u8, hud_out.written(), "Roofline: Ceiling n/a   Seal [VERIFIED]   Tune tuning (stock)") != null);
}

test "top HUD roofline: malformed non-boolean verification flags fail closed" {
    const a = std.testing.allocator;
    const seal = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    for ([_][]const u8{ "verified", "sealed", "exact_verified" }) |flag| {
        for ([_][]const u8{ "\"true\"", "1", "null", "{}" }) |val| {
            const body = try std.fmt.allocPrint(a, "{{\"autotune\":{{\"{s}\":{s},\"decode_gain_percent\":9.5,\"exactness\":\"SHA-256 exact\",\"exactness_seal_sha256\":\"{s}\"}}}}", .{ flag, val, seal });
            defer a.free(body);
            var snap = try render.Snapshot.initEmpty(a);
            defer snap.deinit(a);
            try std.testing.expect(try parseStatusJson(a, &snap, body));
            try std.testing.expect(!snap.roofline.autotune_verified and snap.roofline.autotune_refused);
            try std.testing.expectEqual(SealState.unverified, effectiveSeal(snap));
            var hud_out: std.Io.Writer.Allocating = .init(a);
            defer hud_out.deinit();
            try render.renderHud(&hud_out.writer, snap, false);
            try std.testing.expect(std.mem.indexOf(u8, hud_out.written(), "unsealed (refused)") != null);
            try std.testing.expect(std.mem.indexOf(u8, hud_out.written(), "+9.5%") == null);
            const js = try render.renderJson(a, snap);
            defer a.free(js);
            const jp = try std.json.parseFromSlice(std.json.Value, a, js, .{});
            defer jp.deinit();
            try std.testing.expect(!jp.value.object.get("autotune").?.object.get("verified").?.bool);
            try std.testing.expect(jp.value.object.get("autotune").?.object.get("decode_gain_pct").? == .null);
        }
    }
}
