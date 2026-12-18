//! Telemetry snapshot model, bounded JSON parsing, TFQ naming, HUD, and strict UTF-8 JSON for `tensorfold top`.

const std = @import("std");
pub const roofline = @import("top_hud_roofline.zig");
const Allocator = std.mem.Allocator;

pub const schema_version: u32 = 1;
pub const max_json_depth: usize = 128;
pub const RenderError = error{ OutOfMemory, WriteFailed, NonFiniteFloat };

const gib_bytes: f64 = 1024.0 * 1024.0 * 1024.0;
const bar_width: usize = 24;
const utf8_replacement = "\xef\xbf\xbd";
const ansi_reset = "\x1b[0m";
const ansi_bold = "\x1b[1m";
const ansi_dim = "\x1b[2m";
const ansi_cyan = "\x1b[36m";
const ansi_green = "\x1b[32m";
const ansi_yellow = "\x1b[33m";
const ansi_red = "\x1b[31m";

pub const ExactStatus = enum {
    verified,
    unverified,
    failed,

    pub fn label(self: ExactStatus) []const u8 {
        return ([_][]const u8{ "verified", "unverified", "failed" })[@backingInt(self)];
    }

    pub fn badge(self: ExactStatus) []const u8 {
        return ([_][]const u8{ "[EXACT]", "[EXACT:PENDING]", "[EXACT:FAIL]" })[@backingInt(self)];
    }
};

pub const Snapshot = struct {
    status: []u8,
    model: []u8,
    format: []u8,
    backend: []u8,
    device: []u8,
    version: []u8,
    exact_status: ExactStatus = .unverified,
    warming: bool = false,
    parked: bool = false,
    active_streams: u64 = 0,
    queued_streams: u64 = 0,
    max_lanes: ?u64 = null,
    context_length: ?u64 = null,
    prefill_tok_s: ?f64 = null,
    decode_tok_s: ?f64 = null,
    prefix_cache_hit_pct: ?f64 = null,
    cache_restore_ms: ?f64 = null,
    attention_ms: ?f64 = null,
    draft_acceptance_pct: ?f64 = null,
    mean_draft_len: ?f64 = null,
    memory_used_bytes: ?u64 = null,
    memory_limit_bytes: ?u64 = null,
    memory_peak_bytes: ?u64 = null,
    memory_cache_bytes: ?u64 = null,
    memory_kind: []const u8 = "Memory",
    health_ok: bool = false,
    metrics_ok: bool = false,
    models_ok: bool = false,
    status_ok: bool = false,
    roofline: roofline.State = .{},

    pub fn initEmpty(a: Allocator) Allocator.Error!Snapshot {
        const status = try a.dupe(u8, "unreachable");
        errdefer a.free(status);
        const model = try a.dupe(u8, "unknown");
        errdefer a.free(model);
        const format = try a.dupe(u8, "unknown");
        errdefer a.free(format);
        const backend = try a.dupe(u8, "unknown");
        errdefer a.free(backend);
        const device = try a.dupe(u8, "");
        errdefer a.free(device);
        const version = try a.dupe(u8, "");
        return .{ .status = status, .model = model, .format = format, .backend = backend, .device = device, .version = version };
    }

    pub fn deinit(self: *Snapshot, a: Allocator) void {
        inline for (.{ self.status, self.model, self.format, self.backend, self.device, self.version }) |s| a.free(s);
        self.roofline.deinit(a);
    }
};

fn validUtf8Len(s: []const u8) usize {
    const seq_len = std.unicode.utf8ByteSequenceLength(s[0]) catch return 0;
    if (seq_len < 2 or seq_len > s.len) return 0;
    return if ((std.unicode.utf8Decode(s[0..seq_len]) catch null) != null) seq_len else 0;
}

/// Strips ANSI CSI escapes and C0 controls while preserving UTF-8 scalar boundaries up to 256 bytes.
pub fn sanitizeText(a: Allocator, raw: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < raw.len) {
        const b = raw[i];
        if (b == 0x1b) {
            i += 1;
            if (i < raw.len and raw[i] == '[') {
                i += 1;
                while (i < raw.len and !(raw[i] >= 0x40 and raw[i] <= 0x7e)) : (i += 1) {}
                if (i < raw.len) i += 1;
            }
            continue;
        }
        if (b < 0x20 or b == 0x7f) {
            i += 1;
            continue;
        }
        if (b < 0x80) {
            if (out.items.len + 1 > 256) break;
            try out.append(a, b);
            i += 1;
            continue;
        }
        const seq_len = validUtf8Len(raw[i..]);
        const piece = if (seq_len > 0) raw[i .. i + seq_len] else utf8_replacement;
        if (out.items.len + piece.len > 256) break;
        try out.appendSlice(a, piece);
        i += if (seq_len > 0) seq_len else 1;
    }
    return out.toOwnedSlice(a);
}

/// Replaces an owned Snapshot text field with a UTF-8-valid sanitized copy of `raw`.
pub fn replaceOwned(a: Allocator, slot: *[]u8, raw: []const u8) Allocator.Error!void {
    const clean = try sanitizeText(a, raw);
    a.free(slot.*);
    slot.* = clean;
}

/// True when a text field is empty or holds the `"unknown"` placeholder.
pub fn isUnknown(s: []const u8) bool {
    return s.len == 0 or std.mem.eql(u8, s, "unknown");
}

/// Classifies memory domain by backend semantics first, preserving uncertainty when backend is unknown.
pub fn memoryKindForBackend(backend: []const u8, has_dev: bool, has_foot: bool, has_rss: bool) []const u8 {
    if (std.ascii.eqlIgnoreCase(backend, "cpu")) return "RAM";
    if (std.ascii.eqlIgnoreCase(backend, "metal")) return "Unified";
    if (std.ascii.eqlIgnoreCase(backend, "vulkan")) return "GPU";
    for ([_][]const u8{ "cuda", "hip", "rocm", "xpu" }) |b| {
        if (std.ascii.eqlIgnoreCase(backend, b)) return if (!has_dev and has_rss) "RAM" else "VRAM";
    }
    return if (!has_dev and !has_foot and has_rss) "RAM" else "Memory";
}

fn isTfqRunAt(tok: []const u8, pos: usize) bool {
    if (pos + 3 > tok.len) return false;
    const is_tfq = std.ascii.eqlIgnoreCase(tok[pos .. pos + 3], "tfq");
    const is_tfp = std.ascii.eqlIgnoreCase(tok[pos .. pos + 3], "tfp");
    if (!is_tfq and !is_tfp) return false;
    if (pos == 0 and tok.len == 3) return true;
    if (pos + 3 < tok.len and std.ascii.isDigit(tok[pos + 3])) {
        return is_tfq or pos == 0 or std.ascii.isDigit(tok[pos - 1]) or
            (std.ascii.isLower(tok[pos - 1]) and std.ascii.isUpper(tok[pos]));
    }
    return false;
}

fn tokenHasTfqVariant(tok: []const u8) bool {
    for (0..tok.len) |j| if (isTfqRunAt(tok, j)) return true;
    return false;
}

fn matchFormatToken(tok: []const u8) ?[]const u8 {
    const table = [_][2][]const u8{
        .{ "bf16", "BF16" }, .{ "bfloat16", "BF16" }, .{ "fp16", "FP16" },               .{ "f16", "FP16" }, .{ "float16", "FP16" },
        .{ "fp32", "FP32" }, .{ "f32", "FP32" },      .{ "float32", "FP32" },            .{ "fp8", "FP8" },  .{ "f8", "FP8" },
        .{ "fp4", "FP4" },   .{ "nvfp4", "FP4" },     .{ "int8", "INT8" },               .{ "q8", "INT8" },  .{ "int4", "INT4" },
        .{ "q4", "INT4" },   .{ "gguf", "GGUF" },     .{ "safetensors", "Safetensors" },
    };
    for (table) |pair| if (std.ascii.eqlIgnoreCase(tok, pair[0])) return pair[1];
    return null;
}

/// Normalizes a format string so every TensorFold quantization variant renders publicly as `TFQ`.
pub fn normalizeFormat(raw: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    return matchFormatToken(trimmed) orelse inferFormatFromModel(trimmed);
}

/// Infers a public normalized format label from alphanumeric tokens in a model or format identifier.
pub fn inferFormatFromModel(model: []const u8) []const u8 {
    var i: usize = 0;
    while (i < model.len) {
        while (i < model.len and !std.ascii.isAlphanumeric(model[i])) : (i += 1) {}
        const start = i;
        while (i < model.len and std.ascii.isAlphanumeric(model[i])) : (i += 1) {}
        if (start == i) break;
        const tok = model[start..i];
        if (tokenHasTfqVariant(tok)) return "TFQ";
        if (matchFormatToken(tok)) |hit| return hit;
    }
    return "unknown";
}

fn writeNormalizedAlnum(w: *std.Io.Writer, tok: []const u8) !void {
    if (isTfqRunAt(tok, 0)) return w.writeAll("TFQ");
    var j: usize = 0;
    while (j < tok.len) {
        if (isTfqRunAt(tok, j)) {
            try w.writeAll("TFQ");
            j += 3;
            while (j < tok.len and std.ascii.isDigit(tok[j])) : (j += 1) {}
            continue;
        }
        try w.writeByte(tok[j]);
        j += 1;
    }
}

/// Writes `raw` with TensorFold quantization variant tokens normalized across all display delimiters to `TFQ`.
pub fn writePublicModelName(w: *std.Io.Writer, raw: []const u8) !void {
    var i: usize = 0;
    while (i < raw.len) {
        if (!std.ascii.isAlphanumeric(raw[i])) {
            try w.writeByte(raw[i]);
            i += 1;
            continue;
        }
        const start = i;
        while (i < raw.len and std.ascii.isAlphanumeric(raw[i])) : (i += 1) {}
        try writeNormalizedAlnum(w, raw[start..i]);
    }
}

/// Iterative string- and escape-aware JSON nesting depth preflight bounded at `max_depth`.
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

fn parseExactField(val: ?std.json.Value) ?ExactStatus {
    return switch (val orelse return null) {
        .bool => |b| if (b) .verified else .failed,
        .string => |s| if (std.ascii.eqlIgnoreCase(s, "exact") or std.ascii.eqlIgnoreCase(s, "verified") or std.ascii.eqlIgnoreCase(s, "pass"))
            .verified
        else if (std.ascii.eqlIgnoreCase(s, "fail") or std.ascii.eqlIgnoreCase(s, "failed") or std.ascii.eqlIgnoreCase(s, "drift"))
            .failed
        else
            .unverified,
        else => null,
    };
}

fn fillStr(a: Allocator, obj: std.json.ObjectMap, key: []const u8, slot: *[]u8) Allocator.Error!void {
    if (obj.get(key)) |v| if (v == .string and v.string.len > 0) try replaceOwned(a, slot, v.string);
}

fn fillFormatFromObj(a: Allocator, snap: *Snapshot, obj: std.json.ObjectMap) Allocator.Error!void {
    for ([_][]const u8{ "format", "quant", "quantization", "precision", "policy" }) |key| {
        if (obj.get(key)) |v| if (v == .string) {
            const norm = normalizeFormat(v.string);
            if (!isUnknown(norm)) return replaceOwned(a, &snap.format, norm);
        };
    }
    if (isUnknown(snap.format)) {
        const inferred = inferFormatFromModel(snap.model);
        if (!isUnknown(inferred)) try replaceOwned(a, &snap.format, inferred);
    }
}

/// Parses TensorFold's `/health` JSON payload into `snap`, enforcing bounded nesting depth first.
pub fn parseHealthJson(a: Allocator, snap: *Snapshot, body: []const u8) Allocator.Error!bool {
    if (!checkJsonDepth(body, max_json_depth)) return false;
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const root = parsed.value.object;
    snap.health_ok = true;

    inline for (.{ .{ "status", &snap.status }, .{ "model", &snap.model }, .{ "backend", &snap.backend }, .{ "device", &snap.device }, .{ "version", &snap.version } }) |kv| {
        try fillStr(a, root, kv[0], kv[1]);
    }
    if (root.get("warming")) |v| if (v == .bool) {
        snap.warming = v.bool;
    };
    if (isUnknown(snap.model)) if (root.get("model_ids")) |v| if (v == .array and v.array.items.len > 0 and v.array.items[0] == .string) {
        try replaceOwned(a, &snap.model, v.array.items[0].string);
    };
    if (root.get("loaded")) |v| if (v == .array) {
        var total: u64 = 0;
        for (v.array.items) |item| if (item == .object) {
            if (isUnknown(snap.model)) try fillStr(a, item.object, "id", &snap.model);
            if (jsonU64(item.object.get("requests_in_progress"))) |n| total += n;
        };
        if (total > 0) snap.active_streams = total;
    };
    if (jsonU64(root.get("max_batch_size"))) |n| snap.max_lanes = n;
    try fillFormatFromObj(a, snap, root);
    for ([_][]const u8{ "exact", "verified_exact", "exactness", "exact_status" }) |k| if (parseExactField(root.get(k))) |st| {
        snap.exact_status = st;
        break;
    };
    if (root.get("memory")) |mv| if (mv == .object) {
        if (jsonPosU64(mv.object.get("active"))) |n| snap.memory_used_bytes = n;
        if (jsonU64(mv.object.get("cache"))) |n| snap.memory_cache_bytes = n;
        if (jsonU64(mv.object.get("peak"))) |n| snap.memory_peak_bytes = n;
        if (jsonPosU64(mv.object.get("limit")) orelse jsonPosU64(mv.object.get("total"))) |n| snap.memory_limit_bytes = n;
    };
    if (root.get("live")) |lv| if (lv == .object) {
        const lo = lv.object;
        const waiting = jsonU64(lo.get("waiting")) orelse 0;
        if (jsonU64(lo.get("waiting"))) |w| snap.queued_streams = w;
        if (jsonU64(lo.get("requests_in_progress"))) |n| {
            snap.active_streams = n;
        } else if (jsonU64(lo.get("connections"))) |c| snap.active_streams = if (c >= waiting) c - waiting else 0;
        inline for (.{
            .{ "prefill_tokens_per_second", &snap.prefill_tok_s, false },  .{ "decode_tokens_per_second", &snap.decode_tok_s, false },
            .{ "cache_restore_ms", &snap.cache_restore_ms, false },        .{ "attention_ms", &snap.attention_ms, false },
            .{ "prefix_cache_hit_pct", &snap.prefix_cache_hit_pct, true }, .{ "draft_acceptance_pct", &snap.draft_acceptance_pct, true },
            .{ "mean_draft_len", &snap.mean_draft_len, false },
        }) |spec| {
            if (jsonFiniteNonNeg(lo.get(spec[0]))) |v| spec[1].* = if (spec[2]) @min(100.0, v) else v;
        }
        if (lo.get("failure")) |fv| if (fv == .string and fv.string.len > 0) {
            snap.exact_status = .failed;
        };
    };
    snap.memory_kind = memoryKindForBackend(snap.backend, snap.memory_used_bytes != null, false, false);
    try roofline.parseOptionalObject(a, snap, root);
    return true;
}

/// Parses `/v1/models` JSON after checking nesting depth, joining on the selected `snap.model` ID first.
pub fn parseModelsJson(a: Allocator, snap: *Snapshot, body: []const u8) Allocator.Error!bool {
    if (!checkJsonDepth(body, max_json_depth)) return false;
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const data = parsed.value.object.get("data") orelse return false;
    if (data != .array) return false;
    snap.models_ok = true;
    var chosen: ?std.json.ObjectMap = null;
    for (data.array.items) |entry| {
        if (entry != .object) continue;
        if (chosen == null) chosen = entry.object;
        if (!isUnknown(snap.model)) if (entry.object.get("id")) |id_v| if (id_v == .string and std.mem.eql(u8, id_v.string, snap.model)) {
            chosen = entry.object;
            break;
        };
    }
    if (chosen) |o| {
        if (isUnknown(snap.model)) try fillStr(a, o, "id", &snap.model);
        if (snap.context_length == null) snap.context_length = jsonU64(o.get("context_length")) orelse jsonU64(o.get("max_model_len"));
        if (isUnknown(snap.format)) try fillFormatFromObj(a, snap, o);
    }
    return true;
}

fn writeStyled(w: *std.Io.Writer, color: bool, code: []const u8, text: []const u8) !void {
    if (color) try w.writeAll(code);
    try w.writeAll(text);
    if (color) try w.writeAll(ansi_reset);
}

fn formatOptF64(buf: []u8, val: ?f64, comptime suffix: []const u8, comptime decimals: u8) []const u8 {
    const v = val orelse return "n/a";
    if (!std.math.isFinite(v)) return "n/a";
    return std.fmt.bufPrint(buf, "{d:." ++ std.fmt.comptimePrint("{d}", .{decimals}) ++ "}" ++ suffix, .{v}) catch "n/a";
}

fn statusLabel(snap: Snapshot) struct { text: []const u8, code: []const u8 } {
    if (!snap.health_ok and !snap.metrics_ok and !snap.models_ok and !snap.status_ok) return .{ .text = "UNREACHABLE", .code = ansi_bold ++ ansi_red };
    if (snap.parked) return .{ .text = "PARKED", .code = ansi_bold ++ ansi_yellow };
    if (snap.warming) return .{ .text = "WARMING", .code = ansi_bold ++ ansi_yellow };
    if (std.mem.eql(u8, snap.status, "ok")) return .{ .text = "LIVE", .code = ansi_bold ++ ansi_green };
    return .{ .text = "DEGRADED", .code = ansi_bold ++ ansi_red };
}

fn exactColor(st: ExactStatus) []const u8 {
    return ([_][]const u8{ ansi_bold ++ ansi_green, ansi_yellow, ansi_bold ++ ansi_red })[@backingInt(st)];
}

fn writeRule(w: *std.Io.Writer, color: bool, left: []const u8, fill: []const u8, right: []const u8) !void {
    if (color) try w.writeAll(ansi_dim);
    try w.writeAll(left);
    for (0..74) |_| try w.writeAll(fill);
    try w.writeAll(right);
    if (color) try w.writeAll(ansi_reset);
    try w.writeByte('\n');
}

fn writeMemoryLine(w: *std.Io.Writer, snap: Snapshot, color: bool) !void {
    try w.print("  {s:<7} ", .{snap.memory_kind});
    const used = snap.memory_used_bytes orelse return w.writeAll("n/a\n");
    const used_gib = @as(f64, @floatFromInt(used)) / gib_bytes;
    if (snap.memory_limit_bytes) |limit| if (limit > 0) {
        const limit_gib = @as(f64, @floatFromInt(limit)) / gib_bytes;
        const ratio = @min(1.0, @as(f64, @floatFromInt(used)) / @as(f64, @floatFromInt(limit)));
        const pct = ratio * 100.0;
        const filled: usize = @intFromFloat(@round(ratio * @as(f64, @floatFromInt(bar_width))));
        try w.writeByte('[');
        if (color) try w.writeAll(if (pct >= 90.0) ansi_red else if (pct >= 75.0) ansi_yellow else ansi_green);
        for (0..bar_width) |idx| {
            if (color and idx == filled) try w.writeAll(ansi_dim);
            try w.writeAll(if (idx < filled) (if (color) "\u{2588}" else "#") else (if (color) "\u{2591}" else "."));
        }
        if (color) try w.writeAll(ansi_reset);
        return w.print("] {d:5.1}%  {d:.2} / {d:.2} GiB ({d:.2} GiB free)\n", .{ pct, used_gib, limit_gib, @max(0.0, limit_gib - used_gib) });
    };
    if (snap.memory_peak_bytes) |peak| {
        try w.print("{d:.2} GiB used (peak {d:.2} GiB, limit n/a)\n", .{ used_gib, @as(f64, @floatFromInt(peak)) / gib_bytes });
    } else try w.print("{d:.2} GiB used (limit n/a)\n", .{used_gib});
}

/// Renders a crisp ANSI or plain-text live telemetry HUD frame for `snap` with public TFQ naming.
pub fn renderHud(w: *std.Io.Writer, snap: Snapshot, color: bool) !void {
    const st = statusLabel(snap);
    try writeRule(w, color, if (color) "\u{256d}" else "+", if (color) "\u{2500}" else "-", if (color) "\u{256e}" else "+");
    try w.writeAll("  ");
    try writeStyled(w, color, ansi_bold ++ ansi_cyan, "TensorFold Live Telemetry");
    try w.writeAll("   ");
    try writeStyled(w, color, st.code, st.text);
    try w.writeAll("   ");
    try writeStyled(w, color, exactColor(snap.exact_status), snap.exact_status.badge());
    if (snap.version.len > 0) try w.print("   v{s}", .{snap.version});
    try w.writeByte('\n');
    try writeRule(w, color, if (color) "\u{251c}" else "+", if (color) "\u{2500}" else "-", if (color) "\u{2524}" else "+");
    try w.writeAll("  Model   : ");
    try writePublicModelName(w, snap.model);
    try w.print("   Format: {s}   Backend: {s}", .{ normalizeFormat(snap.format), snap.backend });
    if (snap.device.len > 0) try w.print(" ({s})", .{snap.device});
    try w.print("\n  Streams : {d} active", .{snap.active_streams});
    if (snap.max_lanes) |lanes| try w.print(" / {d} lanes", .{lanes});
    try w.print("   {d} queued", .{snap.queued_streams});
    if (snap.context_length) |ctx| try w.print("   Ctx: {d}", .{ctx});
    try w.writeByte('\n');

    var b1: [32]u8 = undefined;
    var b2: [32]u8 = undefined;
    var b3: [32]u8 = undefined;
    try w.print("  Speed   : Prefill {s}   Decode {s}   Prefix Hit {s}\n", .{
        formatOptF64(&b1, snap.prefill_tok_s, " tok/s", 1), formatOptF64(&b2, snap.decode_tok_s, " tok/s", 1), formatOptF64(&b3, snap.prefix_cache_hit_pct, "%", 1),
    });
    try w.print("  Timing  : Cache Restore {s}   vs   Attention {s}\n", .{ formatOptF64(&b1, snap.cache_restore_ms, " ms", 2), formatOptF64(&b2, snap.attention_ms, " ms", 2) });
    try w.print("  Draft   : Acceptance {s}   Mean Draft Len {s}\n", .{ formatOptF64(&b1, snap.draft_acceptance_pct, "%", 1), formatOptF64(&b2, snap.mean_draft_len, " tok/round", 2) });
    try roofline.renderLine(w, snap, color);
    try writeMemoryLine(w, snap, color);
    try writeRule(w, color, if (color) "\u{2570}" else "+", if (color) "\u{2500}" else "-", if (color) "\u{256f}" else "+");
}

pub fn writeJsonString(w: *std.Io.Writer, text: []const u8) RenderError!void {
    w.writeByte('"') catch return error.WriteFailed;
    var i: usize = 0;
    while (i < text.len) {
        const ch = text[i];
        if (ch < 0x80) {
            switch (ch) {
                '"' => w.writeAll("\\\"") catch return error.WriteFailed,
                '\\' => w.writeAll("\\\\") catch return error.WriteFailed,
                0x08 => w.writeAll("\\b") catch return error.WriteFailed,
                0x0c => w.writeAll("\\f") catch return error.WriteFailed,
                '\n' => w.writeAll("\\n") catch return error.WriteFailed,
                '\r' => w.writeAll("\\r") catch return error.WriteFailed,
                '\t' => w.writeAll("\\t") catch return error.WriteFailed,
                else => if (ch < 0x20) w.print("\\u{x:0>4}", .{ch}) catch return error.WriteFailed else w.writeByte(ch) catch return error.WriteFailed,
            }
            i += 1;
            continue;
        }
        const seq_len = validUtf8Len(text[i..]);
        w.writeAll(if (seq_len > 0) text[i .. i + seq_len] else utf8_replacement) catch return error.WriteFailed;
        i += if (seq_len > 0) seq_len else 1;
    }
    w.writeByte('"') catch return error.WriteFailed;
}

fn writeOptU64(w: *std.Io.Writer, val: ?u64) RenderError!void {
    if (val) |n| w.print("{d}", .{n}) catch return error.WriteFailed else w.writeAll("null") catch return error.WriteFailed;
}

fn writeOptF64(w: *std.Io.Writer, val: ?f64) RenderError!void {
    const v = val orelse return w.writeAll("null") catch return error.WriteFailed;
    if (!std.math.isFinite(v)) return error.NonFiniteFloat;
    w.print("{d:.4}", .{v}) catch return error.WriteFailed;
}

fn writeField(w: *std.Io.Writer, comma: bool, key: []const u8, val: anytype) RenderError!void {
    if (comma) w.writeByte(',') catch return error.WriteFailed;
    try writeJsonString(w, key);
    w.writeByte(':') catch return error.WriteFailed;
    switch (@TypeOf(val)) {
        []const u8, []u8 => try writeJsonString(w, val),
        ?f64 => try writeOptF64(w, val),
        ?u64 => try writeOptU64(w, val),
        else => @compileError("unsupported json field type"),
    }
}

/// Serializes `snap` as strict UTF-8 `schema_version: 1` JSON with public TFQ naming and finite checks.
pub fn renderJson(a: Allocator, snap: Snapshot) RenderError![]u8 {
    var pub_model: std.Io.Writer.Allocating = .init(a);
    defer pub_model.deinit();
    writePublicModelName(&pub_model.writer, snap.model) catch return error.OutOfMemory;

    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    const used_gib: ?f64 = if (snap.memory_used_bytes) |u| @as(f64, @floatFromInt(u)) / gib_bytes else null;
    const limit_gib: ?f64 = if (snap.memory_limit_bytes) |l| if (l > 0) @as(f64, @floatFromInt(l)) / gib_bytes else null else null;
    const headroom_gib: ?f64 = if (used_gib != null and limit_gib != null) @max(0.0, limit_gib.? - used_gib.?) else null;
    const used_pct: ?f64 = if (used_gib != null and limit_gib != null and limit_gib.? > 0) @min(100.0, (used_gib.? / limit_gib.?) * 100.0) else null;

    w.print("{{\"schema_version\":{d}", .{schema_version}) catch return error.WriteFailed;
    inline for (.{
        .{ "status", snap.status },                     .{ "model", pub_model.written() }, .{ "format", normalizeFormat(snap.format) },
        .{ "backend", snap.backend },                   .{ "device", snap.device },        .{ "version", snap.version },
        .{ "exact_status", snap.exact_status.label() },
    }) |kv| try writeField(w, true, kv[0], kv[1]);
    w.print(",\"exact_verified\":{s},\"warming\":{s},\"parked\":{s},\"streams\":{{\"active\":{d},\"queued\":{d},\"max_lanes\":", .{
        if (snap.exact_status == .verified) "true" else "false", if (snap.warming) "true" else "false", if (snap.parked) "true" else "false", snap.active_streams, snap.queued_streams,
    }) catch return error.WriteFailed;
    try writeOptU64(w, snap.max_lanes);
    w.writeAll("},\"throughput\":{") catch return error.WriteFailed;
    try writeField(w, false, "prefill_tok_s", snap.prefill_tok_s);
    try writeField(w, true, "decode_tok_s", snap.decode_tok_s);
    w.writeAll("},\"cache\":{") catch return error.WriteFailed;
    try writeField(w, false, "prefix_hit_pct", snap.prefix_cache_hit_pct);
    try writeField(w, true, "restore_ms", snap.cache_restore_ms);
    try writeField(w, true, "attention_ms", snap.attention_ms);
    w.writeAll("},\"speculative\":{") catch return error.WriteFailed;
    try writeField(w, false, "draft_acceptance_pct", snap.draft_acceptance_pct);
    try writeField(w, true, "mean_draft_len", snap.mean_draft_len);
    w.writeAll("},\"memory\":{") catch return error.WriteFailed;
    try writeField(w, false, "kind", snap.memory_kind);
    inline for (.{
        .{ "used_bytes", snap.memory_used_bytes },   .{ "limit_bytes", snap.memory_limit_bytes }, .{ "peak_bytes", snap.memory_peak_bytes },
        .{ "cache_bytes", snap.memory_cache_bytes }, .{ "used_gib", used_gib },                   .{ "limit_gib", limit_gib },
        .{ "headroom_gib", headroom_gib },           .{ "used_pct", used_pct },
    }) |kv| try writeField(w, true, kv[0], kv[1]);
    w.writeByte('}') catch return error.WriteFailed;
    try roofline.writeJsonFields(w, snap);
    w.print(",\"endpoints\":{{\"health\":{s},\"metrics\":{s},\"models\":{s},\"status\":{s}}}}}", .{
        if (snap.health_ok) "true" else "false", if (snap.metrics_ok) "true" else "false", if (snap.models_ok) "true" else "false", if (snap.status_ok) "true" else "false",
    }) catch return error.WriteFailed;
    return out.toOwnedSlice();
}
