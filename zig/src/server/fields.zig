//! Request field checks shared by every route: numbers, stops, thinking switches, efforts, probabilities.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

const strict = @import("resource_limits");

pub const efforts = [_][]const u8{ "none", "minimal", "low", "medium", "high", "xhigh", "max" };
const effort_order = [_][]const u8{ "max", "xhigh", "high", "medium", "low", "minimal" }; // highest first

/// Admit a parsed repetition factor under the engine's declared capability.
pub fn repetitionFactor(cx: *Cx, factor: f64, supported: bool, backend: []const u8) errors.Refused!f32 {
    const effective: f32 = @floatCast(factor);
    if (!supported and effective != 1) return cx.fail(.request, "repetition_penalty is not supported by backend '{s}'", .{backend});
    return effective;
}

/// A request's own factor; else, for a sampled request on a capable engine, its inherited default; else identity.
pub fn repetitionAsked(supplied: Value, options: Value, inherit: bool) f64 {
    if (supplied.field("repetition_penalty")) |v| if (v.float64()) |f| return f;
    const t = if (options.field("temperature")) |v| v.float64() orelse 0 else 0;
    if (!inherit or !(t > 0)) return 1;
    return if (options.field("repetition_penalty")) |v| v.float64() orelse 1 else 1;
}

/// Python's type name for ``'<type>' object has no attribute 'get'``.
pub fn typeName(v: Value) []const u8 {
    return switch (v) {
        .null => "NoneType",
        .bool => "bool",
        .int => "int",
        .float => "float",
        .string => "str",
        .array => "list",
        .object => "dict",
    };
}

/// Python's ``bool(fields.get(key))`` on the sampling fields.
pub fn flag(f: Value, key: []const u8) ?bool {
    const v = f.get(key) orelse return null;
    if (v == .null) return null;
    return v.truthy();
}

/// ``fields.get`` on a body that is not an object fails as Python's AttributeError does.
pub fn requireObject(cx: *Cx, v: Value) errors.Refused!void {
    if (v != .object) return cx.fail(.other, "'{s}' object has no attribute 'get'", .{typeName(v)});
}

pub const Stops = struct { ignore_eos: bool = false, strings: []const []const u8 = &.{} };

/// ``stop_options``: ignore_eos must be a bool when present; stop a string, a list of them, or null.
pub fn stopOptions(cx: *Cx, fields: Value) errors.Refused!Stops {
    var out: Stops = .{};
    if (fields.get("ignore_eos")) |ignore| {
        if (ignore != .bool) return cx.refuse("ignore_eos must be a boolean");
        out.ignore_eos = ignore.bool;
    }
    const stops = fields.field("stop") orelse return out;
    if (stops == .string) {
        if (stops.string.len > 4096) return cx.refuse("stop strings are limited to 4096 bytes");
        if (strict.enabled() and stops.string.len > 256) return cx.refuse("strict stop strings are limited to 256 bytes");
        if (stops.string.len == 0) return cx.refuse("stop must be a nonempty string, a list of nonempty strings, or null");
        const one = try cx.a.alloc([]const u8, 1);
        one[0] = stops.string;
        out.strings = one;
        return out;
    }
    if (stops != .array) return cx.refuse("stop must be a nonempty string, a list of nonempty strings, or null");
    if (stops.array.len > 64) return cx.refuse("requests are limited to 64 stop strings");
    if (strict.enabled() and stops.array.len > 16) return cx.refuse("strict requests are limited to 16 stop strings");
    const list = try cx.a.alloc([]const u8, stops.array.len);
    for (stops.array, list) |s, *slot| {
        if (s != .string or s.string.len == 0) return cx.refuse("stop must be a nonempty string, a list of nonempty strings, or null");
        if (strict.enabled() and s == .string and s.string.len > 256) return cx.refuse("strict stop strings are limited to 256 bytes");
        if (s.string.len > 4096) return cx.refuse("stop strings are limited to 4096 bytes");
        slot.* = s.string;
    }
    out.strings = list;
    return out;
}

const integer_fields = [_][]const u8{ "max_completion_tokens", "max_tokens", "seed", "thinking_budget", "top_k" };

/// ``parse_numbers``: the body with its numeric fields as numbers, or Python's refusal.
pub fn parseNumbers(cx: *Cx, fields: Value) errors.Refused!Value {
    try requireObject(cx, fields);
    _ = try stopOptions(cx, fields);
    if (fields.field("logit_bias")) |bias| {
        if (bias != .object or bias.object.count() > 0) return cx.refuse("logit_bias is not supported by this server");
    }
    const parsed = try json.copyObject(cx.a, fields.object);
    for (integer_fields ++ [_][]const u8{ "temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty" }) |name| {
        const value = fields.field(name) orelse continue;
        const integer = for (integer_fields) |f| {
            if (std.mem.eql(u8, f, name)) break true;
        } else false;
        if (strict.enabled() and std.mem.startsWith(u8, name, "max_") and std.mem.endsWith(u8, name, "tokens") and value == .string and value.string.len > 64)
            return cx.refuse("strict output token limits are 1 to 32768");
        const number: ?Value = if (integer) toInt(cx.a, value) catch null else toFloat(value);
        const n = number orelse return cx.fail(.request, "{s} must be {s} or null", .{ name, if (integer) "an integer" else "a finite number" });
        if (strict.enabled() and std.mem.startsWith(u8, name, "max_") and std.mem.endsWith(u8, name, "tokens")) {
            const count = n.int64() orelse return cx.refuse("strict output token limits are 1 to 32768");
            if (count < 1 or count > 32768) return cx.refuse("strict output token limits are 1 to 32768");
        }
        if (std.mem.eql(u8, name, "thinking_budget")) {
            const count = n.int64() orelse return cx.refuse("thinking_budget must be an integer from 0 to 4294967295, or null");
            if (count < 0 or count > std.math.maxInt(u32)) return cx.refuse("thinking_budget must be an integer from 0 to 4294967295, or null");
        }
        if (std.mem.eql(u8, name, "min_p") and !(n.float >= 0 and n.float <= 1)) return cx.refuse("min_p must be between 0 and 1, or null");
        if (std.mem.eql(u8, name, "repetition_penalty")) {
            const f: f32 = @floatCast(n.float);
            if (!(f > 0) or !std.math.isFinite(f)) return cx.refuse("repetition_penalty must be a finite positive float32, or null");
        } else if (std.mem.endsWith(u8, name, "_penalty") and !(n.float >= -2 and n.float <= 2)) return cx.fail(.request, "{s} must be between -2 and 2, or null", .{name});
        const stored = if (std.mem.eql(u8, name, "top_k") and n.int[0] == '-') Value{ .int = "0" } else n;
        try parsed.put(cx.a, name, stored);
    }
    return .{ .object = parsed };
}

/// ``int(value)`` for an int, an integral float or a numeric string; null where Python raises.
fn toInt(a: Allocator, v: Value) Allocator.Error!?Value {
    switch (v) {
        .int => return v,
        .float => |f| {
            if (!std.math.isFinite(f) or f != @trunc(f)) return null;
            if (@abs(f) < 1e38) return .{ .int = try std.fmt.allocPrint(a, "{d}", .{@as(i128, @intFromFloat(f))}) };
            return null;
        },
        .string => |s| return if (try pyIntText(a, s)) |t| Value{ .int = t } else null,
        else => return null,
    }
}

/// ``float(value)`` kept only when finite.
fn toFloat(v: Value) ?Value {
    const f: f64 = switch (v) {
        .int => |t| std.fmt.parseFloat(f64, t) catch return null,
        .float => |f| f,
        .string => |s| pyFloat(s) orelse return null,
        else => return null,
    };
    return if (std.math.isFinite(f)) Value{ .float = f } else null;
}

fn pyStrip(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f");
}

/// Python's sys.int_max_str_digits default limit for decimal integer strings.
const max_int_digits: usize = 4300;

/// Digits with single underscores between them, as Python's int() and float() accept.
fn digitRun(s: []const u8, out: *std.ArrayList(u8), a: Allocator) Allocator.Error!bool {
    if (s.len == 0 or !std.ascii.isDigit(s[0]) or !std.ascii.isDigit(s[s.len - 1])) return false;
    for (s, 0..) |ch, i| {
        if (ch == '_') {
            if (s[i - 1] == '_') return false;
            continue;
        }
        if (!std.ascii.isDigit(ch)) return false;
        if (out.items.len >= max_int_digits) return false;
        try out.append(a, ch);
    }
    return true;
}

/// ``int(text)`` as canonical decimal text, or null.
pub fn pyIntText(a: Allocator, text: []const u8) Allocator.Error!?[]const u8 {
    var s = pyStrip(text);
    var negative = false;
    if (s.len > 0 and (s[0] == '-' or s[0] == '+')) {
        negative = s[0] == '-';
        s = s[1..];
    }
    var digits: std.ArrayList(u8) = .empty;
    errdefer digits.deinit(a);
    if (!try digitRun(s, &digits, a)) {
        digits.deinit(a);
        return null;
    }
    const trimmed = std.mem.trimStart(u8, digits.items, "0");
    if (trimmed.len == 0) {
        digits.deinit(a);
        return "0";
    }
    if (negative) {
        defer digits.deinit(a);
        return try std.mem.concat(a, u8, &.{ "-", trimmed });
    }
    return trimmed;
}

/// ``float(text)``, or null.
pub fn pyFloat(text: []const u8) ?f64 {
    var s = pyStrip(text);
    var sign: f64 = 1;
    if (s.len > 0 and (s[0] == '-' or s[0] == '+')) {
        if (s[0] == '-') sign = -1;
        s = s[1..];
    }
    if (std.ascii.eqlIgnoreCase(s, "inf") or std.ascii.eqlIgnoreCase(s, "infinity")) return sign * std.math.inf(f64);
    if (std.ascii.eqlIgnoreCase(s, "nan")) return std.math.nan(f64);
    if (s.len > 100) return null;
    var buf: [256]u8 = undefined;
    var list: std.ArrayList(u8) = .initBuffer(&buf);
    const e_at = std.mem.indexOfAny(u8, s, "eE") orelse s.len;
    const mantissa = s[0..e_at];
    const dot = std.mem.indexOfScalar(u8, mantissa, '.');
    const whole = if (dot) |d| mantissa[0..d] else mantissa;
    const frac = if (dot) |d| mantissa[d + 1 ..] else "";
    if (whole.len == 0 and frac.len == 0) return null;
    if (whole.len > 0 and !digitsInto(whole, &list)) return null;
    if (list.items.len == 0) list.appendAssumeCapacity('0');
    list.appendAssumeCapacity('.');
    if (frac.len > 0 and !digitsInto(frac, &list)) return null;
    list.appendAssumeCapacity('0');
    if (e_at < s.len) {
        var e = s[e_at + 1 ..];
        list.appendAssumeCapacity('e');
        if (e.len > 0 and (e[0] == '-' or e[0] == '+')) {
            list.appendAssumeCapacity(e[0]);
            e = e[1..];
        }
        if (!digitsInto(e, &list)) return null;
    }
    return sign * (std.fmt.parseFloat(f64, list.items) catch return null);
}

fn digitsInto(s: []const u8, out: *std.ArrayList(u8)) bool {
    if (s.len == 0 or !std.ascii.isDigit(s[0]) or !std.ascii.isDigit(s[s.len - 1])) return false;
    for (s, 0..) |ch, i| {
        if (ch == '_') {
            if (s[i - 1] == '_') return false;
            continue;
        }
        if (!std.ascii.isDigit(ch)) return false;
        out.appendAssumeCapacity(ch);
    }
    return true;
}

/// ``chat_template_kwargs.thinking`` as a switch: a bool, or DeepSeek's ``{"type": "enabled" | "disabled"}``.
fn thinkingSwitch(v: ?Value) ?bool {
    const value = v orelse return null;
    if (value == .bool) return value.bool;
    if (value == .object) if (value.get("type")) |t| if (t == .string) {
        if (std.mem.eql(u8, t.string, "enabled")) return true;
        if (std.mem.eql(u8, t.string, "disabled")) return false;
    };
    return null;
}

pub const Thinking = struct { effort: ?[]const u8 = null, raw_effort: ?[]const u8 = null, enable: ?bool = null, clear: ?bool = null };

/// ``thinking_fields``: a request's effort and thinking switch where it sets them.
pub fn thinkingFields(cx: *Cx, body: Value, levels: []const []const u8) errors.Refused!Thinking {
    var out: Thinking = .{};
    const raw = body.get("chat_template_kwargs");
    const kwargs: ?Value = if (raw != null and raw.?.truthy()) raw.? else null;
    const kw_object = kwargs == null or kwargs.? == .object;
    var enable: ?Value = if (kwargs) |k| k.get("enable_thinking") else null;
    const has_enable = kwargs != null and kwargs.?.has("enable_thinking");
    if (kw_object and !has_enable) if (thinkingSwitch(if (kwargs) |k| k.get("thinking") else null)) |sw| {
        enable = .{ .bool = sw };
    };
    // DeepSeek/GLM/Kimi use top-level ``thinking``; OpenRouter/Hermes use ``reasoning: {enabled, effort}``.
    const reasoning = if (body.get("reasoning")) |r| (if (r == .object) r else null) else null;
    const reason_on: ?bool = if (reasoning) |r| (if (r.get("enabled")) |on| (if (on == .bool) on.bool else null) else null) else null;
    const top: ?bool = if (enable == null) thinkingSwitch(body.get("thinking")) orelse reason_on else null;
    var effort = effortField(body, "reasoning_effort");
    if (effort == null and kw_object) if (kwargs) |k| {
        effort = effortField(k, "reasoning_effort");
    };
    if (effort == null) if (reasoning) |r| {
        effort = effortField(r, "effort");
    };
    if (effort) |e| {
        if (e != .string or !isEffort(e.string)) return cx.refuse("reasoning_effort must be none, minimal, low, medium, high, xhigh or max");
        out.raw_effort = e.string;
        out.effort = coerceEffort(e.string, levels);
        out.enable = !std.mem.eql(u8, e.string, "none");
    }
    if (kw_object) if (enable) |on| {
        out.enable = on.truthy();
        if (out.enable.? and out.effort != null and std.mem.eql(u8, out.effort.?, "none")) out.effort = null;
        if (out.enable.? and out.raw_effort != null and std.mem.eql(u8, out.raw_effort.?, "none")) out.raw_effort = null;
    };
    if (top) |on| {
        out.enable = on;
        if (on and out.effort != null and std.mem.eql(u8, out.effort.?, "none")) out.effort = null;
        if (on and out.raw_effort != null and std.mem.eql(u8, out.raw_effort.?, "none")) out.raw_effort = null;
    }
    if (kw_object) if (kwargs) |k| if (k.get("clear_thinking")) |c| if (c != .null) {
        if (c != .bool) return cx.refuse("chat_template_kwargs.clear_thinking must be true or false");
        out.clear = c.bool;
    };
    return out;
}

/// ``reasoning_effort`` or ``reasoning.effort``; `"auto"` names no effort, leaving the field unset.
fn effortField(fields: Value, key: []const u8) ?Value {
    const e = fields.field(key) orelse return null;
    return if (e == .string and std.mem.eql(u8, e.string, "auto")) null else e;
}

fn isEffort(s: []const u8) bool {
    for (efforts) |e| if (std.mem.eql(u8, e, s)) return true;
    return false;
}

fn order(name: []const u8) ?usize {
    for (effort_order, 0..) |e, i| if (std.mem.eql(u8, e, name)) return i;
    return null;
}

/// The effort a request itself names, on the template's levels; null for none or `none` (never --reasoning-effort).
pub fn namedEffort(request: ?[]const u8, levels: []const []const u8) ?[]const u8 {
    const e = request orelse return null;
    return if (std.mem.eql(u8, e, "none")) null else coerceEffort(e, levels);
}

/// The nearest level the template names, ties going higher; xhigh and none stay.
pub fn coerceEffort(effort: []const u8, levels: []const []const u8) []const u8 {
    if (levels.len == 0) {
        if (std.mem.eql(u8, effort, "high") or std.mem.eql(u8, effort, "max")) return "xhigh";
        if (std.mem.eql(u8, effort, "minimal")) return "low";
        return effort;
    }
    for (levels) |l| if (std.mem.eql(u8, l, effort)) return effort;
    if (std.mem.eql(u8, effort, "xhigh") or std.mem.eql(u8, effort, "none")) return effort;
    const want = order(effort) orelse return effort;
    var best: []const u8 = effort;
    var best_key: [2]usize = .{ std.math.maxInt(usize), std.math.maxInt(usize) };
    for (levels) |l| {
        const at = order(l) orelse continue;
        const key: [2]usize = .{ if (at > want) at - want else want - at, at };
        if (key[0] < best_key[0] or (key[0] == best_key[0] and key[1] < best_key[1])) {
            best = l;
            best_key = key;
        }
    }
    return best;
}

/// The efforts a chat template names in quotes (``effort_levels``).
pub fn effortLevels(a: Allocator, template: []const u8) Allocator.Error![]const []const u8 {
    var found: std.ArrayList([]const u8) = .empty;
    for (effort_order) |name| {
        var at: usize = 0;
        while (std.mem.indexOfPos(u8, template, at, name)) |i| : (at = i + 1) {
            if (i == 0 or i + name.len >= template.len) continue;
            const open = template[i - 1];
            const close = template[i + name.len];
            if ((open == '\'' or open == '"') and (close == '\'' or close == '"')) {
                try found.append(a, name);
                break;
            }
        }
    }
    return found.items;
}

/// Choices a request may ask for: each is its own engine request on the one prompt.
pub const most_choices = 16;

/// ``n``: how many choices, 1 through ``most_choices`` (absent or null: 1).
pub fn choiceCount(cx: *Cx, body: Value) errors.Refused!u32 {
    const n = body.field("n") orelse return 1;
    const v = n.int64();
    if (n != .int or v == null or v.? < 1 or v.? > most_choices) return cx.refuse("n must be an integer between 1 and 16");
    return @intCast(v.?);
}

/// ``n`` on a route that serves one reply (Responses, /v1/imprint): 1, absent or null, as before choices.
pub fn singleChoice(cx: *Cx, body: Value) errors.Refused!void {
    if (body.field("n")) |n| if (n != .int or !std.mem.eql(u8, n.int, "1")) return cx.refuse("n must be 1; multiple choices are not supported");
}

/// ``probability_options``: the ``top_logprobs`` count when logprobs are asked and ``supported``.
pub fn probabilityOptions(cx: *Cx, body: Value, supported: bool) errors.Refused!?u8 {
    const enabled = body.field("logprobs");
    if (enabled) |e| if (e != .bool) return cx.refuse("logprobs must be a boolean or null");
    var count: u8 = 0;
    if (body.field("top_logprobs")) |top| {
        const n = top.int64();
        if (n == null or n.? < 0 or n.? > 20) return cx.refuse("top_logprobs must be an integer between 0 and 20, or null");
        if (enabled == null or !enabled.?.bool) return cx.refuse("top_logprobs requires logprobs: true");
        count = @intCast(n.?);
    }
    if (enabled == null or !enabled.?.bool) return null;
    if (!supported) return cx.refuse("logprobs are not supported by this model or backend");
    return count;
}

/// ``/v1/completions``' ``logprobs``: how many alternatives (0 through 20), or null when not asked.
pub fn legacyLogprobs(cx: *Cx, body: Value, supported: bool) errors.Refused!?u8 {
    const asked = body.field("logprobs") orelse return null;
    const n = asked.int64();
    if (asked != .int or n == null or n.? < 0 or n.? > 20) return cx.refuse("logprobs must be an integer between 0 and 20, or null");
    if (!supported) return cx.refuse("logprobs are not supported by this model or backend");
    return @intCast(n.?);
}

/// vLLM's ``prompt_logprobs``: 0 through 20 alternatives on a whole ``/v1/completions`` reply, or null when not asked.
pub fn promptLogprobs(cx: *Cx, body: Value, completions: bool, streamed: bool, supported: bool) errors.Refused!?u8 {
    const asked = body.field("prompt_logprobs") orelse return null;
    const n = asked.int64();
    if (asked != .int or n == null or n.? < 0 or n.? > 20) return cx.refuse("prompt_logprobs must be an integer between 0 and 20, or null");
    if (!completions or streamed) return cx.refuse("prompt_logprobs are supported on /v1/completions without streaming only");
    if (!supported) return cx.refuse("prompt_logprobs are not supported by this model or backend");
    return @intCast(n.?);
}

const media = [_][]const u8{ "image", "images", "image_url", "input_image", "audio", "input_audio", "video", "video_url" };

/// ``validate_modalities``: text in, text out.
pub fn validateModalities(cx: *Cx, body: Value) errors.Refused!void {
    for (media) |k| if (json.truthyField(body, k)) return cx.refuse("this server accepts and produces text only; image, audio and video are unsupported");
    const modalities = body.field("modalities") orelse return;
    if (modalities == .array and modalities.array.len == 1 and modalities.array[0] == .string and std.mem.eql(u8, modalities.array[0].string, "text")) return;
    return cx.refuse("this server accepts and produces text only; image, audio and video are unsupported");
}

pub fn hasMedia(message: Value) bool {
    for (media) |k| if (json.truthyField(message, k)) return true;
    return false;
}

test "efforts and numbers" {
    const levels = [_][]const u8{ "low", "medium", "xhigh" };
    try std.testing.expectEqualStrings("xhigh", coerceEffort("high", &levels));
    try std.testing.expectEqualStrings("low", coerceEffort("minimal", &levels));
    try std.testing.expectEqualStrings("xhigh", coerceEffort("max", &.{}));
    try std.testing.expectEqual(@as(?f64, 1000.5), pyFloat(" 1_000.5 "));
    try std.testing.expect(pyFloat("1__0") == null and pyFloat(".") == null);
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectEqualStrings("-12", (try pyIntText(arena.allocator(), " -0_12 ")).?);
    try std.testing.expect(try pyIntText(arena.allocator(), "8.0") == null);
}

test "repetition factor rejects invalid values and accepts positive f32 values" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    for ([_][]const u8{ "0", "-1", "true", "\"nan\"", "\"inf\"", "\"bad\"", "1e-100", "1e100" }) |value| {
        const body = try std.fmt.allocPrint(a, "{{\"repetition_penalty\":{s}}}", .{value});
        try std.testing.expectError(error.Refused, parseNumbers(&cx, (try json.parse(a, body)).ok));
    }
    for ([_][]const u8{ "0.5", "1.0", "3.0", "\"1.1\"" }) |value| {
        const body = try std.fmt.allocPrint(a, "{{\"repetition_penalty\":{s}}}", .{value});
        const parsed = try parseNumbers(&cx, (try json.parse(a, body)).ok);
        try std.testing.expect(parsed.get("repetition_penalty").? == .float);
    }
}

test "repetition capability checks the effective float32 factor" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };

    try std.testing.expectEqual(@as(f32, 1), try repetitionFactor(&cx, 1.00000001, false, "test"));
    try std.testing.expectEqual(@as(f32, 1), try repetitionFactor(&cx, 0.99999999, false, "test"));
    try std.testing.expectError(error.Refused, repetitionFactor(&cx, 1.0000002, false, "test"));
}

test "security: digitRun enforces the 4300-digit cap before allocating for huge numeric strings" {
    var exact: [4300]u8 = @splat('0');
    exact[0] = '1';
    var over: [4301]u8 = @splat('0');
    over[0] = '1';
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const huge = try arena.allocator().alloc(u8, 100_000);
    @memset(huge, '9');
    try std.testing.expectEqualStrings(&exact, (try pyIntText(arena.allocator(), &exact)).?);
    try std.testing.expect((try pyIntText(std.testing.allocator, &over)) == null);
    // 32 KiB fixed buffer fails OOM if digitRun buffers 100,000 digits, but returns null under the 4300 cap.
    var small_buf: [32 << 10]u8 = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&small_buf);
    try std.testing.expect((try pyIntText(fba.allocator(), huge)) == null);
    var cx: Cx = .{ .a = arena.allocator() };
    const body = try std.fmt.allocPrint(arena.allocator(), "{{\"seed\":\"{s}\"}}", .{&over});
    try std.testing.expectError(error.Refused, parseNumbers(&cx, (try json.parse(arena.allocator(), body)).ok));
}
