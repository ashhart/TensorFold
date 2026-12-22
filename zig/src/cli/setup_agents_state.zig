//! Ownership state persistence, credential parsing, and shared string codecs for `tensorfold setup`.
const std = @import("std");
const json_typed = @import("core").json_typed;
const Allocator = std.mem.Allocator;

pub const claude_model_key = "ANTHROPIC" ++ "_MODEL";
pub const claude_auth_key = "ANTHROPIC" ++ "_AUTH_TOKEN";
pub const claude_traffic_key = "CLAUDE" ++ "_CODE_DISABLE_NONESSENTIAL_TRAFFIC";
pub const redacted_secret = "<redacted>";
pub const legacy_redacted_secret = "<from TENSORFOLD_API_KEY (redacted)>";

pub const CheckSpec = struct {
    url: []const u8,
    model: []const u8,
    url_explicit: bool,
    model_explicit: bool,
    include_mcp: bool,
    api_key_env: ?[]const u8 = null,
};

pub const CheckOutcome = struct {
    configured: bool,
    detail: []const u8,
};

pub const KeyBackup = struct {
    written: []const u8,
    had_prev: bool = false,
    prev: ?[]const u8 = null,
};

pub const OpencodeModelOwn = struct {
    key: []const u8,
    created: bool = false,
    name: ?KeyBackup = null,
};

pub const Ownership = struct {
    endpoint_owned: bool = false,
    mcp_owned: bool = false,
    created_provider: bool = false,
    created_mcp: bool = false,
    created_mcp_transport: bool = false,
    claude_url: ?KeyBackup = null,
    claude_model: ?KeyBackup = null,
    claude_traffic: ?KeyBackup = null,
    claude_key_sha256: ?[]const u8 = null,
    codex_model: ?KeyBackup = null,
    codex_provider: ?KeyBackup = null,
    codex_prov_name: ?KeyBackup = null,
    codex_prov_url: ?KeyBackup = null,
    codex_prov_env: ?KeyBackup = null,
    codex_prov_wire: ?KeyBackup = null,
    codex_mcp_cmd: ?KeyBackup = null,
    codex_mcp_args: ?KeyBackup = null,
    codex_mcp_timeout: ?KeyBackup = null,
    opencode_models: []const OpencodeModelOwn = &.{},
    opencode_npm: ?KeyBackup = null,
    opencode_url: ?KeyBackup = null,
    opencode_mcp_type: ?KeyBackup = null,
    opencode_mcp_cmd: ?KeyBackup = null,
    opencode_mcp_enabled: ?KeyBackup = null,
    continue_provider: ?KeyBackup = null,
    continue_model: ?KeyBackup = null,
    continue_url: ?KeyBackup = null,
    continue_key: ?KeyBackup = null,
    continue_mcp_type: ?KeyBackup = null,
    mcp_cmd: ?KeyBackup = null,
    mcp_args: ?KeyBackup = null,

    pub fn isEmpty(self: Ownership) bool {
        return !self.endpoint_owned and !self.mcp_owned;
    }
};

pub const StateMap = std.StringArrayHashMapUnmanaged(Ownership);

/// Updates or records a key backup, preserving original values while setup still owns the field.
pub fn recordBackup(slot: *?KeyBackup, existing_val: ?[]const u8, written: []const u8) void {
    if (slot.*) |*prev| {
        if (existing_val) |cur| {
            if (std.mem.eql(u8, cur, prev.written)) {
                prev.written = written;
                return;
            }
        }
    }
    slot.* = .{
        .written = written,
        .had_prev = existing_val != null,
        .prev = existing_val,
    };
}

/// Returns true if `key` names a credential or secret field that must be redacted in previews.
pub fn isSecretKeyName(key: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(key, "token") or std.ascii.eqlIgnoreCase(key, "secret")) return true;
    const suffixes = [_][]const u8{
        "_api_key",
        "_auth_token",
        "_secret",
        "_secret_key",
        "_access_token",
        "_token",
        "apikey",
        "api_key",
        "authorization",
        "x-api-key",
        "-api-key",
        "-token",
        "-secret",
        "password",
    };
    for (suffixes) |sfx| {
        if (std.ascii.endsWithIgnoreCase(key, sfx)) return true;
    }
    return false;
}

/// Returns true if `val` is an env-variable reference placeholder rather than a literal secret.
pub fn isEnvPlaceholder(val: []const u8) bool {
    if (val.len < 4) return false;
    if (std.mem.startsWith(u8, val, "${") and val[val.len - 1] == '}') return true;
    if (std.mem.startsWith(u8, val, "{env:") and val[val.len - 1] == '}') return true;
    return false;
}

/// Returns a lowercase 64-char SHA-256 hex digest of `secret` without storing plaintext.
pub fn sha256Hex(a: Allocator, secret: []const u8) ![]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(secret, &digest, .{});
    return std.fmt.allocPrint(a, "{x}", .{&digest});
}

/// Returns true if `s` is a valid `http://` or `https://` URL without whitespace or control chars.
pub fn isValidHttpUrl(s: []const u8) bool {
    const rest = if (std.mem.startsWith(u8, s, "http://"))
        s["http://".len..]
    else if (std.mem.startsWith(u8, s, "https://"))
        s["https://".len..]
    else
        return false;
    if (rest.len == 0 or rest[0] == '/') return false;
    for (s) |ch| if (ch <= 0x20 or ch == 0x7f) return false;
    return true;
}

/// Returns true if `cmd` names `tensorfold` or `tensorfold-native` (bare or path-qualified).
pub fn isTensorfoldCommand(cmd: []const u8) bool {
    if (cmd.len == 0) return false;
    var base = cmd;
    if (std.mem.lastIndexOfAny(u8, cmd, "/\\")) |idx| base = cmd[idx + 1 ..];
    return std.mem.eql(u8, base, "tensorfold") or
        std.mem.eql(u8, base, "tensorfold.exe") or
        std.mem.eql(u8, base, "tensorfold-native") or
        std.mem.eql(u8, base, "tensorfold-native.exe");
}

fn isValidApiKeyToken(key: []const u8) bool {
    if (key.len == 0) return false;
    for (key) |ch| if (ch <= 0x20 or ch == 0x7f) return false;
    return true;
}

/// Parses comma-separated `TENSORFOLD_API_KEY` values like `chat_cli.managedKey`, returning the first key.
pub fn parseApiKeyList(raw: []const u8) error{InvalidApiKey}!?[]const u8 {
    var it = std.mem.splitScalar(u8, raw, ',');
    var selected: ?[]const u8 = null;
    while (it.next()) |part| {
        const key = std.mem.trim(u8, part, " \t\r\n\x0b\x0c");
        if (key.len == 0) continue;
        if (!isValidApiKeyToken(key)) return error.InvalidApiKey;
        if (selected == null) selected = key;
    }
    return selected;
}

/// Returns true if `candidate` matches any valid trimmed entry in `raw_list`.
pub fn keyMatchesList(candidate: []const u8, raw_list: []const u8) bool {
    var it = std.mem.splitScalar(u8, raw_list, ',');
    while (it.next()) |part| {
        const key = std.mem.trim(u8, part, " \t\r\n\x0b\x0c");
        if (key.len > 0 and std.mem.eql(u8, candidate, key)) return true;
    }
    return false;
}

/// Escapes `s` for inclusion inside double-quoted JSON or TOML basic strings.
pub fn writeJsonInner(w: *std.Io.Writer, s: []const u8) !void {
    for (s) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (ch < 0x20) try w.print("\\u00{x:0>2}", .{ch}) else try w.writeByte(ch),
    };
}

/// Writes `s` as a valid JSON string literal including surrounding quotes.
pub fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    try writeJsonInner(w, s);
    try w.writeByte('"');
}

/// Writes `s` as a valid TOML basic string literal including surrounding quotes.
pub fn writeTomlString(w: *std.Io.Writer, s: []const u8) !void {
    try writeJsonString(w, s);
}

const StateEnvelope = struct {
    version: u32 = 2,
    targets: std.json.ArrayHashMap(Ownership),
};

/// Parses setup ownership state JSON into a target-keyed ownership map.
pub fn parseStateMap(a: Allocator, existing: ?[]const u8) !StateMap {
    var out: StateMap = .empty;
    const raw = existing orelse return out;
    if (std.mem.trim(u8, raw, " \t\r\n").len == 0) return out;
    const parsed = json_typed.parseFromSliceLeaky(StateEnvelope, a, raw, .{
        .allocate = .alloc_always,
        .ignore_unknown_fields = true,
    }) catch return error.MalformedState;
    var it = parsed.targets.map.iterator();
    while (it.next()) |kv| try out.put(a, kv.key_ptr.*, kv.value_ptr.*);
    return out;
}

/// Serializes the target-keyed ownership map as indented JSON.
pub fn formatStateMap(a: Allocator, map: StateMap) ![]u8 {
    var targets: std.json.ArrayHashMap(Ownership) = .{};
    var it = map.iterator();
    while (it.next()) |kv| {
        if (!kv.value_ptr.isEmpty()) try targets.map.put(a, kv.key_ptr.*, kv.value_ptr.*);
    }
    const body = try std.json.Stringify.valueAlloc(a, StateEnvelope{ .version = 2, .targets = targets }, .{
        .whitespace = .indent_2,
    });
    return std.fmt.allocPrint(a, "{s}\n", .{body});
}
