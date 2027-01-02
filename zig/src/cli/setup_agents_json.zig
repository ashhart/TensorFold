//! JSON object helpers, full-value ownership tracking, strict MCP checks, and preview redaction.
const std = @import("std");
const st = @import("setup_agents_state.zig");
const Allocator = std.mem.Allocator;

pub const FormatError = error{MalformedJson};

pub fn miss(detail: []const u8) st.CheckOutcome {
    return .{ .configured = false, .detail = detail };
}

pub fn parseJsonObject(a: Allocator, existing: ?[]const u8) !std.json.ObjectMap {
    const raw = existing orelse return .empty;
    if (std.mem.trim(u8, raw, " \t\r\n").len == 0) return .empty;
    const val = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{ .allocate = .alloc_always }) catch
        return error.MalformedJson;
    return if (val == .object) val.object else error.MalformedJson;
}

pub fn ensureObject(a: Allocator, parent: *std.json.ObjectMap, key: []const u8) !*std.json.ObjectMap {
    const gop = try parent.getOrPut(a, key);
    if (!gop.found_existing) gop.value_ptr.* = .{ .object = .empty };
    return if (gop.value_ptr.* == .object) &gop.value_ptr.object else error.MalformedJson;
}

pub fn ensureArray(a: Allocator, parent: *std.json.ObjectMap, key: []const u8) !*std.json.Array {
    const gop = try parent.getOrPut(a, key);
    if (!gop.found_existing) gop.value_ptr.* = .{ .array = .init(a) };
    return if (gop.value_ptr.* == .array) &gop.value_ptr.array else error.MalformedJson;
}

pub fn strField(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

pub fn objField(obj: std.json.ObjectMap, key: []const u8) ?std.json.ObjectMap {
    const v = obj.get(key) orelse return null;
    return if (v == .object) v.object else null;
}

pub fn formatJson(a: Allocator, obj: std.json.ObjectMap) ![]u8 {
    const body = try std.json.Stringify.valueAlloc(a, std.json.Value{ .object = obj }, .{ .whitespace = .indent_2 });
    return std.fmt.allocPrint(a, "{s}\n", .{body});
}

pub fn compactJson(a: Allocator, val: std.json.Value) ![]u8 {
    return std.json.Stringify.valueAlloc(a, val, .{});
}

pub fn makeStringArray(a: Allocator, items: []const []const u8) !std.json.Value {
    var arr = std.json.Array.init(a);
    for (items) |s| try arr.append(.{ .string = s });
    return .{ .array = arr };
}

pub fn hasOnlyKeys(obj: std.json.ObjectMap, allowed: []const []const u8) bool {
    var it = obj.iterator();
    while (it.next()) |kv| {
        var ok = false;
        for (allowed) |k| if (std.mem.eql(u8, kv.key_ptr.*, k)) {
            ok = true;
            break;
        };
        if (!ok) return false;
    }
    return true;
}

/// Writes any JSON value while backing up the complete previous value (string, bool, array, object).
pub fn putTrackedJson(
    a: Allocator,
    obj: *std.json.ObjectMap,
    key: []const u8,
    val: std.json.Value,
    backup: *?st.KeyBackup,
) !void {
    const prev_json: ?[]const u8 = if (obj.get(key)) |old| try compactJson(a, old) else null;
    const new_json = try compactJson(a, val);
    st.recordBackup(backup, prev_json, new_json);
    try obj.put(a, key, val);
}

/// Reverts a tracked JSON field only when its current value still equals what setup wrote.
pub fn revertTrackedJson(a: Allocator, obj: *std.json.ObjectMap, key: []const u8, backup: ?st.KeyBackup) !bool {
    const b = backup orelse return false;
    const cur = obj.get(key) orelse return false;
    const cur_json = try compactJson(a, cur);
    if (!std.mem.eql(u8, cur_json, b.written)) return false;
    if (b.had_prev) {
        const prev_text = b.prev orelse return error.MalformedState;
        const restored = std.json.parseFromSliceLeaky(std.json.Value, a, prev_text, .{
            .allocate = .alloc_always,
        }) catch return error.MalformedState;
        try obj.put(a, key, restored);
    } else {
        _ = obj.orderedRemove(key);
    }
    return true;
}

/// Returns true if `key` is absent or still holds an unmodified setup-created value (`!had_prev`).
pub fn matchesTrackedJson(a: Allocator, obj: std.json.ObjectMap, key: []const u8, backup: ?st.KeyBackup) !bool {
    const cur = obj.get(key) orelse return true;
    const b = backup orelse return false;
    if (b.had_prev) return false;
    const cur_json = try compactJson(a, cur);
    return std.mem.eql(u8, cur_json, b.written);
}

/// Validates a JSON MCP `args` vector: non-empty, every element is a string, and `args[0] == "mcp"`.
pub fn isValidMcpArgs(val: std.json.Value) bool {
    if (val != .array or val.array.items.len == 0) return false;
    for (val.array.items) |item| if (item != .string) return false;
    return std.mem.eql(u8, val.array.items[0].string, "mcp");
}

/// Validates OpenCode `mcp.tensorfold.command`: every element is a string, starting with tensorfold + mcp.
pub fn isValidOpencodeMcpCmd(val: std.json.Value) bool {
    if (val != .array or val.array.items.len < 2) return false;
    for (val.array.items) |item| if (item != .string) return false;
    return st.isTensorfoldCommand(val.array.items[0].string) and
        std.mem.eql(u8, val.array.items[1].string, "mcp");
}

pub fn findNamedObject(arr: *std.json.Array, field: []const u8, needle: []const u8) ?usize {
    for (arr.items, 0..) |item, idx| if (item == .object) {
        if (strField(item.object, field)) |v| if (std.mem.eql(u8, v, needle)) return idx;
    };
    return null;
}

fn redactSecretMap(obj: *std.json.ObjectMap) void {
    var it = obj.iterator();
    while (it.next()) |kv| {
        if (!st.isSecretKeyName(kv.key_ptr.*)) continue;
        if (kv.value_ptr.* == .string) {
            const s = kv.value_ptr.string;
            if (s.len > 0 and !st.isEnvPlaceholder(s)) {
                kv.value_ptr.* = .{ .string = st.redacted_secret };
            }
        }
    }
}

/// Returns an output-only redacted copy of a Claude `settings.json` preview body.
pub fn redactClaudePreview(a: Allocator, body: []const u8) ![]u8 {
    var root = try parseJsonObject(a, body);
    if (root.getPtr("env")) |ev| if (ev.* == .object) redactSecretMap(&ev.object);
    return formatJson(a, root);
}

/// Returns an output-only redacted copy of an `mcpServers` JSON preview body.
pub fn redactMcpPreview(a: Allocator, body: []const u8) ![]u8 {
    var root = try parseJsonObject(a, body);
    if (root.getPtr("mcpServers")) |sv| if (sv.* == .object) {
        var it = sv.object.iterator();
        while (it.next()) |kv| if (kv.value_ptr.* == .object) {
            if (kv.value_ptr.object.getPtr("env")) |ev| if (ev.* == .object) redactSecretMap(&ev.object);
        };
    };
    return formatJson(a, root);
}

/// Returns an output-only redacted copy of an OpenCode `opencode.json` preview body.
pub fn redactOpencodePreview(a: Allocator, body: []const u8) ![]u8 {
    var root = try parseJsonObject(a, body);
    if (root.getPtr("provider")) |pv| if (pv.* == .object) {
        var pit = pv.object.iterator();
        while (pit.next()) |pkv| if (pkv.value_ptr.* == .object) {
            if (pkv.value_ptr.object.getPtr("options")) |ov| if (ov.* == .object) {
                redactSecretMap(&ov.object);
                if (ov.object.getPtr("headers")) |hv| if (hv.* == .object) redactSecretMap(&hv.object);
            };
        };
    };
    if (root.getPtr("mcp")) |mv| if (mv.* == .object) {
        var mit = mv.object.iterator();
        while (mit.next()) |mkv| if (mkv.value_ptr.* == .object) {
            if (mkv.value_ptr.object.getPtr("env")) |ev| if (ev.* == .object) redactSecretMap(&ev.object);
            if (mkv.value_ptr.object.getPtr("environment")) |ev| if (ev.* == .object) redactSecretMap(&ev.object);
        };
    };
    return formatJson(a, root);
}

/// Returns an output-only redacted copy of a Continue `config.json` preview body.
pub fn redactContinuePreview(a: Allocator, body: []const u8) ![]u8 {
    var root = try parseJsonObject(a, body);
    if (root.getPtr("models")) |mv| if (mv.* == .array) {
        for (mv.array.items) |*item| if (item.* == .object) redactSecretMap(&item.object);
    };
    if (root.getPtr("experimental")) |ev| if (ev.* == .object) {
        if (ev.object.getPtr("modelContextProtocolServers")) |sv| if (sv.* == .array) {
            for (sv.array.items) |*item| if (item.* == .object) {
                if (item.object.getPtr("env")) |en| if (en.* == .object) redactSecretMap(&en.object);
                if (item.object.getPtr("transport")) |tv| if (tv.* == .object) {
                    if (tv.object.getPtr("env")) |ten| if (ten.* == .object) redactSecretMap(&ten.object);
                };
            };
        };
    };
    return formatJson(a, root);
}

test "revertTrackedJson returns MalformedState when had_prev is set without prev text" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var obj: std.json.ObjectMap = .empty;
    try obj.put(a, "k", .{ .string = "v" });
    const bad: st.KeyBackup = .{ .had_prev = true, .prev = null, .written = "\"v\"" };
    try std.testing.expectError(error.MalformedState, revertTrackedJson(a, &obj, "k", bad));
}
