//! Ownership-preserving Codex `config.toml` merger, uninstaller, and strict checker.
const std = @import("std");
const st = @import("setup_agents_state.zig");
const bench_args = @import("bench_args.zig");
const tp = @import("setup_agents_toml_parse.zig");
const Allocator = std.mem.Allocator;

pub const TomlError = tp.TomlError;
pub const parseDocument = tp.parseDocument;

const Edit = struct { start: usize, end: usize, order: usize = 0, text: []const u8 };
const OwnedSlot = struct { key: []const u8, backup: ?st.KeyBackup };
const tf_provider_path = [_][]const u8{ "model_providers", "tensorfold" };
const tf_mcp_path = [_][]const u8{ "mcp_servers", "tensorfold" };

fn tomlQuoted(a: Allocator, s: []const u8) ![]u8 {
    var buf: std.Io.Writer.Allocating = .init(a);
    try st.writeTomlString(&buf.writer, s);
    return buf.written();
}

fn applyEdits(a: Allocator, src: []const u8, edits: []Edit) ![]u8 {
    for (edits, 0..) |*ed, idx| ed.order = idx;
    std.mem.sort(Edit, edits, {}, struct {
        fn less(_: void, lhs: Edit, rhs: Edit) bool {
            if (lhs.start != rhs.start) return lhs.start > rhs.start;
            if (lhs.end != rhs.end) return lhs.end > rhs.end;
            return lhs.order > rhs.order;
        }
    }.less);
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, src);
    for (edits) |ed| {
        const tail = try a.dupe(u8, out.items[ed.end..]);
        out.shrinkRetainingCapacity(ed.start);
        try out.appendSlice(a, ed.text);
        try out.appendSlice(a, tail);
    }
    while (out.items.len >= 2 and out.items[out.items.len - 1] == '\n' and out.items[out.items.len - 2] == '\n') {
        out.shrinkRetainingCapacity(out.items.len - 1);
    }
    if (out.items.len > 0 and out.items[out.items.len - 1] != '\n') try out.append(a, '\n');
    return out.items;
}

fn upsertKey(
    a: Allocator,
    src: []const u8,
    entries: []const tp.KeyVal,
    key: []const u8,
    new_raw_val: []const u8,
    backup: *?st.KeyBackup,
    edits: *std.ArrayList(Edit),
    missing_lines: *std.ArrayList(u8),
) !void {
    if (tp.findKey(entries, key)) |kv| {
        const old_raw = src[kv.val_start..kv.val_end];
        st.recordBackup(backup, old_raw, new_raw_val);
        if (!std.mem.eql(u8, old_raw, new_raw_val)) {
            try edits.append(a, .{ .start = kv.val_start, .end = kv.val_end, .text = new_raw_val });
        }
    } else {
        st.recordBackup(backup, null, new_raw_val);
        try missing_lines.appendSlice(a, try std.fmt.allocPrint(a, "{s} = {s}\n", .{ key, new_raw_val }));
    }
}

fn tableInsertPos(src: []const u8, end: usize) usize {
    var pos = end;
    while (pos > 0 and (src[pos - 1] == '\n' or src[pos - 1] == '\r')) pos -= 1;
    if (pos < end and src[pos] == '\r') pos += 1;
    if (pos < end and src[pos] == '\n') pos += 1;
    return pos;
}

/// Structure- and ownership-preserving Codex `config.toml` merger with full TOML 1.0 validation.
pub fn mergeCodexToml(
    a: Allocator,
    existing: ?[]const u8,
    url: []const u8,
    model: []const u8,
    include_mcp: bool,
    own: *st.Ownership,
) ![]u8 {
    const src = existing orelse "";
    const doc = try tp.parseDocument(a, src);
    if (tp.hasRootKeyCollision(doc, "model") or tp.hasRootKeyCollision(doc, "model_provider")) {
        return error.UnsupportedToml;
    }
    if (tp.hasCollidingManagedDef(doc, &tf_provider_path)) return error.UnsupportedToml;
    if (include_mcp and tp.hasCollidingManagedDef(doc, &tf_mcp_path)) return error.UnsupportedToml;

    var edits: std.ArrayList(Edit) = .empty;
    var root_add: std.ArrayList(u8) = .empty;
    const model_raw = try tomlQuoted(a, model);
    try upsertKey(a, src, doc.root_entries, "model", model_raw, &own.codex_model, &edits, &root_add);
    try upsertKey(a, src, doc.root_entries, "model_provider", "\"tensorfold\"", &own.codex_provider, &edits, &root_add);
    if (root_add.items.len > 0) {
        const pos = tableInsertPos(src, doc.root_end);
        const prefix = if (pos > 0 and src[pos - 1] != '\n') "\n" else "";
        const suffix = if (doc.tables.len > 0 and pos == doc.root_end) "\n" else "";
        try edits.append(a, .{
            .start = pos,
            .end = pos,
            .text = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ prefix, root_add.items, suffix }),
        });
    }

    const url_v1 = try tomlQuoted(a, try std.fmt.allocPrint(a, "{s}/v1", .{url}));
    var tail_append: std.ArrayList(u8) = .empty;
    if (tp.findTable(doc, &tf_provider_path)) |tb| {
        if (!own.endpoint_owned) own.created_provider = false;
        var add: std.ArrayList(u8) = .empty;
        try upsertKey(a, src, tb.entries.items, "name", "\"TensorFold\"", &own.codex_prov_name, &edits, &add);
        try upsertKey(a, src, tb.entries.items, "base_url", url_v1, &own.codex_prov_url, &edits, &add);
        try upsertKey(a, src, tb.entries.items, "env_key", "\"TENSORFOLD_API_KEY\"", &own.codex_prov_env, &edits, &add);
        try upsertKey(a, src, tb.entries.items, "wire_api", "\"responses\"", &own.codex_prov_wire, &edits, &add);
        if (add.items.len > 0) {
            const pos = tableInsertPos(src, tb.end);
            const prefix = if (pos > 0 and src[pos - 1] != '\n') "\n" else "";
            try edits.append(a, .{ .start = pos, .end = pos, .text = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, add.items }) });
        }
    } else {
        own.created_provider = true;
        st.recordBackup(&own.codex_prov_name, null, "\"TensorFold\"");
        st.recordBackup(&own.codex_prov_url, null, url_v1);
        st.recordBackup(&own.codex_prov_env, null, "\"TENSORFOLD_API_KEY\"");
        st.recordBackup(&own.codex_prov_wire, null, "\"responses\"");
        try tail_append.appendSlice(a, try std.fmt.allocPrint(
            a,
            "\n[model_providers.tensorfold]\nname = \"TensorFold\"\nbase_url = {s}\nenv_key = \"TENSORFOLD_API_KEY\"\nwire_api = \"responses\"\n",
            .{url_v1},
        ));
    }

    if (include_mcp) {
        if (tp.findTable(doc, &tf_mcp_path)) |tb| {
            if (!own.mcp_owned) own.created_mcp = false;
            var add: std.ArrayList(u8) = .empty;
            try upsertKey(a, src, tb.entries.items, "command", "\"tensorfold\"", &own.codex_mcp_cmd, &edits, &add);
            try upsertKey(a, src, tb.entries.items, "args", "[\"mcp\"]", &own.codex_mcp_args, &edits, &add);
            if (tp.findKey(tb.entries.items, "tool_timeout_sec") == null) {
                st.recordBackup(&own.codex_mcp_timeout, null, "3600");
                try add.appendSlice(a, "tool_timeout_sec = 3600\n");
            }
            if (add.items.len > 0) {
                const pos = tableInsertPos(src, tb.end);
                const prefix = if (pos > 0 and src[pos - 1] != '\n') "\n" else "";
                try edits.append(a, .{ .start = pos, .end = pos, .text = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, add.items }) });
            }
        } else {
            own.created_mcp = true;
            st.recordBackup(&own.codex_mcp_cmd, null, "\"tensorfold\"");
            st.recordBackup(&own.codex_mcp_args, null, "[\"mcp\"]");
            st.recordBackup(&own.codex_mcp_timeout, null, "3600");
            try tail_append.appendSlice(
                a,
                "\n[mcp_servers.tensorfold]\ncommand = \"tensorfold\"\nargs = [\"mcp\"]\ntool_timeout_sec = 3600\n",
            );
        }
        own.mcp_owned = true;
    }
    own.endpoint_owned = true;

    if (tail_append.items.len > 0) {
        try edits.append(a, .{ .start = src.len, .end = src.len, .text = tail_append.items });
    }
    const merged = try applyEdits(a, src, edits.items);
    _ = try tp.parseDocument(a, merged);
    return merged;
}

fn revertKey(
    a: Allocator,
    src: []const u8,
    entries: []const tp.KeyVal,
    key: []const u8,
    backup: ?st.KeyBackup,
    edits: *std.ArrayList(Edit),
) !bool {
    const b = backup orelse return false;
    const kv = tp.findKey(entries, key) orelse return false;
    if (!std.mem.eql(u8, src[kv.val_start..kv.val_end], b.written)) return false;
    if (b.had_prev) {
        try edits.append(a, .{ .start = kv.val_start, .end = kv.val_end, .text = b.prev.? });
    } else {
        try edits.append(a, .{ .start = kv.stmt_start, .end = kv.stmt_end, .text = "" });
    }
    return true;
}

fn tableHasOnlyUnmodifiedOwned(src: []const u8, tb: *const tp.TableBlock, slots: []const OwnedSlot) bool {
    if (std.mem.indexOfScalar(u8, src[tb.body_start..tb.end], '#') != null) return false;
    for (tb.entries.items) |kv| {
        if (kv.path.len != 1) return false;
        var matched = false;
        for (slots) |s| if (std.mem.eql(u8, kv.path[0], s.key)) {
            const b = s.backup orelse return false;
            if (b.had_prev or !std.mem.eql(u8, src[kv.val_start..kv.val_end], b.written)) return false;
            matched = true;
            break;
        };
        if (!matched) return false;
    }
    return true;
}

/// Ownership-preserving Codex `config.toml` uninstaller respecting `--no-mcp` and user edits.
pub fn uninstallCodexToml(a: Allocator, existing: ?[]const u8, own: *st.Ownership, include_mcp: bool) !?[]u8 {
    const src = existing orelse return null;
    const doc = try tp.parseDocument(a, src);
    if (!own.endpoint_owned and !(include_mcp and own.mcp_owned)) return null;

    var edits: std.ArrayList(Edit) = .empty;
    var changed = false;
    if (own.endpoint_owned) {
        if (try revertKey(a, src, doc.root_entries, "model", own.codex_model, &edits)) changed = true;
        if (try revertKey(a, src, doc.root_entries, "model_provider", own.codex_provider, &edits)) changed = true;
        if (tp.findTable(doc, &tf_provider_path)) |tb| {
            const pslots = [_]OwnedSlot{
                .{ .key = "name", .backup = own.codex_prov_name },
                .{ .key = "base_url", .backup = own.codex_prov_url },
                .{ .key = "env_key", .backup = own.codex_prov_env },
                .{ .key = "wire_api", .backup = own.codex_prov_wire },
            };
            if (own.created_provider and tableHasOnlyUnmodifiedOwned(src, tb, &pslots)) {
                try edits.append(a, .{ .start = tb.header_start, .end = tb.end, .text = "" });
                changed = true;
            } else {
                if (try revertKey(a, src, tb.entries.items, "name", own.codex_prov_name, &edits)) changed = true;
                if (try revertKey(a, src, tb.entries.items, "base_url", own.codex_prov_url, &edits)) changed = true;
                if (try revertKey(a, src, tb.entries.items, "env_key", own.codex_prov_env, &edits)) changed = true;
                if (try revertKey(a, src, tb.entries.items, "wire_api", own.codex_prov_wire, &edits)) changed = true;
            }
        }
        own.endpoint_owned = false;
        own.created_provider = false;
        own.codex_model = null;
        own.codex_provider = null;
        own.codex_prov_name = null;
        own.codex_prov_url = null;
        own.codex_prov_env = null;
        own.codex_prov_wire = null;
    }
    if (include_mcp and own.mcp_owned) {
        if (tp.findTable(doc, &tf_mcp_path)) |tb| {
            const mslots = [_]OwnedSlot{
                .{ .key = "command", .backup = own.codex_mcp_cmd },
                .{ .key = "args", .backup = own.codex_mcp_args },
                .{ .key = "tool_timeout_sec", .backup = own.codex_mcp_timeout },
            };
            if (own.created_mcp and tableHasOnlyUnmodifiedOwned(src, tb, &mslots)) {
                try edits.append(a, .{ .start = tb.header_start, .end = tb.end, .text = "" });
                changed = true;
            } else {
                if (try revertKey(a, src, tb.entries.items, "command", own.codex_mcp_cmd, &edits)) changed = true;
                if (try revertKey(a, src, tb.entries.items, "args", own.codex_mcp_args, &edits)) changed = true;
                if (try revertKey(a, src, tb.entries.items, "tool_timeout_sec", own.codex_mcp_timeout, &edits)) changed = true;
            }
        }
        own.mcp_owned = false;
        own.created_mcp = false;
        own.codex_mcp_cmd = null;
        own.codex_mcp_args = null;
        own.codex_mcp_timeout = null;
    }
    if (!changed) return null;
    const out = try applyEdits(a, src, edits.items);
    _ = try tp.parseDocument(a, out);
    return out;
}

/// Validates Codex `config.toml` for usable root model, provider table, and optional MCP args.
pub fn checkCodexToml(a: Allocator, existing: ?[]const u8, spec: st.CheckSpec) !st.CheckOutcome {
    const src = existing orelse return .{ .configured = false, .detail = "config.toml not found" };
    const doc = try tp.parseDocument(a, src);
    const prov_kv = tp.findKey(doc.root_entries, "model_provider") orelse
        return .{ .configured = false, .detail = "missing root model_provider" };
    if (prov_kv.str_val == null or !std.mem.eql(u8, prov_kv.str_val.?, "tensorfold")) {
        return .{ .configured = false, .detail = "model_provider is not tensorfold" };
    }
    const model_kv = tp.findKey(doc.root_entries, "model") orelse
        return .{ .configured = false, .detail = "missing root model" };
    if (model_kv.str_val == null or model_kv.str_val.?.len == 0) {
        return .{ .configured = false, .detail = "empty root model" };
    }
    if (spec.model_explicit and !std.mem.eql(u8, model_kv.str_val.?, spec.model)) {
        return .{ .configured = false, .detail = "model does not match --model" };
    }
    const tb = tp.findTable(doc, &tf_provider_path) orelse
        return .{ .configured = false, .detail = "missing [model_providers.tensorfold]" };
    const url_kv = tp.findKey(tb.entries.items, "base_url") orelse
        return .{ .configured = false, .detail = "missing provider base_url" };
    const got_url = url_kv.str_val orelse return .{ .configured = false, .detail = "invalid provider base_url" };
    if (!bench_args.isValidHttpUrl(got_url)) return .{ .configured = false, .detail = "invalid provider base_url" };
    const want_url = try std.fmt.allocPrint(a, "{s}/v1", .{spec.url});
    if (spec.url_explicit and !std.mem.eql(u8, got_url, want_url)) {
        return .{ .configured = false, .detail = "base_url does not match --url" };
    }
    const wire_kv = tp.findKey(tb.entries.items, "wire_api") orelse
        return .{ .configured = false, .detail = "missing provider wire_api" };
    if (wire_kv.str_val == null or !std.mem.eql(u8, wire_kv.str_val.?, "responses")) {
        return .{ .configured = false, .detail = "wire_api is not responses" };
    }
    const env_kv = tp.findKey(tb.entries.items, "env_key") orelse
        return .{ .configured = false, .detail = "missing provider env_key" };
    if (env_kv.str_val == null or env_kv.str_val.?.len == 0) {
        return .{ .configured = false, .detail = "empty provider env_key" };
    }
    if (spec.include_mcp) {
        const mtb = tp.findTable(doc, &tf_mcp_path) orelse
            return .{ .configured = false, .detail = "missing [mcp_servers.tensorfold]" };
        const cmd_kv = tp.findKey(mtb.entries.items, "command") orelse
            return .{ .configured = false, .detail = "missing MCP command" };
        if (cmd_kv.str_val == null or !st.isTensorfoldCommand(cmd_kv.str_val.?)) {
            return .{ .configured = false, .detail = "MCP command is not tensorfold" };
        }
        const args_kv = tp.findKey(mtb.entries.items, "args") orelse
            return .{ .configured = false, .detail = "missing MCP args" };
        const arr = args_kv.str_array orelse return .{ .configured = false, .detail = "MCP args is not a string array" };
        if (arr.len == 0 or !std.mem.eql(u8, arr[0], "mcp")) {
            return .{ .configured = false, .detail = "MCP args must start with \"mcp\"" };
        }
    }
    return .{ .configured = true, .detail = got_url };
}

fn collectTomlSecretEdits(a: Allocator, entries: []const tp.KeyVal, edits: *std.ArrayList(Edit)) !void {
    for (entries) |kv| {
        if (kv.path.len == 0) continue;
        const leaf = kv.path[kv.path.len - 1];
        if (!st.isSecretKeyName(leaf)) continue;
        const val = kv.str_val orelse continue;
        if (val.len == 0 or st.isEnvPlaceholder(val)) continue;
        try edits.append(a, .{ .start = kv.val_start, .end = kv.val_end, .text = try tomlQuoted(a, st.redacted_secret) });
    }
}

/// Returns an output-only redacted copy of a Codex `config.toml` preview body.
pub fn redactCodexPreview(a: Allocator, src: []const u8) ![]u8 {
    const doc = tp.parseDocument(a, src) catch return a.dupe(u8, src);
    var edits: std.ArrayList(Edit) = .empty;
    try collectTomlSecretEdits(a, doc.root_entries, &edits);
    for (doc.tables) |tb| try collectTomlSecretEdits(a, tb.entries.items, &edits);
    for (doc.inline_entries) |ie| {
        if (ie.path.len == 0 or ie.str_val.len == 0 or st.isEnvPlaceholder(ie.str_val)) continue;
        if (!st.isSecretKeyName(ie.path[ie.path.len - 1])) continue;
        try edits.append(a, .{ .start = ie.val_start, .end = ie.val_end, .text = try tomlQuoted(a, st.redacted_secret) });
    }
    if (edits.items.len == 0) return a.dupe(u8, src);
    return applyEdits(a, src, edits.items);
}
