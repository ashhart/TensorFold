//! Ownership-preserving JSON config mergers, uninstallers, and strict verifiers for `tensorfold setup`.
const std = @import("std");
const st = @import("setup_agents_state.zig");
const bench_args = @import("bench_args.zig");
const jh = @import("setup_agents_json.zig");
const Allocator = std.mem.Allocator;

pub const FormatError = jh.FormatError;
pub const redactClaudePreview = jh.redactClaudePreview;
pub const redactMcpPreview = jh.redactMcpPreview;
pub const redactOpencodePreview = jh.redactOpencodePreview;
pub const redactContinuePreview = jh.redactContinuePreview;

pub const ClaudeMergeResult = struct {
    bytes: []u8,
    needs_api_key: bool = false,
    preserved_user_key: bool = false,
    user_key_mismatch: bool = false,
    embeds_api_key: bool = false,
};

/// Merges Claude Code `settings.json` preserving unrelated keys and respecting persistent-server credentials.
pub fn mergeClaudeSettings(
    a: Allocator,
    existing: ?[]const u8,
    url: []const u8,
    model: []const u8,
    resolved_api_key: ?[]const u8,
    own: *st.Ownership,
) !ClaudeMergeResult {
    var root = try jh.parseJsonObject(a, existing);
    const env_obj = try jh.ensureObject(a, &root, "env");
    try jh.putTrackedJson(a, env_obj, "ANTHROPIC_BASE_URL", .{ .string = url }, &own.claude_url);
    try jh.putTrackedJson(a, env_obj, st.claude_model_key, .{ .string = model }, &own.claude_model);
    try jh.putTrackedJson(a, env_obj, st.claude_traffic_key, .{ .string = "1" }, &own.claude_traffic);

    var res: ClaudeMergeResult = .{ .bytes = "" };
    if (env_obj.get("ANTHROPIC_API_KEY")) |v| if (v != .string) return error.MalformedJson;
    if (env_obj.get(st.claude_auth_key)) |v| if (v != .string) return error.MalformedJson;
    const existing_key = jh.strField(env_obj.*, "ANTHROPIC_API_KEY");
    const existing_auth = jh.strField(env_obj.*, st.claude_auth_key);
    if (existing_key != null or existing_auth != null) {
        res.embeds_api_key = true;
        const cur_key = existing_key orelse existing_auth.?;
        const owned_by_tf = if (existing_key) |k|
            if (own.claude_key_sha256) |h| std.mem.eql(u8, try st.sha256Hex(a, k), h) else false
        else
            false;
        if (owned_by_tf) {
            if (resolved_api_key) |new_key| {
                try env_obj.put(a, "ANTHROPIC_API_KEY", .{ .string = new_key });
                own.claude_key_sha256 = try st.sha256Hex(a, new_key);
            }
        } else {
            res.preserved_user_key = true;
            if (resolved_api_key) |new_key| {
                if (!std.mem.eql(u8, cur_key, new_key)) res.user_key_mismatch = true;
            }
        }
    } else if (resolved_api_key) |new_key| {
        res.embeds_api_key = true;
        try env_obj.put(a, "ANTHROPIC_API_KEY", .{ .string = new_key });
        own.claude_key_sha256 = try st.sha256Hex(a, new_key);
    } else {
        res.needs_api_key = true;
    }

    own.endpoint_owned = true;
    res.bytes = try jh.formatJson(a, root);
    return res;
}

/// Ownership-checked Claude `settings.json` uninstaller; never removes unowned provider keys.
pub fn uninstallClaudeSettings(a: Allocator, existing: ?[]const u8, own: *st.Ownership) !?[]u8 {
    if (existing == null or !own.endpoint_owned) return null;
    var root = try jh.parseJsonObject(a, existing);
    const env_val = root.getPtr("env") orelse return null;
    if (env_val.* != .object) return null;
    var changed = false;
    if (try jh.revertTrackedJson(a, &env_val.object, "ANTHROPIC_BASE_URL", own.claude_url)) changed = true;
    if (try jh.revertTrackedJson(a, &env_val.object, st.claude_model_key, own.claude_model)) changed = true;
    if (try jh.revertTrackedJson(a, &env_val.object, st.claude_traffic_key, own.claude_traffic)) changed = true;
    if (own.claude_key_sha256) |expected_hash| {
        if (jh.strField(env_val.object, "ANTHROPIC_API_KEY")) |cur| {
            if (std.mem.eql(u8, try st.sha256Hex(a, cur), expected_hash)) {
                if (env_val.object.orderedRemove("ANTHROPIC_API_KEY")) changed = true;
            }
        }
    }
    own.endpoint_owned = false;
    own.claude_url = null;
    own.claude_model = null;
    own.claude_traffic = null;
    own.claude_key_sha256 = null;
    return if (changed) try jh.formatJson(a, root) else null;
}

/// Validates Claude Code `settings.json` endpoint, model, and persistent-server credential contract.
pub fn checkClaudeSettings(a: Allocator, existing: ?[]const u8, spec: st.CheckSpec) !st.CheckOutcome {
    if (existing == null) return jh.miss("settings.json not found");
    const env_obj = jh.objField(try jh.parseJsonObject(a, existing), "env") orelse return jh.miss("missing env object");
    const got_url = jh.strField(env_obj, "ANTHROPIC_BASE_URL") orelse return jh.miss("missing ANTHROPIC_BASE_URL");
    if (!bench_args.isValidHttpUrl(got_url)) return jh.miss("invalid ANTHROPIC_BASE_URL");
    if (spec.url_explicit and !std.mem.eql(u8, got_url, spec.url)) return jh.miss("ANTHROPIC_BASE_URL does not match --url");
    const got_model = jh.strField(env_obj, st.claude_model_key) orelse return jh.miss("missing configured model");
    if (got_model.len == 0) return jh.miss("empty configured model");
    if (spec.model_explicit and !std.mem.eql(u8, got_model, spec.model)) return jh.miss("configured model does not match --model");
    const cred = jh.strField(env_obj, "ANTHROPIC_API_KEY") orelse jh.strField(env_obj, st.claude_auth_key) orelse
        return jh.miss("missing ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN (export TENSORFOLD_API_KEY and run --apply)");
    if (std.mem.trim(u8, cred, " \t\r\n").len == 0 or std.mem.eql(u8, cred, st.redacted_secret) or std.mem.eql(u8, cred, st.legacy_redacted_secret)) {
        return jh.miss("invalid Claude credential");
    }
    if (spec.api_key_env) |raw_env| {
        if (try st.parseApiKeyList(raw_env) != null and !st.keyMatchesList(cred, raw_env)) {
            return jh.miss("configured Claude API key does not match TENSORFOLD_API_KEY");
        }
    }
    return .{ .configured = true, .detail = try std.fmt.allocPrint(a, "{s} ({s})", .{ got_url, got_model }) };
}

/// Merges `mcpServers.tensorfold` in-place, backing up both `command` and `args`.
pub fn mergeMcpServersJson(a: Allocator, existing: ?[]const u8, own: *st.Ownership) ![]u8 {
    var root = try jh.parseJsonObject(a, existing);
    const servers = try jh.ensureObject(a, &root, "mcpServers");
    const existed = servers.get("tensorfold") != null;
    if (!existed) {
        own.created_mcp = true;
    } else if (!own.mcp_owned) {
        own.created_mcp = false;
    }
    const srv_obj = try jh.ensureObject(a, servers, "tensorfold");
    try jh.putTrackedJson(a, srv_obj, "command", .{ .string = "tensorfold" }, &own.mcp_cmd);
    try jh.putTrackedJson(a, srv_obj, "args", try jh.makeStringArray(a, &.{"mcp"}), &own.mcp_args);
    own.mcp_owned = true;
    return jh.formatJson(a, root);
}

/// Removes or reverts `mcpServers.tensorfold` preserving user additions and value edits.
pub fn uninstallMcpServersJson(a: Allocator, existing: ?[]const u8, own: *st.Ownership) !?[]u8 {
    if (existing == null or !own.mcp_owned) return null;
    var root = try jh.parseJsonObject(a, existing);
    const servers = root.getPtr("mcpServers") orelse return null;
    if (servers.* != .object) return null;
    const srv_ptr = servers.object.getPtr("tensorfold") orelse return null;
    var changed = false;
    if (srv_ptr.* == .object) {
        const clean_whole = own.created_mcp and
            jh.hasOnlyKeys(srv_ptr.object, &.{ "command", "args" }) and
            try jh.matchesTrackedJson(a, srv_ptr.object, "command", own.mcp_cmd) and
            try jh.matchesTrackedJson(a, srv_ptr.object, "args", own.mcp_args);
        if (clean_whole) {
            if (servers.object.orderedRemove("tensorfold")) changed = true;
        } else {
            if (try jh.revertTrackedJson(a, &srv_ptr.object, "command", own.mcp_cmd)) changed = true;
            if (try jh.revertTrackedJson(a, &srv_ptr.object, "args", own.mcp_args)) changed = true;
        }
    }
    own.mcp_owned = false;
    own.created_mcp = false;
    own.mcp_cmd = null;
    own.mcp_args = null;
    return if (changed) try jh.formatJson(a, root) else null;
}

/// Strictly verifies `mcpServers.tensorfold` has a TensorFold command and all-string `["mcp", ...]` args.
pub fn checkMcpServersJson(a: Allocator, existing: ?[]const u8) !st.CheckOutcome {
    if (existing == null) return jh.miss("MCP config not found");
    const servers = jh.objField(try jh.parseJsonObject(a, existing), "mcpServers") orelse return jh.miss("missing mcpServers object");
    const mcp_obj = jh.objField(servers, "tensorfold") orelse return jh.miss("missing mcpServers.tensorfold object");
    const cmd = jh.strField(mcp_obj, "command") orelse return jh.miss("missing mcpServers.tensorfold.command");
    if (!st.isTensorfoldCommand(cmd)) return jh.miss("mcpServers.tensorfold.command is not tensorfold");
    const args = mcp_obj.get("args") orelse return jh.miss("missing mcpServers.tensorfold.args");
    if (!jh.isValidMcpArgs(args)) return jh.miss("mcpServers.tensorfold.args must be a string array starting with \"mcp\"");
    return .{ .configured = true, .detail = "tensorfold mcp wired" };
}

fn findModelOwn(models: []const st.OpencodeModelOwn, key: []const u8) ?usize {
    for (models, 0..) |m, idx| if (std.mem.eql(u8, m.key, key)) return idx;
    return null;
}

fn opencodeModelsAllUnmodifiedOwned(
    a: Allocator,
    models_obj: std.json.ObjectMap,
    owned: []const st.OpencodeModelOwn,
) !bool {
    var it = models_obj.iterator();
    while (it.next()) |kv| {
        const idx = findModelOwn(owned, kv.key_ptr.*) orelse return false;
        const mo = owned[idx];
        if (!mo.created or kv.value_ptr.* != .object) return false;
        if (!jh.hasOnlyKeys(kv.value_ptr.object, &.{"name"})) return false;
        if (!try jh.matchesTrackedJson(a, kv.value_ptr.object, "name", mo.name)) return false;
    }
    return true;
}

/// Merges OpenCode `opencode.json` in-place, backing up colliding model names and full MCP fields.
pub fn mergeOpencodeJson(
    a: Allocator,
    existing: ?[]const u8,
    url: []const u8,
    model: []const u8,
    include_mcp: bool,
    own: *st.Ownership,
) ![]u8 {
    var root = try jh.parseJsonObject(a, existing);
    const providers = try jh.ensureObject(a, &root, "provider");
    const prov_existed = providers.get("tensorfold") != null;
    if (!prov_existed) {
        own.created_provider = true;
    } else if (!own.endpoint_owned) {
        own.created_provider = false;
    }
    const tf = try jh.ensureObject(a, providers, "tensorfold");
    try jh.putTrackedJson(a, tf, "npm", .{ .string = "@ai-sdk/openai-compatible" }, &own.opencode_npm);
    const opts_obj = try jh.ensureObject(a, tf, "options");
    const url_v1 = try std.fmt.allocPrint(a, "{s}/v1", .{url});
    try jh.putTrackedJson(a, opts_obj, "baseURL", .{ .string = url_v1 }, &own.opencode_url);

    const models_obj = try jh.ensureObject(a, tf, "models");
    const model_existed = models_obj.get(model) != null;
    var mlist: std.ArrayList(st.OpencodeModelOwn) = .empty;
    try mlist.appendSlice(a, own.opencode_models);
    const midx = findModelOwn(mlist.items, model) orelse blk: {
        try mlist.append(a, .{ .key = model, .created = !model_existed, .name = null });
        break :blk mlist.items.len - 1;
    };
    if (!model_existed) mlist.items[midx].created = true;
    const m_obj = try jh.ensureObject(a, models_obj, model);
    try jh.putTrackedJson(a, m_obj, "name", .{ .string = model }, &mlist.items[midx].name);
    own.opencode_models = mlist.items;
    own.endpoint_owned = true;

    if (include_mcp) {
        const mcp = try jh.ensureObject(a, &root, "mcp");
        const mcp_existed = mcp.get("tensorfold") != null;
        if (!mcp_existed) {
            own.created_mcp = true;
        } else if (!own.mcp_owned) {
            own.created_mcp = false;
        }
        const m = try jh.ensureObject(a, mcp, "tensorfold");
        try jh.putTrackedJson(a, m, "type", .{ .string = "local" }, &own.opencode_mcp_type);
        try jh.putTrackedJson(a, m, "command", try jh.makeStringArray(a, &.{ "tensorfold", "mcp" }), &own.opencode_mcp_cmd);
        try jh.putTrackedJson(a, m, "enabled", .{ .bool = true }, &own.opencode_mcp_enabled);
        own.mcp_owned = true;
    }
    return jh.formatJson(a, root);
}

/// Ownership-preserving OpenCode `opencode.json` uninstaller preserving user fields and edits.
pub fn uninstallOpencodeJson(a: Allocator, existing: ?[]const u8, own: *st.Ownership, include_mcp: bool) !?[]u8 {
    if (existing == null or (!own.endpoint_owned and !(include_mcp and own.mcp_owned))) return null;
    var root = try jh.parseJsonObject(a, existing);
    var changed = false;
    if (own.endpoint_owned) {
        if (root.getPtr("provider")) |pv| if (pv.* == .object) {
            if (pv.object.getPtr("tensorfold")) |tfv| if (tfv.* == .object) {
                const top_ok = jh.hasOnlyKeys(tfv.object, &.{ "npm", "options", "models" }) and
                    try jh.matchesTrackedJson(a, tfv.object, "npm", own.opencode_npm);
                const opt_ok = if (tfv.object.get("options")) |ov|
                    ov == .object and jh.hasOnlyKeys(ov.object, &.{"baseURL"}) and
                        try jh.matchesTrackedJson(a, ov.object, "baseURL", own.opencode_url)
                else
                    true;
                const mod_ok = if (tfv.object.get("models")) |mv|
                    mv == .object and try opencodeModelsAllUnmodifiedOwned(a, mv.object, own.opencode_models)
                else
                    true;
                if (own.created_provider and top_ok and opt_ok and mod_ok) {
                    if (pv.object.orderedRemove("tensorfold")) changed = true;
                } else {
                    if (try jh.revertTrackedJson(a, &tfv.object, "npm", own.opencode_npm)) changed = true;
                    if (tfv.object.getPtr("options")) |ov| if (ov.* == .object) {
                        if (try jh.revertTrackedJson(a, &ov.object, "baseURL", own.opencode_url)) changed = true;
                    };
                    if (tfv.object.getPtr("models")) |mv| if (mv.* == .object) {
                        for (own.opencode_models) |mo| {
                            if (mv.object.getPtr(mo.key)) |mev| if (mev.* == .object) {
                                const del_model = mo.created and
                                    jh.hasOnlyKeys(mev.object, &.{"name"}) and
                                    try jh.matchesTrackedJson(a, mev.object, "name", mo.name);
                                if (del_model) {
                                    if (mv.object.orderedRemove(mo.key)) changed = true;
                                } else {
                                    if (try jh.revertTrackedJson(a, &mev.object, "name", mo.name)) changed = true;
                                }
                            };
                        }
                    };
                }
            };
        };
        own.endpoint_owned = false;
        own.created_provider = false;
        own.opencode_models = &.{};
        own.opencode_npm = null;
        own.opencode_url = null;
    }
    if (include_mcp and own.mcp_owned) {
        if (root.getPtr("mcp")) |mv| if (mv.* == .object) {
            if (mv.object.getPtr("tensorfold")) |tv| if (tv.* == .object) {
                const clean_mcp = own.created_mcp and
                    jh.hasOnlyKeys(tv.object, &.{ "type", "command", "enabled" }) and
                    try jh.matchesTrackedJson(a, tv.object, "type", own.opencode_mcp_type) and
                    try jh.matchesTrackedJson(a, tv.object, "command", own.opencode_mcp_cmd) and
                    try jh.matchesTrackedJson(a, tv.object, "enabled", own.opencode_mcp_enabled);
                if (clean_mcp) {
                    if (mv.object.orderedRemove("tensorfold")) changed = true;
                } else {
                    if (try jh.revertTrackedJson(a, &tv.object, "type", own.opencode_mcp_type)) changed = true;
                    if (try jh.revertTrackedJson(a, &tv.object, "command", own.opencode_mcp_cmd)) changed = true;
                    if (try jh.revertTrackedJson(a, &tv.object, "enabled", own.opencode_mcp_enabled)) changed = true;
                }
            };
        };
        own.mcp_owned = false;
        own.created_mcp = false;
        own.opencode_mcp_type = null;
        own.opencode_mcp_cmd = null;
        own.opencode_mcp_enabled = null;
    }
    return if (changed) try jh.formatJson(a, root) else null;
}

/// Strictly validates OpenCode `opencode.json` provider, model, and all-string MCP command array.
pub fn checkOpencodeJson(a: Allocator, existing: ?[]const u8, spec: st.CheckSpec) !st.CheckOutcome {
    if (existing == null) return jh.miss("opencode.json not found");
    const root = try jh.parseJsonObject(a, existing);
    const prov = jh.objField(root, "provider") orelse return jh.miss("missing provider object");
    const tf = jh.objField(prov, "tensorfold") orelse return jh.miss("missing provider.tensorfold object");
    const npm = jh.strField(tf, "npm") orelse return jh.miss("missing provider.tensorfold.npm");
    if (npm.len == 0) return jh.miss("empty provider.tensorfold.npm");
    const opts_o = jh.objField(tf, "options") orelse return jh.miss("missing provider.tensorfold.options");
    const base_url = jh.strField(opts_o, "baseURL") orelse return jh.miss("missing baseURL");
    if (!bench_args.isValidHttpUrl(base_url)) return jh.miss("invalid baseURL");
    const want_url = try std.fmt.allocPrint(a, "{s}/v1", .{spec.url});
    if (spec.url_explicit and !std.mem.eql(u8, base_url, want_url)) return jh.miss("baseURL does not match --url");
    const models_o = jh.objField(tf, "models") orelse return jh.miss("missing provider.tensorfold.models");
    if (models_o.count() == 0) return jh.miss("empty provider.tensorfold.models");
    if (spec.model_explicit) {
        const m_obj = jh.objField(models_o, spec.model) orelse return jh.miss("configured model does not match --model");
        const m_name = jh.strField(m_obj, "name") orelse return jh.miss("configured model missing name");
        if (m_name.len == 0) return jh.miss("configured model has empty name");
    } else {
        var any_valid = false;
        var it = models_o.iterator();
        while (it.next()) |kv| if (kv.value_ptr.* == .object) {
            if (jh.strField(kv.value_ptr.object, "name")) |n| if (n.len > 0) {
                any_valid = true;
            };
        };
        if (!any_valid) return jh.miss("provider.tensorfold.models has no valid model entry");
    }
    if (spec.include_mcp) {
        const mcp_o = jh.objField(root, "mcp") orelse return jh.miss("missing mcp object");
        const tm = jh.objField(mcp_o, "tensorfold") orelse return jh.miss("missing mcp.tensorfold object");
        const t = jh.strField(tm, "type") orelse return jh.miss("missing mcp.tensorfold.type");
        if (!std.mem.eql(u8, t, "local")) return jh.miss("mcp.tensorfold.type must be \"local\"");
        const en = tm.get("enabled") orelse return jh.miss("missing mcp.tensorfold.enabled");
        if (en != .bool or !en.bool) return jh.miss("mcp.tensorfold.enabled must be true");
        const cmd = tm.get("command") orelse return jh.miss("missing mcp.tensorfold.command");
        if (!jh.isValidOpencodeMcpCmd(cmd)) {
            return jh.miss("mcp.tensorfold.command must be a string array starting with [\"tensorfold\", \"mcp\"]");
        }
    }
    return .{ .configured = true, .detail = base_url };
}

/// Merges Continue `config.json` in-place, backing up all overwritten model and MCP transport fields.
pub fn mergeContinueJson(
    a: Allocator,
    existing: ?[]const u8,
    url: []const u8,
    model: []const u8,
    include_mcp: bool,
    own: *st.Ownership,
) ![]u8 {
    var root = try jh.parseJsonObject(a, existing);
    const models = try jh.ensureArray(a, &root, "models");
    const url_v1 = try std.fmt.allocPrint(a, "{s}/v1", .{url});
    const m_idx = if (jh.findNamedObject(models, "title", "TensorFold")) |idx| blk: {
        if (!own.endpoint_owned) own.created_provider = false;
        break :blk idx;
    } else blk: {
        own.created_provider = true;
        var m_new = std.json.ObjectMap.empty;
        try m_new.put(a, "title", .{ .string = "TensorFold" });
        try models.append(.{ .object = m_new });
        break :blk models.items.len - 1;
    };
    const m_obj = &models.items[m_idx].object;
    try jh.putTrackedJson(a, m_obj, "provider", .{ .string = "openai" }, &own.continue_provider);
    try jh.putTrackedJson(a, m_obj, "model", .{ .string = model }, &own.continue_model);
    try jh.putTrackedJson(a, m_obj, "apiBase", .{ .string = url_v1 }, &own.continue_url);
    if (m_obj.get("apiKey") == null) {
        try jh.putTrackedJson(a, m_obj, "apiKey", .{ .string = "${TENSORFOLD_API_KEY}" }, &own.continue_key);
    }
    own.endpoint_owned = true;
    if (include_mcp) {
        const exp = try jh.ensureObject(a, &root, "experimental");
        const servers = try jh.ensureArray(a, exp, "modelContextProtocolServers");
        const s_idx = if (jh.findNamedObject(servers, "name", "tensorfold")) |idx| blk: {
            if (!own.mcp_owned) own.created_mcp = false;
            break :blk idx;
        } else blk: {
            own.created_mcp = true;
            var srv = std.json.ObjectMap.empty;
            try srv.put(a, "name", .{ .string = "tensorfold" });
            try servers.append(.{ .object = srv });
            break :blk servers.items.len - 1;
        };
        const s_obj = &servers.items[s_idx].object;
        const had_transport = s_obj.get("transport") != null;
        if (!had_transport) {
            own.created_mcp_transport = true;
        } else if (!own.mcp_owned) {
            own.created_mcp_transport = false;
        }
        const transport = try jh.ensureObject(a, s_obj, "transport");
        try jh.putTrackedJson(a, transport, "type", .{ .string = "stdio" }, &own.continue_mcp_type);
        try jh.putTrackedJson(a, transport, "command", .{ .string = "tensorfold" }, &own.mcp_cmd);
        try jh.putTrackedJson(a, transport, "args", try jh.makeStringArray(a, &.{"mcp"}), &own.mcp_args);
        own.mcp_owned = true;
    }
    return jh.formatJson(a, root);
}

/// Ownership-preserving Continue `config.json` uninstaller preserving user edits and MCP fields.
pub fn uninstallContinueJson(a: Allocator, existing: ?[]const u8, own: *st.Ownership, include_mcp: bool) !?[]u8 {
    if (existing == null or (!own.endpoint_owned and !(include_mcp and own.mcp_owned))) return null;
    var root = try jh.parseJsonObject(a, existing);
    var changed = false;
    if (own.endpoint_owned) {
        if (root.getPtr("models")) |mv| if (mv.* == .array) {
            if (jh.findNamedObject(&mv.array, "title", "TensorFold")) |idx| {
                const obj = &mv.array.items[idx].object;
                const clean_model = own.created_provider and
                    jh.hasOnlyKeys(obj.*, &.{ "title", "provider", "model", "apiBase", "apiKey" }) and
                    try jh.matchesTrackedJson(a, obj.*, "provider", own.continue_provider) and
                    try jh.matchesTrackedJson(a, obj.*, "model", own.continue_model) and
                    try jh.matchesTrackedJson(a, obj.*, "apiBase", own.continue_url) and
                    try jh.matchesTrackedJson(a, obj.*, "apiKey", own.continue_key);
                if (clean_model) {
                    _ = mv.array.orderedRemove(idx);
                    changed = true;
                } else {
                    if (try jh.revertTrackedJson(a, obj, "provider", own.continue_provider)) changed = true;
                    if (try jh.revertTrackedJson(a, obj, "model", own.continue_model)) changed = true;
                    if (try jh.revertTrackedJson(a, obj, "apiBase", own.continue_url)) changed = true;
                    if (try jh.revertTrackedJson(a, obj, "apiKey", own.continue_key)) changed = true;
                }
            }
        };
        own.endpoint_owned = false;
        own.created_provider = false;
        own.continue_provider = null;
        own.continue_model = null;
        own.continue_url = null;
        own.continue_key = null;
    }
    if (include_mcp and own.mcp_owned) {
        if (root.getPtr("experimental")) |ev| if (ev.* == .object) {
            if (ev.object.getPtr("modelContextProtocolServers")) |sv| if (sv.* == .array) {
                if (jh.findNamedObject(&sv.array, "name", "tensorfold")) |idx| {
                    const obj = &sv.array.items[idx].object;
                    const tr_clean = if (obj.get("transport")) |tv|
                        tv == .object and jh.hasOnlyKeys(tv.object, &.{ "type", "command", "args" }) and
                            try jh.matchesTrackedJson(a, tv.object, "type", own.continue_mcp_type) and
                            try jh.matchesTrackedJson(a, tv.object, "command", own.mcp_cmd) and
                            try jh.matchesTrackedJson(a, tv.object, "args", own.mcp_args)
                    else
                        true;
                    if (own.created_mcp and jh.hasOnlyKeys(obj.*, &.{ "name", "transport" }) and tr_clean) {
                        _ = sv.array.orderedRemove(idx);
                        changed = true;
                    } else if (obj.getPtr("transport")) |tv| if (tv.* == .object) {
                        if (try jh.revertTrackedJson(a, &tv.object, "type", own.continue_mcp_type)) changed = true;
                        if (try jh.revertTrackedJson(a, &tv.object, "command", own.mcp_cmd)) changed = true;
                        if (try jh.revertTrackedJson(a, &tv.object, "args", own.mcp_args)) changed = true;
                        if (own.created_mcp_transport and tv.object.count() == 0) {
                            if (obj.orderedRemove("transport")) changed = true;
                        }
                    };
                }
            };
        };
        own.mcp_owned = false;
        own.created_mcp = false;
        own.created_mcp_transport = false;
        own.continue_mcp_type = null;
        own.mcp_cmd = null;
        own.mcp_args = null;
    }
    return if (changed) try jh.formatJson(a, root) else null;
}

/// Strictly validates Continue `config.json` model fields and all-string MCP transport args.
pub fn checkContinueJson(a: Allocator, existing: ?[]const u8, spec: st.CheckSpec) !st.CheckOutcome {
    if (existing == null) return jh.miss("Continue config.json not found");
    const root = try jh.parseJsonObject(a, existing);
    const mv = root.get("models") orelse return jh.miss("missing models array");
    if (mv != .array) return jh.miss("models is not an array");
    var found: ?std.json.ObjectMap = null;
    for (mv.array.items) |it| if (it == .object) {
        if (jh.strField(it.object, "title")) |t| if (std.mem.eql(u8, t, "TensorFold")) {
            found = it.object;
            break;
        };
    };
    const m_obj = found orelse return jh.miss("missing TensorFold model entry");
    const provider = jh.strField(m_obj, "provider") orelse return jh.miss("TensorFold entry missing provider");
    if (provider.len == 0) return jh.miss("TensorFold entry has empty provider");
    const got_model = jh.strField(m_obj, "model") orelse return jh.miss("TensorFold entry missing model");
    if (got_model.len == 0) return jh.miss("TensorFold entry has empty model");
    if (spec.model_explicit and !std.mem.eql(u8, got_model, spec.model)) return jh.miss("model does not match --model");
    const base = jh.strField(m_obj, "apiBase") orelse return jh.miss("TensorFold entry missing apiBase");
    if (!bench_args.isValidHttpUrl(base)) return jh.miss("TensorFold entry has invalid apiBase");
    const want_base = try std.fmt.allocPrint(a, "{s}/v1", .{spec.url});
    if (spec.url_explicit and !std.mem.eql(u8, base, want_base)) return jh.miss("apiBase does not match --url");
    if (spec.include_mcp) {
        const exp = jh.objField(root, "experimental") orelse return jh.miss("missing experimental MCP object");
        const sv = exp.get("modelContextProtocolServers") orelse return jh.miss("missing modelContextProtocolServers");
        if (sv != .array) return jh.miss("modelContextProtocolServers is not an array");
        var srv_obj: ?std.json.ObjectMap = null;
        for (sv.array.items) |it| if (it == .object) {
            if (jh.strField(it.object, "name")) |n| if (std.mem.eql(u8, n, "tensorfold")) {
                srv_obj = it.object;
                break;
            };
        };
        const srv = srv_obj orelse return jh.miss("missing tensorfold MCP server entry");
        const tr = jh.objField(srv, "transport") orelse return jh.miss("tensorfold MCP server missing transport object");
        const ttype = jh.strField(tr, "type") orelse return jh.miss("tensorfold MCP transport missing type");
        if (!std.mem.eql(u8, ttype, "stdio")) return jh.miss("tensorfold MCP transport.type must be \"stdio\"");
        const cmd = jh.strField(tr, "command") orelse return jh.miss("tensorfold MCP transport missing command");
        if (!st.isTensorfoldCommand(cmd)) return jh.miss("tensorfold MCP transport.command is not tensorfold");
        const args = tr.get("args") orelse return jh.miss("tensorfold MCP transport missing args");
        if (!jh.isValidMcpArgs(args)) return jh.miss("tensorfold MCP transport.args must be a string array starting with \"mcp\"");
    }
    return .{ .configured = true, .detail = base };
}
