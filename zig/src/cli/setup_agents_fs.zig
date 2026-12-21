//! Target resolution, write-ahead ownership persistence, and apply/check/uninstall execution.
const std = @import("std");
const st = @import("setup_agents_state.zig");
const fmt = @import("setup_agents_formats.zig");
const toml = @import("setup_agents_toml.zig");
const sio = @import("setup_agents_io.zig");
const Allocator = std.mem.Allocator;

pub const ManagedAgent = enum { claude_code, codex, cursor, opencode, continue_dev };
pub const ActionMode = enum { apply, dry_run, check, uninstall };
pub const Hooks = sio.Hooks;
pub const defaultHomeDir = sio.defaultHomeDir;
pub const defaultApiKeyEnv = sio.defaultApiKeyEnv;

pub const Request = struct {
    agent: ManagedAgent,
    agent_name: []const u8,
    next_step: []const u8,
    mode: ActionMode,
    url: []const u8,
    model: []const u8,
    url_explicit: bool,
    model_explicit: bool,
    target: ?[]const u8,
    include_mcp: bool,
    dry_run: bool,
    json: bool,
    api_key_env: ?[]const u8 = null,
    hooks: Hooks = .{},
};

const TargetKind = enum { claude_settings, mcp_servers, codex_toml, opencode_json, continue_json };

const TargetSpec = struct {
    kind: TargetKind,
    path: []const u8,
    under_home: bool,
};

const StateLoc = struct {
    path: []const u8,
    under_home: bool,
};

const sidecar_state_name = ".tensorfold-setup-state.json";

fn resolveTargets(a: Allocator, req: Request, home_dir: ?[]const u8) ![]const TargetSpec {
    var list: std.ArrayList(TargetSpec) = .empty;
    if (req.agent == .cursor and !req.include_mcp) return list.items;
    if (req.target) |t| {
        const kind: TargetKind = switch (req.agent) {
            .claude_code => .claude_settings,
            .codex => .codex_toml,
            .cursor => .mcp_servers,
            .opencode => .opencode_json,
            .continue_dev => .continue_json,
        };
        try list.append(a, .{ .kind = kind, .path = t, .under_home = false });
        return list.items;
    }
    const home = home_dir orelse return error.MissingHome;
    switch (req.agent) {
        .claude_code => {
            try list.append(a, .{
                .kind = .claude_settings,
                .path = try std.fs.path.join(a, &.{ home, ".claude", "settings.json" }),
                .under_home = true,
            });
            if (req.include_mcp) {
                try list.append(a, .{
                    .kind = .mcp_servers,
                    .path = try std.fs.path.join(a, &.{ home, ".claude.json" }),
                    .under_home = true,
                });
            }
        },
        .codex => try list.append(a, .{
            .kind = .codex_toml,
            .path = try std.fs.path.join(a, &.{ home, ".codex", "config.toml" }),
            .under_home = true,
        }),
        .cursor => try list.append(a, .{
            .kind = .mcp_servers,
            .path = try std.fs.path.join(a, &.{ home, ".cursor", "mcp.json" }),
            .under_home = true,
        }),
        .opencode => try list.append(a, .{
            .kind = .opencode_json,
            .path = try std.fs.path.join(a, &.{ home, ".config", "opencode", "opencode.json" }),
            .under_home = true,
        }),
        .continue_dev => try list.append(a, .{
            .kind = .continue_json,
            .path = try std.fs.path.join(a, &.{ home, ".continue", "config.json" }),
            .under_home = true,
        }),
    }
    return list.items;
}

fn resolveStateLocation(a: Allocator, req: Request, home_dir: ?[]const u8) !StateLoc {
    if (home_dir) |home| {
        return .{
            .path = try std.fs.path.join(a, &.{ home, ".tensorfold", "setup-state.json" }),
            .under_home = true,
        };
    }
    if (req.target) |t| {
        if (sio.hasTraversal(t)) return error.PathTraversal;
        if (std.mem.eql(u8, std.fs.path.basename(t), sidecar_state_name)) return error.NotAFile;
        const path = if (std.fs.path.dirname(t)) |dir|
            try std.fs.path.join(a, &.{ dir, sidecar_state_name })
        else
            sidecar_state_name;
        return .{ .path = path, .under_home = false };
    }
    return error.MissingHome;
}

const LoadedState = struct { map: st.StateMap, canon: []const u8 };

fn loadState(a: Allocator, io: std.Io, home_dir: ?[]const u8, loc: StateLoc, hooks: Hooks) !LoadedState {
    var pinned = try sio.openPinned(a, io, home_dir, loc.path, loc.under_home, false, false, hooks);
    defer pinned.deinit(io);
    const read = try sio.readPinned(a, io, &pinned);
    return .{ .map = try st.parseStateMap(a, read.bytes), .canon = pinned.canonical_key };
}

fn saveState(a: Allocator, io: std.Io, home_dir: ?[]const u8, loc: StateLoc, map: st.StateMap, hooks: Hooks) !void {
    var pinned = try sio.openPinned(a, io, home_dir, loc.path, loc.under_home, true, true, hooks);
    defer pinned.deinit(io);
    const existing = try sio.readPinned(a, io, &pinned);
    const bytes = try st.formatStateMap(a, map);
    try sio.writePinnedAtomic(a, io, &pinned, bytes, existing.perms, hooks);
}

fn cloneStateMap(a: Allocator, src: st.StateMap) !st.StateMap {
    var copy: st.StateMap = .empty;
    var it = src.iterator();
    while (it.next()) |kv| try copy.put(a, kv.key_ptr.*, kv.value_ptr.*);
    return copy;
}

fn putOrRemoveState(a: Allocator, map: *st.StateMap, key: []const u8, own: ?st.Ownership) !void {
    if (own) |val| {
        if (val.isEmpty()) {
            _ = map.orderedRemove(key);
        } else {
            try map.put(a, key, val);
        }
    } else {
        _ = map.orderedRemove(key);
    }
}

fn redactPreview(a: Allocator, kind: TargetKind, body: []const u8) ![]const u8 {
    return switch (kind) {
        .claude_settings => try fmt.redactClaudePreview(a, body),
        .mcp_servers => try fmt.redactMcpPreview(a, body),
        .opencode_json => try fmt.redactOpencodePreview(a, body),
        .continue_json => try fmt.redactContinuePreview(a, body),
        .codex_toml => try toml.redactCodexPreview(a, body),
    };
}

fn reportFsError(e: anyerror, path: []const u8, err: *std.Io.Writer) !u8 {
    switch (e) {
        error.PathTraversal => try err.print("tensorfold setup: refused unsafe path (path traversal): {s}\n", .{path}),
        error.SymlinkEscape, error.SymLinkLoop => try err.print("tensorfold setup: refused unsafe symlink target: {s}\n", .{path}),
        error.NotAFile => try err.print("tensorfold setup: refused non-file target: {s}\n", .{path}),
        error.ReservedStatePath => try err.print("tensorfold setup: refused target that aliases ownership state file: {s}\n", .{path}),
        error.MalformedJson => try err.print("tensorfold setup: refused to modify malformed JSON: {s}\n", .{path}),
        error.MalformedToml => try err.print("tensorfold setup: refused to modify malformed TOML: {s}\n", .{path}),
        error.UnsupportedToml => try err.print("tensorfold setup: refused unsupported conflicting TOML layout: {s}\n", .{path}),
        error.MalformedState => try err.writeAll("tensorfold setup: refused corrupted setup-state.json\n"),
        error.InvalidApiKey => try err.writeAll("tensorfold setup: invalid TENSORFOLD_API_KEY (contains whitespace or control characters)\n"),
        error.MissingHome => try err.writeAll("tensorfold setup: HOME/USERPROFILE is not set; pass --target PATH\n"),
        error.PostRenameSyncFailed => try err.print(
            "tensorfold setup: updated {s}, but parent directory sync failed (target already replaced; ownership state recorded for recovery)\n",
            .{path},
        ),
        error.SyncFailed, error.InputOutput => try err.print("tensorfold setup: failed to sync {s} before replace (original preserved)\n", .{path}),
        else => try err.print("tensorfold setup: failed on {s}: {s}\n", .{ path, @errorName(e) }),
    }
    return 2;
}

const PlannedWrite = struct {
    kind: TargetKind,
    path: []const u8,
    canon: []const u8,
    body: ?[]const u8,
    changed: bool,
    perms: ?std.Io.File.Permissions,
    under_home: bool,
    prev_own: ?st.Ownership,
    ownership: st.Ownership,
    pinned: sio.PinnedTarget,
    replaced: bool = false,
};

fn commitApply(
    a: Allocator,
    io: std.Io,
    home_dir: ?[]const u8,
    state_loc: StateLoc,
    state_canon: []const u8,
    state_map: *st.StateMap,
    plans: []PlannedWrite,
    hooks: Hooks,
    err: *std.Io.Writer,
) !?u8 {
    var pre_state = try cloneStateMap(a, state_map.*);
    var any_state_change = false;
    for (plans) |*pl| {
        if (pl.body != null and pl.pinned.parent == null) {
            pl.pinned.deinit(io);
            pl.pinned = sio.openPinned(a, io, home_dir, pl.path, pl.under_home, true, false, hooks) catch |e| return try reportFsError(e, pl.path, err);
            pl.canon = pl.pinned.canonical_key;
        }
        if (sio.sameCanonicalPath(pl.canon, state_canon)) return try reportFsError(error.ReservedStatePath, pl.path, err);
        if (pl.ownership.isEmpty()) {
            if (state_map.orderedRemove(pl.canon)) any_state_change = true;
        } else {
            try state_map.put(a, pl.canon, pl.ownership);
            any_state_change = true;
        }
    }
    if (any_state_change) {
        saveState(a, io, home_dir, state_loc, state_map.*, hooks) catch |e| {
            if (e == error.PostRenameSyncFailed) {
                try err.print(
                    "tensorfold setup: updated {s}, but parent directory sync failed (no target configs modified)\n",
                    .{state_loc.path},
                );
                return 2;
            }
            return try reportFsError(e, state_loc.path, err);
        };
    }
    for (plans, 0..) |*pl, idx| {
        const body = pl.body orelse continue;
        sio.writePinnedAtomic(a, io, &pl.pinned, body, pl.perms, hooks) catch |e| {
            const is_post = e == error.PostRenameSyncFailed;
            if (is_post) pl.replaced = true;
            const rollback_from = if (is_post) idx + 1 else idx;
            for (plans[rollback_from..]) |unwritten| {
                putOrRemoveState(a, state_map, unwritten.canon, pre_state.get(unwritten.canon)) catch {};
            }
            if (rollback_from < plans.len) {
                saveState(a, io, home_dir, state_loc, state_map.*, hooks) catch {};
            }
            _ = try reportFsError(e, pl.path, err);
            if (!is_post and idx > 0) {
                try err.writeAll("tensorfold setup: earlier target(s) were already updated; run `--uninstall` to restore recorded originals\n");
            }
            return 2;
        };
        pl.replaced = true;
    }
    return null;
}

fn commitUninstall(
    a: Allocator,
    io: std.Io,
    home_dir: ?[]const u8,
    state_loc: StateLoc,
    state_map: *st.StateMap,
    plans: []PlannedWrite,
    hooks: Hooks,
    err: *std.Io.Writer,
) !?u8 {
    var any_state_change = false;
    for (plans, 0..) |*pl, idx| {
        if (pl.body) |body| {
            sio.writePinnedAtomic(a, io, &pl.pinned, body, pl.perms, hooks) catch |e| {
                const is_post = e == error.PostRenameSyncFailed;
                if (is_post) {
                    pl.replaced = true;
                    putOrRemoveState(a, state_map, pl.canon, pl.ownership) catch {};
                    any_state_change = true;
                }
                if (any_state_change) {
                    saveState(a, io, home_dir, state_loc, state_map.*, hooks) catch {};
                }
                if (is_post) {
                    try err.print(
                        "tensorfold setup: reverted {s}, but parent directory sync failed (target already replaced)\n",
                        .{pl.path},
                    );
                    return 2;
                }
                _ = try reportFsError(e, pl.path, err);
                if (idx > 0) {
                    try err.writeAll("tensorfold setup: earlier target(s) were already reverted; remaining ownership state preserved for retry\n");
                }
                return 2;
            };
            pl.replaced = true;
        }
        if (pl.ownership.isEmpty()) {
            if (state_map.orderedRemove(pl.canon)) any_state_change = true;
        } else if (pl.replaced) {
            try state_map.put(a, pl.canon, pl.ownership);
            any_state_change = true;
        }
    }
    if (any_state_change) {
        saveState(a, io, home_dir, state_loc, state_map.*, hooks) catch |e| {
            try err.print(
                "tensorfold setup: target config(s) were already reverted, but updating {s} failed ({s}); re-run `--uninstall` to finalize state\n",
                .{ state_loc.path, @errorName(e) },
            );
            return 2;
        };
    }
    return null;
}

/// Executes `--apply`, `--dry-run`, `--check`, or `--uninstall` with pinned handles and write-ahead state.
pub fn execute(
    req: Request,
    home_dir: ?[]const u8,
    io: std.Io,
    gpa: Allocator,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
) !u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    if (req.agent == .cursor and !req.include_mcp) {
        if (req.mode == .check) {
            try err.writeAll("tensorfold setup: cursor has no on-disk inference config to check when --no-mcp is set\n");
            return 2;
        }
        if (req.json) {
            const action = if (req.mode == .uninstall) "uninstall" else if (req.dry_run) "dry_run" else "apply";
            try out.print("{{\"agent\":\"cursor\",\"action\":\"{s}\",\"files\":[],\"next_step\":", .{action});
            try st.writeJsonString(out, req.next_step);
            try out.writeAll("}\n");
            return 0;
        }
        if (req.mode == .uninstall) {
            try out.writeAll("Skipped MCP removal for cursor (--no-mcp; ~/.cursor/mcp.json untouched)\n");
            return 0;
        }
        try out.print(
            "Note: Cursor endpoint is UI-managed (Override OpenAI Base URL -> {s}/v1, Model ID: {s}); skipped ~/.cursor/mcp.json (--no-mcp)\n",
            .{ req.url, req.model },
        );
        try out.print("Next step: {s}\n", .{req.next_step});
        return 0;
    }

    const targets = resolveTargets(a, req, home_dir) catch |e| return reportFsError(e, req.target orelse "", err);
    if (req.mode == .check) return executeCheck(a, req, home_dir, io, targets, out, err);

    const resolved_key: ?[]const u8 = if (req.api_key_env) |raw|
        st.parseApiKeyList(raw) catch |e| return reportFsError(e, "", err)
    else
        null;

    const state_loc = resolveStateLocation(a, req, home_dir) catch |e| return reportFsError(e, req.target orelse "", err);
    const loaded_state = loadState(a, io, home_dir, state_loc, req.hooks) catch |e| return reportFsError(e, state_loc.path, err);
    var state_map = loaded_state.map;
    var plans: std.ArrayList(PlannedWrite) = .empty;
    defer for (plans.items) |*pl| pl.pinned.deinit(io);
    var needs_claude_key = false;
    var claude_key_mismatch = false;

    for (targets) |t| {
        var pinned = sio.openPinned(a, io, home_dir, t.path, t.under_home, false, false, req.hooks) catch |e| return reportFsError(e, t.path, err);
        var pinned_moved = false;
        defer if (!pinned_moved) pinned.deinit(io);
        if (sio.sameCanonicalPath(pinned.canonical_key, loaded_state.canon)) {
            return reportFsError(error.ReservedStatePath, t.path, err);
        }
        const read = sio.readPinned(a, io, &pinned) catch |e| return reportFsError(e, t.path, err);
        const prev_own = state_map.get(pinned.canonical_key);
        var own = prev_own orelse st.Ownership{};
        if (req.mode == .uninstall) {
            const next = switch (t.kind) {
                .claude_settings => fmt.uninstallClaudeSettings(a, read.bytes, &own),
                .mcp_servers => fmt.uninstallMcpServersJson(a, read.bytes, &own),
                .codex_toml => toml.uninstallCodexToml(a, read.bytes, &own, req.include_mcp),
                .opencode_json => fmt.uninstallOpencodeJson(a, read.bytes, &own, req.include_mcp),
                .continue_json => fmt.uninstallContinueJson(a, read.bytes, &own, req.include_mcp),
            } catch |e| return reportFsError(e, t.path, err);
            try plans.append(a, .{
                .kind = t.kind,
                .path = t.path,
                .canon = pinned.canonical_key,
                .body = next,
                .changed = next != null,
                .perms = read.perms,
                .under_home = t.under_home,
                .prev_own = prev_own,
                .ownership = own,
                .pinned = pinned,
            });
            pinned_moved = true;
        } else {
            var force_restrictive = false;
            const next = switch (t.kind) {
                .claude_settings => blk: {
                    const cr = fmt.mergeClaudeSettings(a, read.bytes, req.url, req.model, resolved_key, &own) catch |e|
                        return reportFsError(e, t.path, err);
                    if (cr.needs_api_key) needs_claude_key = true;
                    if (cr.user_key_mismatch) claude_key_mismatch = true;
                    if (cr.embeds_api_key) force_restrictive = true;
                    break :blk cr.bytes;
                },
                .mcp_servers => fmt.mergeMcpServersJson(a, read.bytes, &own) catch |e| return reportFsError(e, t.path, err),
                .codex_toml => toml.mergeCodexToml(a, read.bytes, req.url, req.model, req.include_mcp, &own) catch |e|
                    return reportFsError(e, t.path, err),
                .opencode_json => fmt.mergeOpencodeJson(a, read.bytes, req.url, req.model, req.include_mcp, &own) catch |e|
                    return reportFsError(e, t.path, err),
                .continue_json => fmt.mergeContinueJson(a, read.bytes, req.url, req.model, req.include_mcp, &own) catch |e|
                    return reportFsError(e, t.path, err),
            };
            const same = read.bytes != null and std.mem.eql(u8, read.bytes.?, next);
            const target_perms = if (force_restrictive) sio.restrictiveFilePerms() else read.perms;
            const perms_tightened = force_restrictive and (@import("builtin").os.tag != .windows) and
                if (read.perms) |p| (p.toMode() & 0o777) != 0o600 else false;
            try plans.append(a, .{
                .kind = t.kind,
                .path = t.path,
                .canon = pinned.canonical_key,
                .body = next,
                .changed = !same or perms_tightened,
                .perms = target_perms,
                .under_home = t.under_home,
                .prev_own = prev_own,
                .ownership = own,
                .pinned = pinned,
            });
            pinned_moved = true;
        }
    }

    if ((req.mode == .apply or req.mode == .uninstall) and !req.dry_run) {
        const failed = if (req.mode == .apply)
            try commitApply(a, io, home_dir, state_loc, loaded_state.canon, &state_map, plans.items, req.hooks, err)
        else
            try commitUninstall(a, io, home_dir, state_loc, &state_map, plans.items, req.hooks, err);
        if (failed) |rc| return rc;
    }

    if (req.json) {
        const action = if (req.mode == .uninstall and req.dry_run)
            "uninstall_dry_run"
        else if (req.mode == .uninstall)
            "uninstall"
        else if (req.dry_run)
            "dry_run"
        else
            "apply";
        try out.writeAll("{\"agent\":");
        try st.writeJsonString(out, req.agent_name);
        try out.writeAll(",\"action\":");
        try st.writeJsonString(out, action);
        try out.print(",\"needs_api_key\":{},\"files\":[", .{needs_claude_key});
        for (plans.items, 0..) |pl, idx| {
            if (idx > 0) try out.writeByte(',');
            try out.writeAll("{\"path\":");
            try st.writeJsonString(out, pl.path);
            try out.print(",\"changed\":{}", .{pl.changed});
            try out.writeByte('}');
        }
        try out.writeAll("],\"next_step\":");
        try st.writeJsonString(out, req.next_step);
        try out.writeAll("}\n");
        return 0;
    }

    if (req.dry_run) try out.writeAll("Dry run (no files modified):\n");
    for (plans.items) |pl| {
        if (req.mode == .uninstall) {
            if (pl.body) |body| {
                if (req.dry_run) {
                    const shown = try redactPreview(a, pl.kind, body);
                    try out.print("--- {s} ---\n{s}", .{ pl.path, shown });
                } else try out.print("Removed TensorFold entries from {s}\n", .{pl.path});
            } else try out.print("No TensorFold-managed entries found in {s}\n", .{pl.path});
        } else if (req.dry_run) {
            const shown = try redactPreview(a, pl.kind, pl.body.?);
            try out.print("--- {s} ---\n{s}", .{ pl.path, shown });
        } else try out.print("Updated {s}\n", .{pl.path});
    }
    if (req.mode != .uninstall and req.agent == .cursor) {
        try out.print(
            "Note: in Cursor Settings -> Models, enable Override OpenAI Base URL -> {s}/v1 (Model ID: {s})\n",
            .{ req.url, req.model },
        );
    }
    if (req.mode != .uninstall and needs_claude_key) {
        try out.writeAll("Action required: export TENSORFOLD_API_KEY=\"<your-key>\" and re-run `tensorfold setup claude-code --apply` so Claude authenticates to persistent `tensorfold start`.\n");
        return 0;
    }
    if (req.mode != .uninstall and claude_key_mismatch) {
        try out.writeAll("Note: preserved existing user-owned Claude API key in settings.json (differs from TENSORFOLD_API_KEY).\n");
    }
    if (req.mode != .uninstall) try out.print("Next step: {s}\n", .{req.next_step});
    return 0;
}

fn executeCheck(
    a: Allocator,
    req: Request,
    home_dir: ?[]const u8,
    io: std.Io,
    targets: []const TargetSpec,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
) !u8 {
    var all_ok = true;
    var outcomes: std.ArrayList(struct { path: []const u8, ok: bool, detail: []const u8 }) = .empty;
    const spec: st.CheckSpec = .{
        .url = req.url,
        .model = req.model,
        .url_explicit = req.url_explicit,
        .model_explicit = req.model_explicit,
        .include_mcp = req.include_mcp,
        .api_key_env = req.api_key_env,
    };
    for (targets) |t| {
        var pinned = sio.openPinned(a, io, home_dir, t.path, t.under_home, false, false, req.hooks) catch |e| return reportFsError(e, t.path, err);
        defer pinned.deinit(io);
        const read = sio.readPinned(a, io, &pinned) catch |e| return reportFsError(e, t.path, err);
        const outcome = switch (t.kind) {
            .claude_settings => fmt.checkClaudeSettings(a, read.bytes, spec),
            .mcp_servers => fmt.checkMcpServersJson(a, read.bytes),
            .codex_toml => toml.checkCodexToml(a, read.bytes, spec),
            .opencode_json => fmt.checkOpencodeJson(a, read.bytes, spec),
            .continue_json => fmt.checkContinueJson(a, read.bytes, spec),
        } catch |e| return reportFsError(e, t.path, err);
        if (!outcome.configured) all_ok = false;
        try outcomes.append(a, .{ .path = t.path, .ok = outcome.configured, .detail = outcome.detail });
    }
    if (req.json) {
        try out.writeAll("{\"agent\":");
        try st.writeJsonString(out, req.agent_name);
        try out.print(",\"configured\":{},\"checks\":[", .{all_ok});
        for (outcomes.items, 0..) |o, idx| {
            if (idx > 0) try out.writeByte(',');
            try out.writeAll("{\"path\":");
            try st.writeJsonString(out, o.path);
            try out.print(",\"configured\":{},\"detail\":", .{o.ok});
            try st.writeJsonString(out, o.detail);
            try out.writeByte('}');
        }
        try out.writeAll("],\"next_step\":");
        try st.writeJsonString(out, req.next_step);
        try out.writeAll("}\n");
        return if (all_ok) 0 else 1;
    }
    for (outcomes.items) |o| {
        try out.print("{s}: {s} ({s})\n", .{ if (o.ok) "OK" else "MISSING", o.path, o.detail });
    }
    if (all_ok) {
        try out.print("Next step: {s}\n", .{req.next_step});
        return 0;
    }
    try out.print("Run: tensorfold setup {s} --apply\n", .{req.agent_name});
    return 1;
}
