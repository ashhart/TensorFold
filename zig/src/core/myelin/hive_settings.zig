//! Opt-in Myelin Hive settings persistence: 100% off by default (both fetch and push), fail-closed, zero-logs.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

pub const default_endpoint = "https://tensorfold.dev/api/myelin/v1";
pub const default_interval_minutes: u32 = 30;
pub const min_interval_minutes: u32 = 5;
pub const max_interval_minutes: u32 = 1440;
pub const max_settings_bytes: usize = 16 * 1024;

pub const zero_logs_notice =
    "Off by default (both fetch and push). Strict zero-logs: only chip type, quantization, " ++
    "and anonymous 0-ULP kernel schedules - zero IPs, zero prompts, zero model names, zero weights.";

pub const Mode = enum {
    off,
    fetch,
    contribute,

    pub fn parse(raw: []const u8) ?Mode {
        if (std.mem.eql(u8, raw, "off")) return .off;
        if (std.mem.eql(u8, raw, "fetch")) return .fetch;
        if (std.mem.eql(u8, raw, "contribute")) return .contribute;
        return null;
    }

    pub fn name(self: Mode) []const u8 {
        return @tagName(self);
    }
};

pub const UrlError = error{
    EmptyUrl,
    UnsafeCharacter,
    EmbeddedCredentials,
    QueryOrFragmentNotAllowed,
    InsecureScheme,
    EmptyHost,
    InvalidPort,
};

pub const LoadStatus = enum {
    ok,
    not_found,
    failed_closed_symlink,
    failed_closed_oversize,
    failed_closed_invalid,
    failed_closed_io,
};

pub const Settings = struct {
    mode: Mode = .off,
    interval_minutes: u32 = default_interval_minutes,
    endpoint: []const u8 = default_endpoint,
    endpoint_owned: ?[]u8 = null,

    pub fn deinit(self: *Settings, a: Allocator) void {
        if (self.endpoint_owned) |buf| a.free(buf);
        self.endpoint_owned = null;
        self.endpoint = default_endpoint;
    }

    pub fn setEndpoint(self: *Settings, a: Allocator, url: []const u8, allow_loopback_http: bool) !void {
        const clean = try validateEndpointUrl(url, allow_loopback_http);
        const dup = try a.dupe(u8, clean);
        if (self.endpoint_owned) |old| a.free(old);
        self.endpoint_owned = dup;
        self.endpoint = dup;
    }
};

pub const LoadResult = struct {
    settings: Settings = .{},
    status: LoadStatus = .not_found,

    pub fn deinit(self: *LoadResult, a: Allocator) void {
        self.settings.deinit(a);
    }
};

/// Clamps sync polling interval into [5, 1440] minutes.
pub fn clampInterval(minutes: u32) u32 {
    return std.math.clamp(minutes, min_interval_minutes, max_interval_minutes);
}

/// Hard safety gate: ALWAYS returns `.off` under `--confidential` or `HF_HUB_OFFLINE`.
pub fn effectiveMode(saved: Mode, confidential: bool, hub_offline: bool) Mode {
    if (confidential or hub_offline) return .off;
    return saved;
}

/// Parses HF_HUB_OFFLINE value fail-closed: unset/0/false/no/off is false; any other non-empty text is true.
pub fn parseHubOfflineValue(raw: ?[]const u8) bool {
    const val = std.mem.trim(u8, raw orelse return false, " \t\r\n");
    if (val.len == 0) return false;
    if (std.ascii.eqlIgnoreCase(val, "0")) return false;
    if (std.ascii.eqlIgnoreCase(val, "false")) return false;
    if (std.ascii.eqlIgnoreCase(val, "no")) return false;
    if (std.ascii.eqlIgnoreCase(val, "off")) return false;
    return true;
}

/// Checks `HF_HUB_OFFLINE` in an explicit CLI environment map.
pub fn isHubOfflineEnv(env: ?*const std.process.Environ.Map) bool {
    const m = env orelse return false;
    return parseHubOfflineValue(m.get("HF_HUB_OFFLINE"));
}

/// Checks `HF_HUB_OFFLINE` in the current process environment.
pub fn isHubOfflineProcess() bool {
    const raw = std.c.getenv("HF_HUB_OFFLINE") orelse return false;
    return parseHubOfflineValue(std.mem.span(raw));
}

/// Resolves `~/.config/tensorfold/settings.json` or `$XDG_CONFIG_HOME/tensorfold/settings.json` from `env`.
pub fn defaultConfigPath(a: Allocator, env: ?*const std.process.Environ.Map) ![]u8 {
    if (env) |m| {
        if (m.get("XDG_CONFIG_HOME")) |xdg| {
            if (xdg.len > 0) return std.fs.path.join(a, &.{ xdg, "tensorfold", "settings.json" });
        }
        if (m.get("HOME")) |home| {
            if (home.len > 0) return std.fs.path.join(a, &.{ home, ".config", "tensorfold", "settings.json" });
        }
        if (m.get("USERPROFILE")) |home| {
            if (home.len > 0) return std.fs.path.join(a, &.{ home, ".config", "tensorfold", "settings.json" });
        }
    }
    return error.NoHomeDir;
}

/// Resolves the default settings path from the process environment.
pub fn defaultConfigPathProcess(a: Allocator) ![]u8 {
    if (std.c.getenv("XDG_CONFIG_HOME")) |xdg_c| {
        const xdg = std.mem.span(xdg_c);
        if (xdg.len > 0) return std.fs.path.join(a, &.{ xdg, "tensorfold", "settings.json" });
    }
    if (std.c.getenv("HOME")) |home_c| {
        const home = std.mem.span(home_c);
        if (home.len > 0) return std.fs.path.join(a, &.{ home, ".config", "tensorfold", "settings.json" });
    }
    if (std.c.getenv("USERPROFILE")) |home_c| {
        const home = std.mem.span(home_c);
        if (home.len > 0) return std.fs.path.join(a, &.{ home, ".config", "tensorfold", "settings.json" });
    }
    return error.NoHomeDir;
}

/// Enforces HTTPS endpoint URLs (with optional `http://127.0.0.1` allowed in unit tests only).
pub fn validateEndpointUrl(raw: []const u8, allow_loopback_http: bool) UrlError![]const u8 {
    const trimmed = std.mem.trimEnd(u8, raw, "/");
    if (trimmed.len == 0 or trimmed.len > 256) return error.EmptyUrl;
    for (trimmed) |ch| {
        if (ch == '@') return error.EmbeddedCredentials;
        if (ch == '?' or ch == '#') return error.QueryOrFragmentNotAllowed;
        if (!(std.ascii.isAlphanumeric(ch) or std.mem.indexOfScalar(u8, "._~:/%-", ch) != null)) {
            return error.UnsafeCharacter;
        }
    }
    if (std.mem.startsWith(u8, trimmed, "https://")) {
        const rest = trimmed["https://".len..];
        const authority = rest[0 .. std.mem.indexOfScalar(u8, rest, '/') orelse rest.len];
        if (authority.len == 0) return error.EmptyHost;
        try validateAuthority(authority);
        return trimmed;
    }
    if (allow_loopback_http and std.mem.startsWith(u8, trimmed, "http://127.0.0.1")) {
        const rest = trimmed["http://127.0.0.1".len..];
        if (rest.len == 0 or rest[0] == '/') return trimmed;
        if (rest[0] == ':') {
            const slash = std.mem.indexOfScalar(u8, rest[1..], '/') orelse rest[1..].len;
            try validatePort(rest[1 .. 1 + slash]);
            return trimmed;
        }
    }
    return error.InsecureScheme;
}

fn validateAuthority(authority: []const u8) UrlError!void {
    if (std.mem.indexOfScalar(u8, authority, ':')) |colon| {
        if (colon == 0) return error.EmptyHost;
        try validateHost(authority[0..colon]);
        try validatePort(authority[colon + 1 ..]);
        return;
    }
    try validateHost(authority);
}

fn validateHost(host: []const u8) UrlError!void {
    if (host.len == 0 or host[0] == '.' or host[host.len - 1] == '.') return error.EmptyHost;
    if (std.mem.indexOf(u8, host, "..") != null) return error.EmptyHost;
    for (host) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '-')) return error.UnsafeCharacter;
    }
}

fn validatePort(port_str: []const u8) UrlError!void {
    if (port_str.len == 0 or port_str.len > 5) return error.InvalidPort;
    for (port_str) |ch| if (!std.ascii.isDigit(ch)) return error.InvalidPort;
    const port = std.fmt.parseInt(u32, port_str, 10) catch return error.InvalidPort;
    if (port < 1 or port > 65535) return error.InvalidPort;
}

/// Strictly parses `settings.json`, failing closed to `.off` on any malformed, unknown, or oversized input.
pub fn parseSettingsJson(a: Allocator, raw: []const u8, allow_loopback_http: bool) LoadResult {
    if (raw.len > max_settings_bytes) return .{ .settings = .{}, .status = .failed_closed_oversize };
    var parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{
        .duplicate_field_behavior = .@"error",
        .max_value_len = max_settings_bytes,
    }) catch return .{ .settings = .{}, .status = .failed_closed_invalid };
    defer parsed.deinit();

    if (parsed.value != .object) return .{ .settings = .{}, .status = .failed_closed_invalid };
    const root_obj = parsed.value.object;
    if (root_obj.count() == 0 or root_obj.count() > 2) return .{ .settings = .{}, .status = .failed_closed_invalid };

    var hive_obj: ?std.json.ObjectMap = null;
    var it_root = root_obj.iterator();
    while (it_root.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "hive")) {
            if (entry.value_ptr.* != .object) return .{ .settings = .{}, .status = .failed_closed_invalid };
            hive_obj = entry.value_ptr.*.object;
        } else if (std.mem.eql(u8, entry.key_ptr.*, "version")) {
            if (entry.value_ptr.* != .integer or entry.value_ptr.*.integer != 1) {
                return .{ .settings = .{}, .status = .failed_closed_invalid };
            }
        } else {
            return .{ .settings = .{}, .status = .failed_closed_invalid };
        }
    }
    const hive = hive_obj orelse return .{ .settings = .{}, .status = .failed_closed_invalid };

    var out: Settings = .{};
    var committed = false;
    defer if (!committed) out.deinit(a);
    var saw_mode = false;
    var it = hive.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const val = entry.value_ptr.*;
        if (std.mem.eql(u8, key, "mode")) {
            if (val != .string) return .{ .settings = .{}, .status = .failed_closed_invalid };
            out.mode = Mode.parse(val.string) orelse return .{ .settings = .{}, .status = .failed_closed_invalid };
            saw_mode = true;
        } else if (std.mem.eql(u8, key, "interval_minutes")) {
            if (val != .integer or val.integer < 0 or val.integer > std.math.maxInt(u32)) {
                return .{ .settings = .{}, .status = .failed_closed_invalid };
            }
            out.interval_minutes = clampInterval(@intCast(val.integer));
        } else if (std.mem.eql(u8, key, "endpoint")) {
            if (val != .string) return .{ .settings = .{}, .status = .failed_closed_invalid };
            out.setEndpoint(a, val.string, allow_loopback_http) catch {
                return .{ .settings = .{}, .status = .failed_closed_invalid };
            };
        } else {
            return .{ .settings = .{}, .status = .failed_closed_invalid };
        }
    }
    if (!saw_mode) return .{ .settings = .{}, .status = .failed_closed_invalid };
    committed = true;
    return .{ .settings = out, .status = .ok };
}

/// Serializes settings into canonical bounded JSON (`<= 16 KiB`).
pub fn formatSettingsJsonAlloc(a: Allocator, settings: Settings, allow_loopback_http: bool) ![]u8 {
    const clean_ep = try validateEndpointUrl(settings.endpoint, allow_loopback_http);
    const interval = clampInterval(settings.interval_minutes);
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    try w.print("{{\"version\":1,\"hive\":{{\"mode\":\"{s}\",\"interval_minutes\":{d},\"endpoint\":\"", .{
        settings.mode.name(),
        interval,
    });
    for (clean_ep) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        else => try w.writeByte(ch),
    };
    try w.writeAll("\"}}\n");
    const bytes = try out.toOwnedSlice();
    if (bytes.len > max_settings_bytes) {
        a.free(bytes);
        return error.SettingsTooLarge;
    }
    return bytes;
}

/// Loads `settings.json` safely with symlink refusal and size cap, failing closed to `.off`.
pub fn load(a: Allocator, io: std.Io, path: []const u8) LoadResult {
    return loadWithOptions(a, io, path, false);
}

/// Loads `settings.json` with optional loopback HTTP endpoint allowance (for unit tests only).
pub fn loadWithOptions(a: Allocator, io: std.Io, path: []const u8, allow_loopback_http: bool) LoadResult {
    if (!isSafeSettingsPath(path)) return .{ .settings = .{}, .status = .failed_closed_invalid };
    const read = readRegularNoFollow(a, io, path) catch |err| return switch (err) {
        error.FileNotFound => .{ .settings = .{}, .status = .not_found },
        error.SymlinkRefused => .{ .settings = .{}, .status = .failed_closed_symlink },
        error.FileTooBig => .{ .settings = .{}, .status = .failed_closed_oversize },
        else => .{ .settings = .{}, .status = .failed_closed_io },
    };
    defer a.free(read);
    return parseSettingsJson(a, read, allow_loopback_http);
}

/// Atomically writes `settings.json` (`tmp` + `rename`) with `0700` dir, `0600` file, and symlink refusal.
pub fn save(a: Allocator, io: std.Io, path: []const u8, settings: Settings) !void {
    return saveWithOptions(a, io, path, settings, false);
}

/// Atomically saves `settings.json` with optional loopback HTTP endpoint allowance (for unit tests only).
pub fn saveWithOptions(a: Allocator, io: std.Io, path: []const u8, settings: Settings, allow_loopback_http: bool) !void {
    if (!isSafeSettingsPath(path)) return error.UnsafeSettingsPath;
    const payload = try formatSettingsJsonAlloc(a, settings, allow_loopback_http);
    defer a.free(payload);

    const cwd = std.Io.Dir.cwd();
    const parent_path = std.fs.path.dirname(path) orelse ".";
    const leaf = std.fs.path.basename(path);
    if (leaf.len == 0 or std.mem.eql(u8, leaf, ".") or std.mem.eql(u8, leaf, "..")) return error.UnsafeSettingsPath;

    if (!std.mem.eql(u8, parent_path, ".")) {
        try ensurePrivateParentDir(io, cwd, parent_path);
    }

    var parent_dir = cwd.openDir(io, parent_path, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.SymLinkLoop, error.NotDir => return error.UnsafeSettingsPath,
        else => return err,
    };
    defer parent_dir.close(io);

    try refuseSymlinkLeaf(io, parent_dir, leaf);

    var rand_tag: [6]u8 = undefined;
    try io.randomSecure(&rand_tag);
    const tmp_name = try std.fmt.allocPrint(a, ".{s}.tmp.{s}", .{ leaf, std.fmt.bytesToHex(rand_tag, .lower) });
    defer a.free(tmp_name);

    const file_perms: std.Io.File.Permissions = if (comptime builtin.os.tag == .windows)
        .default_file
    else
        std.Io.File.Permissions.fromMode(0o600);

    var file = try parent_dir.createFile(io, tmp_name, .{
        .exclusive = true,
        .truncate = true,
        .permissions = file_perms,
    });
    var closed = false;
    var renamed = false;
    errdefer {
        if (!closed) file.close(io);
        if (!renamed) parent_dir.deleteFile(io, tmp_name) catch {};
    }
    try file.writeStreamingAll(io, payload);
    if (comptime builtin.os.tag != .windows) {
        try file.setPermissions(io, .fromMode(0o600));
        file.sync(io) catch {};
    }
    file.close(io);
    closed = true;

    try refuseSymlinkLeaf(io, parent_dir, leaf);
    try parent_dir.rename(tmp_name, parent_dir, leaf, io);
    renamed = true;
}

fn ensurePrivateParentDir(io: std.Io, cwd: std.Io.Dir, parent_path: []const u8) !void {
    if (cwd.statFile(io, parent_path, .{ .follow_symlinks = false })) |st| {
        if (st.kind != .directory) return error.UnsafeSettingsPath;
    } else |err| switch (err) {
        error.FileNotFound => try cwd.createDirPath(io, parent_path),
        else => return err,
    }
    if (comptime builtin.os.tag != .windows) {
        var d = cwd.openDir(io, parent_path, .{ .iterate = true, .follow_symlinks = false }) catch return error.UnsafeSettingsPath;
        defer d.close(io);
        try d.setPermissions(io, .fromMode(0o700));
    }
}

fn refuseSymlinkLeaf(io: std.Io, parent_dir: std.Io.Dir, leaf: []const u8) !void {
    if (parent_dir.statFile(io, leaf, .{ .follow_symlinks = false })) |st| {
        if (st.kind == .sym_link or st.kind != .file) return error.UnsafeSettingsPath;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }
}

fn readRegularNoFollow(a: Allocator, io: std.Io, path: []const u8) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    const parent_path = std.fs.path.dirname(path) orelse ".";
    const leaf = std.fs.path.basename(path);
    if (leaf.len == 0) return error.InvalidPath;

    var parent_dir = cwd.openDir(io, parent_path, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => return error.FileNotFound,
        error.SymLinkLoop, error.NotDir => return error.SymlinkRefused,
        else => return err,
    };
    defer parent_dir.close(io);

    const st = parent_dir.statFile(io, leaf, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => return error.FileNotFound,
        else => return err,
    };
    if (st.kind == .sym_link) return error.SymlinkRefused;
    if (st.kind != .file) return error.NotRegularFile;
    if (st.size > max_settings_bytes) return error.FileTooBig;

    var file = if (comptime builtin.os.tag == .windows)
        parent_dir.openFile(io, leaf, .{ .allow_directory = false, .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => return error.FileNotFound,
            else => return err,
        }
    else blk: {
        var flags: std.posix.O = .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true };
        if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;
        const fd = std.posix.openat(parent_dir.handle, leaf, flags, 0) catch |err| switch (err) {
            error.FileNotFound => return error.FileNotFound,
            error.SymLinkLoop => return error.SymlinkRefused,
            else => return err,
        };
        break :blk std.Io.File{ .handle = fd, .flags = .{ .nonblocking = false } };
    };
    defer file.close(io);

    const opened_st = try file.stat(io);
    if (opened_st.kind == .sym_link) return error.SymlinkRefused;
    if (opened_st.kind != .file) return error.NotRegularFile;
    if (opened_st.size > max_settings_bytes) return error.FileTooBig;

    var read_buf: [max_settings_bytes + 1]u8 = undefined;
    const n = try file.readPositionalAll(io, &read_buf, 0);
    if (n > max_settings_bytes) return error.FileTooBig;
    return a.dupe(u8, read_buf[0..n]);
}

fn isSafeSettingsPath(path: []const u8) bool {
    if (path.len == 0 or path.len > 4096) return false;
    for (path) |ch| if (ch < 0x20 or ch == 0x7f) return false;
    var it = std.mem.splitAny(u8, path, "/\\");
    while (it.next()) |seg| if (std.mem.eql(u8, seg, "..")) return false;
    return true;
}
