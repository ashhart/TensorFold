//! Pure-Zig Hive configuration, strict registry URL policy and atomic private persistence.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;

pub const max_registry_url_bytes: usize = 512;
pub const max_pinned_publishers: usize = 64;
pub const publisher_key_hex_len: usize = 64;
pub const idle_cadence_min_s: f64 = 2.0;
pub const idle_cadence_max_s: f64 = 600.0;
pub const thermal_budget_min_ms_per_min: f64 = 200.0;
pub const thermal_budget_max_ms_per_min: f64 = 60000.0;
pub const default_idle_cadence_s: f64 = 30.0;
pub const default_thermal_budget_ms_per_min: f64 = 1500.0;
pub const max_config_bytes: usize = 16 * 1024;

pub const ConfigError = error{
    OutOfMemory,
    BadConfigType,
    BadJson,
    NonFiniteNumber,
    RegistryUrlRefused,
    RegistryUrlTooLong,
    InvalidPublisherKey,
    TooManyPublishers,
};

pub const BoundedUrl = struct {
    bytes: [max_registry_url_bytes]u8 = @splat(0),
    len: u16 = 0,

    pub fn slice(self: *const BoundedUrl) []const u8 {
        return self.bytes[0..self.len];
    }

    pub fn set(self: *BoundedUrl, url: []const u8) !void {
        if (url.len > max_registry_url_bytes) return error.RegistryUrlTooLong;
        @memcpy(self.bytes[0..url.len], url);
        @memset(self.bytes[url.len..], 0);
        self.len = @intCast(url.len);
    }

    pub fn clear(self: *BoundedUrl) void {
        self.len = 0;
    }
};

pub const PublisherKeys = struct {
    entries: [max_pinned_publishers][publisher_key_hex_len]u8 =
        @splat(@as([publisher_key_hex_len]u8, @splat(0))),
    count: u8 = 0,

    pub fn slice(self: *const PublisherKeys) []const [publisher_key_hex_len]u8 {
        return self.entries[0..self.count];
    }

    pub fn clear(self: *PublisherKeys) void {
        self.count = 0;
    }

    pub fn contains(self: *const PublisherKeys, key: *const [publisher_key_hex_len]u8) bool {
        for (self.entries[0..self.count]) |entry| {
            if (std.mem.eql(u8, &entry, key)) return true;
        }
        return false;
    }

    pub fn add(self: *PublisherKeys, raw: []const u8) !void {
        const key = normalizePublisherKey(raw) orelse return error.InvalidPublisherKey;
        if (self.contains(&key)) return;
        if (self.count >= max_pinned_publishers) return error.TooManyPublishers;
        self.entries[self.count] = key;
        self.count += 1;
    }
};

pub const HiveConfig = struct {
    enabled: bool = false,
    registry_url: BoundedUrl = .{},
    auto_pull: bool = false,
    auto_publish: bool = false,
    auto_activate_verified: bool = false,
    idle_cadence_s: f64 = default_idle_cadence_s,
    thermal_budget_ms_per_min: f64 = default_thermal_budget_ms_per_min,
    pinned_publishers: PublisherKeys = .{},

    pub fn daemonWanted(self: *const HiveConfig) bool {
        return self.enabled and (self.auto_pull or self.auto_publish);
    }

    pub fn applyPatch(self: *HiveConfig, patch: Value) ConfigError!void {
        if (patch != .object) return error.BadConfigType;
        const object = patch.object;
        var next = self.*;
        if (object.get("enabled")) |v| next.enabled = try readBool(v);
        if (object.get("auto_pull")) |v| next.auto_pull = try readBool(v);
        if (object.get("auto_publish")) |v| next.auto_publish = try readBool(v);
        if (object.get("auto_activate_verified")) |v| next.auto_activate_verified = try readBool(v);
        if (object.get("idle_cadence_s")) |v| {
            next.idle_cadence_s = clampCadence(try readFiniteNumber(v));
        }
        if (object.get("thermal_budget_ms_per_min")) |v| {
            next.thermal_budget_ms_per_min = clampThermalBudget(try readFiniteNumber(v));
        }
        if (object.get("registry_url")) |v| {
            const raw = switch (v) {
                .string => |s| s,
                else => return error.BadConfigType,
            };
            if (!registryUrlAllowed(raw)) return error.RegistryUrlRefused;
            next.registry_url.set(raw) catch return error.RegistryUrlTooLong;
        }
        if (object.get("pinned_publishers")) |v| {
            const array = switch (v) {
                .array => |a| a,
                else => return error.BadConfigType,
            };
            var keys = PublisherKeys{};
            for (array.items) |item| {
                const raw = switch (item) {
                    .string => |s| s,
                    else => return error.BadConfigType,
                };
                keys.add(raw) catch |err| return switch (err) {
                    error.InvalidPublisherKey => error.InvalidPublisherKey,
                    error.TooManyPublishers => error.TooManyPublishers,
                };
            }
            next.pinned_publishers = keys;
        }
        self.* = next;
    }

    pub fn applyJson(self: *HiveConfig, allocator: Allocator, text: []const u8) ConfigError!void {
        var parsed = std.json.parseFromSlice(Value, allocator, text, .{ .parse_numbers = true }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.BadJson,
        };
        defer parsed.deinit();
        try self.applyPatch(parsed.value);
    }

    pub fn fromJson(allocator: Allocator, text: []const u8) ConfigError!HiveConfig {
        var cfg = HiveConfig{};
        try cfg.applyJson(allocator, text);
        return cfg;
    }

    pub fn jsonAlloc(self: *const HiveConfig, allocator: Allocator) ![]u8 {
        var key_slices: [max_pinned_publishers][]const u8 = undefined;
        const keys = self.pinned_publishers.slice();
        for (keys, 0..) |*key, i| key_slices[i] = key;
        const Doc = struct {
            enabled: bool,
            registry_url: []const u8,
            auto_pull: bool,
            auto_publish: bool,
            auto_activate_verified: bool,
            idle_cadence_s: f64,
            thermal_budget_ms_per_min: f64,
            pinned_publishers: [][]const u8,
        };
        return std.json.Stringify.valueAlloc(allocator, Doc{
            .enabled = self.enabled,
            .registry_url = self.registry_url.slice(),
            .auto_pull = self.auto_pull,
            .auto_publish = self.auto_publish,
            .auto_activate_verified = self.auto_activate_verified,
            .idle_cadence_s = self.idle_cadence_s,
            .thermal_budget_ms_per_min = self.thermal_budget_ms_per_min,
            .pinned_publishers = key_slices[0..keys.len],
        }, .{});
    }

    pub fn saveAtomic(self: *const HiveConfig, allocator: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) !void {
        const bytes = try self.jsonAlloc(allocator);
        defer allocator.free(bytes);
        const perms = privateFilePermissions();
        var atomic = try dir.createFileAtomic(io, name, .{ .replace = true, .permissions = perms });
        defer atomic.deinit(io);
        try atomic.file.writePositionalAll(io, bytes, 0);
        try atomic.file.sync(io);
        if (@hasDecl(std.Io.File.Permissions, "fromMode")) {
            try atomic.file.setPermissions(io, perms);
        }
        try atomic.replace(io);
    }

    pub fn loadFromDir(allocator: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) !HiveConfig {
        const bytes = try dir.readFileAlloc(io, name, allocator, .limited(max_config_bytes));
        defer allocator.free(bytes);
        return fromJson(allocator, bytes);
    }
};

fn privateFilePermissions() std.Io.File.Permissions {
    if (@hasDecl(std.Io.File.Permissions, "fromMode")) return .fromMode(0o600);
    return .default_file;
}

fn readBool(v: Value) ConfigError!bool {
    return switch (v) {
        .bool => |b| b,
        else => error.BadConfigType,
    };
}

fn readFiniteNumber(v: Value) ConfigError!f64 {
    const number: f64 = switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |f| f,
        else => return error.BadConfigType,
    };
    if (!std.math.isFinite(number)) return error.NonFiniteNumber;
    return number;
}

pub fn clampCadence(value: f64) f64 {
    if (!std.math.isFinite(value)) return default_idle_cadence_s;
    return std.math.clamp(value, idle_cadence_min_s, idle_cadence_max_s);
}

pub fn clampThermalBudget(value: f64) f64 {
    if (!std.math.isFinite(value)) return default_thermal_budget_ms_per_min;
    return std.math.clamp(value, thermal_budget_min_ms_per_min, thermal_budget_max_ms_per_min);
}

fn normalizePublisherKey(raw: []const u8) ?[publisher_key_hex_len]u8 {
    if (raw.len != publisher_key_hex_len) return null;
    var out: [publisher_key_hex_len]u8 = undefined;
    for (raw, 0..) |c, i| {
        if (!std.ascii.isHex(c)) return null;
        out[i] = std.ascii.toLower(c);
    }
    return out;
}

/// Empty means no registry; otherwise HTTPS anywhere or plain HTTP to this machine's loopback only.
pub fn registryUrlAllowed(url: []const u8) bool {
    if (url.len == 0) return true;
    if (url.len > max_registry_url_bytes) return false;
    for (url) |c| {
        if (c <= 0x20 or c >= 0x7f) return false;
        if (c == '@' or c == '\\') return false;
    }
    var rest: []const u8 = undefined;
    var secure = false;
    if (url.len >= 8 and std.ascii.eqlIgnoreCase(url[0..8], "https://")) {
        rest = url[8..];
        secure = true;
    } else if (url.len >= 7 and std.ascii.eqlIgnoreCase(url[0..7], "http://")) {
        rest = url[7..];
    } else {
        return false;
    }
    var authority_end = rest.len;
    for (rest, 0..) |c, i| {
        if (c == '/' or c == '?' or c == '#') {
            authority_end = i;
            break;
        }
    }
    const parsed = parseAuthority(rest[0..authority_end]) orelse return false;
    if (secure) return validSecureHost(parsed.host);
    return isLoopbackHost(parsed.host);
}

const Authority = struct { host: []const u8 };

fn parseAuthority(auth: []const u8) ?Authority {
    if (auth.len == 0) return null;
    if (auth[0] == '[') {
        const close = std.mem.indexOfScalar(u8, auth, ']') orelse return null;
        if (close + 1 < auth.len) {
            if (auth[close + 1] != ':') return null;
            if (!validPort(auth[close + 2 ..])) return null;
        }
        return .{ .host = auth[0 .. close + 1] };
    }
    const colon = std.mem.indexOfScalar(u8, auth, ':');
    var host_end = auth.len;
    if (colon) |at| {
        if (std.mem.indexOfScalarPos(u8, auth, at + 1, ':') != null) return null;
        if (!validPort(auth[at + 1 ..])) return null;
        host_end = at;
    }
    if (host_end == 0) return null;
    return .{ .host = auth[0..host_end] };
}

fn validPort(port: []const u8) bool {
    if (port.len == 0 or port.len > 5) return false;
    var value: u32 = 0;
    for (port) |c| {
        if (!std.ascii.isDigit(c)) return false;
        value = value * 10 + (c - '0');
    }
    return value >= 1 and value <= 65535;
}

fn isLoopbackHost(host: []const u8) bool {
    if (!validHostSyntax(host)) return false;
    return std.ascii.eqlIgnoreCase(host, "localhost") or
        std.mem.eql(u8, host, "127.0.0.1") or
        std.ascii.eqlIgnoreCase(host, "[::1]");
}

fn validSecureHost(host: []const u8) bool {
    return validHostSyntax(host);
}

fn validHostSyntax(host: []const u8) bool {
    if (host.len == 0 or host.len > 253) return false;
    if (host[0] == '[') return validBracketedIpv6(host);
    var label_len: usize = 0;
    var label_start: usize = 0;
    for (host, 0..) |c, i| {
        if (c == '.') {
            if (!validLabel(host[label_start..i])) return false;
            label_len = 0;
            label_start = i + 1;
            continue;
        }
        if (!(std.ascii.isAlphanumeric(c) or c == '-')) return false;
        label_len += 1;
        if (label_len > 63) return false;
    }
    return label_len > 0 and validLabel(host[label_start..]);
}

fn validLabel(label: []const u8) bool {
    if (label.len == 0 or label.len > 63) return false;
    if (label[0] == '-' or label[label.len - 1] == '-') return false;
    for (label) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '-')) return false;
    }
    return true;
}

fn validBracketedIpv6(host: []const u8) bool {
    if (host.len < 4 or host[0] != '[' or host[host.len - 1] != ']') return false;
    _ = std.Io.net.IpAddress.parseIp6(host[1 .. host.len - 1], 0) catch return false;
    return true;
}
