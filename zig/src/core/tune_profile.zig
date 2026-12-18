//! Versioned per-device autotuner profile schema, atomic persistence, path sanitization, and env-var precedence.

const std = @import("std");
const sys = @import("sys");
const atomic_file = sys.atomic_file;
const tune_catalog = sys.tune_catalog;
const Allocator = std.mem.Allocator;

pub const current_schema_version: u32 = 1;
const max_profile_bytes: usize = 256 * 1024;
const max_segment_len: usize = 128;

pub const Override = struct { name: []const u8, value: []const u8 };

pub const Profile = struct {
    schema_version: u32 = current_schema_version,
    device_fingerprint: []const u8,
    checkpoint_id: []const u8,
    binary_version: []const u8,
    baseline_logit_sha256: []const u8,
    exact_verified: bool,
    overrides: []const Override,
    median_gain_pct: f64,
    measured_at_utc: []const u8,

    pub fn deinit(self: *Profile, a: Allocator) void {
        a.free(self.device_fingerprint);
        a.free(self.checkpoint_id);
        a.free(self.binary_version);
        a.free(self.baseline_logit_sha256);
        a.free(self.measured_at_utc);
        for (self.overrides) |ov| {
            a.free(ov.name);
            a.free(ov.value);
        }
        a.free(self.overrides);
        self.* = undefined;
    }
};

pub const ParseError = error{ OutOfMemory, MalformedJson, UnsupportedSchemaVersion, InvalidPathSegment, InvalidBaselineHash, InvalidMetric, DuplicateOverride };

pub const VerifyError = ParseError || tune_catalog.OverrideValidationError || error{NotExactVerified};

/// Rejects empty, overly long, dot-traversal, separator, null-byte, or non-identifier path segments.
pub fn isSafeSegment(seg: []const u8) bool {
    if (seg.len == 0 or seg.len > max_segment_len) return false;
    if (seg[0] == '.' or std.mem.indexOf(u8, seg, "..") != null) return false;
    for (seg) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '_' or ch == '-')) return false;
    }
    return true;
}

pub fn formatSha256Hex(digest: [32]u8) [64]u8 {
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn isValidSha256Hex(text: []const u8) bool {
    if (text.len != 64) return false;
    for (text) |ch| if (!std.ascii.isHex(ch)) return false;
    return true;
}

pub fn formatUtcTimestamp(io: std.Io) [20]u8 {
    const ns = std.Io.Clock.real.now(io).toNanoseconds();
    const secs: u64 = if (ns > 0) @intCast(@divFloor(ns, std.time.ns_per_s)) else 0;
    const es = std.time.epoch.EpochSeconds{ .secs = secs };
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    var buf: [20]u8 = undefined;
    _ = std.fmt.bufPrint(&buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        yd.year,              md.month.numeric(),      md.day_index + 1,
        ds.getHoursIntoDay(), ds.getMinutesIntoHour(), ds.getSecondsIntoMinute(),
    }) catch unreachable;
    return buf;
}

pub fn tuneRootDir(a: Allocator, home: []const u8) ![]u8 {
    if (home.len == 0 or std.mem.indexOfScalar(u8, home, 0) != null) return error.InvalidHomePath;
    return std.fs.path.join(a, &.{ home, ".tensorfold", "tune" });
}

pub fn deviceDir(a: Allocator, home: []const u8, device_fingerprint: []const u8) ![]u8 {
    if (!isSafeSegment(device_fingerprint)) return error.InvalidPathSegment;
    const root = try tuneRootDir(a, home);
    defer a.free(root);
    return std.fs.path.join(a, &.{ root, device_fingerprint });
}

/// Builds ~/.tensorfold/tune/<fingerprint>/<checkpoint_id>.json after strict path sanitization.
pub fn profilePath(a: Allocator, home: []const u8, device_fingerprint: []const u8, checkpoint_id: []const u8) ![]u8 {
    if (!isSafeSegment(checkpoint_id)) return error.InvalidPathSegment;
    const dir = try deviceDir(a, home, device_fingerprint);
    defer a.free(dir);
    const file_name = try std.fmt.allocPrint(a, "{s}.json", .{checkpoint_id});
    defer a.free(file_name);
    return std.fs.path.join(a, &.{ dir, file_name });
}

pub fn validateStructure(profile: Profile) ParseError!void {
    if (profile.schema_version != current_schema_version) return error.UnsupportedSchemaVersion;
    if (!isSafeSegment(profile.device_fingerprint) or !isSafeSegment(profile.checkpoint_id)) return error.InvalidPathSegment;
    if (profile.binary_version.len == 0 or profile.measured_at_utc.len == 0) return error.MalformedJson;
    if (!isValidSha256Hex(profile.baseline_logit_sha256)) return error.InvalidBaselineHash;
    if (!std.math.isFinite(profile.median_gain_pct)) return error.InvalidMetric;
    for (profile.overrides, 0..) |ov, i| {
        if (ov.name.len == 0) return error.MalformedJson;
        for (profile.overrides[0..i]) |prev| if (std.mem.eql(u8, prev.name, ov.name)) return error.DuplicateOverride;
    }
}

/// Validates schema, exact-verification requirement, and every override against tune_catalog and environment.zig.
pub fn verifyProfile(profile: Profile, require_exact: bool) VerifyError!void {
    try validateStructure(profile);
    if (require_exact and !profile.exact_verified) return error.NotExactVerified;
    for (profile.overrides) |ov| try tune_catalog.validateOverride(ov.name, ov.value, !require_exact);
}

/// A profile file's check: `detail` is "ok" or the error's name, as `tensorfold tune --verify-profile` reports it.
pub const Verdict = struct { valid: bool, detail: []const u8 };

/// Loads `path` and checks it as an exact-verified profile; every failure, allocation included, is a verdict.
pub fn verifyAtPath(a: Allocator, io: std.Io, path: []const u8) Verdict {
    var prof = loadFromPath(a, io, path) catch |e| return .{ .valid = false, .detail = @errorName(e) };
    defer prof.deinit(a);
    verifyProfile(prof, true) catch |e| return .{ .valid = false, .detail = @errorName(e) };
    return .{ .valid = true, .detail = "ok" };
}

/// `--verify-profile --json`'s document, shared with the MCP tune_verify tool.
pub fn verdictJson(a: Allocator, v: Verdict, path: []const u8) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{ .valid = v.valid, .detail = v.detail, .path = path }, .{});
}

pub fn formatJson(a: Allocator, profile: Profile) ![]u8 {
    try validateStructure(profile);
    return std.json.Stringify.valueAlloc(a, profile, .{ .whitespace = .indent_2 });
}

pub fn parseJson(a: Allocator, bytes: []const u8) ParseError!Profile {
    var parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MalformedJson,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.MalformedJson;
    const obj = parsed.value.object;
    const ver_v = obj.get("schema_version") orelse return error.MalformedJson;
    if (ver_v != .integer or ver_v.integer < 0) return error.MalformedJson;
    if (ver_v.integer != current_schema_version) return error.UnsupportedSchemaVersion;
    const fp_raw = getString(obj, "device_fingerprint") orelse return error.MalformedJson;
    const ckpt_raw = getString(obj, "checkpoint_id") orelse return error.MalformedJson;
    if (!isSafeSegment(fp_raw) or !isSafeSegment(ckpt_raw)) return error.InvalidPathSegment;
    const bin_raw = getString(obj, "binary_version") orelse return error.MalformedJson;
    const utc_raw = getString(obj, "measured_at_utc") orelse return error.MalformedJson;
    if (bin_raw.len == 0 or utc_raw.len == 0) return error.MalformedJson;
    const sha_raw = getString(obj, "baseline_logit_sha256") orelse return error.MalformedJson;
    if (!isValidSha256Hex(sha_raw)) return error.InvalidBaselineHash;
    const exact_v = obj.get("exact_verified") orelse return error.MalformedJson;
    if (exact_v != .bool) return error.MalformedJson;
    const gain_val = getFiniteFloat(obj, "median_gain_pct") orelse return error.InvalidMetric;
    const ov_v = obj.get("overrides") orelse return error.MalformedJson;
    if (ov_v != .array) return error.MalformedJson;
    const overrides = try parseOverrides(a, ov_v.array.items);
    errdefer {
        for (overrides) |ov| {
            a.free(ov.name);
            a.free(ov.value);
        }
        a.free(overrides);
    }
    const fp = try a.dupe(u8, fp_raw);
    errdefer a.free(fp);
    const ckpt = try a.dupe(u8, ckpt_raw);
    errdefer a.free(ckpt);
    const bin = try a.dupe(u8, bin_raw);
    errdefer a.free(bin);
    const sha = try a.dupe(u8, sha_raw);
    errdefer a.free(sha);
    const utc = try a.dupe(u8, utc_raw);
    return .{
        .schema_version = current_schema_version,
        .device_fingerprint = fp,
        .checkpoint_id = ckpt,
        .binary_version = bin,
        .baseline_logit_sha256 = sha,
        .exact_verified = exact_v.bool,
        .overrides = overrides,
        .median_gain_pct = gain_val,
        .measured_at_utc = utc,
    };
}

fn parseOverrides(a: Allocator, items: []const std.json.Value) ParseError![]Override {
    const out = try a.alloc(Override, items.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |ov| {
            a.free(ov.name);
            a.free(ov.value);
        }
        a.free(out);
    }
    for (items) |item| {
        if (item != .object) return error.MalformedJson;
        const name_raw = getString(item.object, "name") orelse return error.MalformedJson;
        const val_raw = getString(item.object, "value") orelse return error.MalformedJson;
        if (name_raw.len == 0) return error.MalformedJson;
        for (out[0..built]) |prev| if (std.mem.eql(u8, prev.name, name_raw)) return error.DuplicateOverride;
        const name_dup = try a.dupe(u8, name_raw);
        errdefer a.free(name_dup);
        out[built] = .{ .name = name_dup, .value = try a.dupe(u8, val_raw) };
        built += 1;
    }
    return out;
}

pub fn saveAtPath(a: Allocator, io: std.Io, path: []const u8, profile: Profile) !void {
    const encoded = try formatJson(a, profile);
    defer a.free(encoded);
    if (std.fs.path.dirname(path)) |parent| if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    try atomic_file.replace(a, path, &.{ encoded, "\n" });
}

pub fn save(a: Allocator, io: std.Io, home: []const u8, profile: Profile) !void {
    const path = try profilePath(a, home, profile.device_fingerprint, profile.checkpoint_id);
    defer a.free(path);
    try saveAtPath(a, io, path, profile);
}

pub fn loadFromPath(a: Allocator, io: std.Io, path: []const u8) !Profile {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_profile_bytes));
    defer a.free(bytes);
    return parseJson(a, bytes);
}

pub fn load(a: Allocator, io: std.Io, home: []const u8, device_fingerprint: []const u8, checkpoint_id: []const u8) !Profile {
    const path = try profilePath(a, home, device_fingerprint, checkpoint_id);
    defer a.free(path);
    return loadFromPath(a, io, path);
}

pub fn remove(a: Allocator, io: std.Io, home: []const u8, device_fingerprint: []const u8, checkpoint_id: []const u8) !bool {
    const path = try profilePath(a, home, device_fingerprint, checkpoint_id);
    defer a.free(path);
    std.Io.Dir.cwd().deleteFile(io, path) catch |e| switch (e) {
        error.FileNotFound => return false,
        else => return e,
    };
    return true;
}

pub fn removeTreeIfPresent(io: std.Io, path: []const u8) !bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch |e| switch (e) {
        error.FileNotFound => return false,
        else => return e,
    };
    d.close(io);
    try std.Io.Dir.cwd().deleteTree(io, path);
    return true;
}

/// Precedence rule: an explicit user environment variable always overrides any tuned profile value.
pub fn effectiveValue(profile: Profile, knob_name: []const u8, user_env_value: ?[]const u8) ?[]const u8 {
    if (user_env_value) |explicit| return explicit;
    if (!profile.exact_verified) return null;
    for (profile.overrides) |ov| if (std.mem.eql(u8, ov.name, knob_name)) return ov.value;
    return null;
}

/// Merges profile overrides with explicit user overrides; user values win and unverified profiles are ignored.
pub fn resolveOverrides(a: Allocator, profile: Profile, user_overrides: []const Override) ![]Override {
    var out: std.ArrayList(Override) = .empty;
    errdefer out.deinit(a);
    for (user_overrides) |uov| try out.append(a, uov);
    if (profile.exact_verified) {
        for (profile.overrides) |pov| {
            var overridden = false;
            for (user_overrides) |uov| if (std.mem.eql(u8, uov.name, pov.name)) {
                overridden = true;
                break;
            };
            if (!overridden) try out.append(a, pov);
        }
    }
    return out.toOwnedSlice(a);
}

fn getString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn getFiniteFloat(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    const x: f64 = switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return null,
    };
    return if (std.math.isFinite(x)) x else null;
}
