//! API keys held as SHA-256 digests with labels; a restricted key file reread on change or SIGHUP.
const std = @import("std");
const platform = @import("sys");
const posix = platform.posix;
const builtin = @import("builtin");
const log = @import("log.zig");
const meta = @import("file_meta.zig").meta;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const scope = @import("auth_scope.zig");
pub const loopback_policy = @import("loopback_auth.zig");

const Key = struct { digest: [32]u8, label: []const u8, scopes: scope.Scopes = scope.full };
/// A verified key: the request's own copy of its label, its digest (admission's principal) and its scopes.
pub const Matched = struct { label: []const u8, digest: [32]u8, scopes: scope.Scopes };

pub var reload_requested: std.atomic.Value(bool) = .init(false);

fn onHangup(_: posix.SIG) callconv(.c) void {
    reload_requested.store(true, .release);
}

/// Hears SIGHUP as "reread the key file".
pub fn installHangup() void {
    const action: posix.Sigaction = .{ .handler = .{ .handler = onHangup }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.HUP, &action, null);
}

pub const Store = struct {
    gpa: Allocator,
    static: std.ArrayList(Key) = .empty,
    path: ?[]const u8,
    metrics_open: bool,
    mutex: std.Io.Mutex = .init,
    file: []Key = &.{},
    file_arena: ?std.heap.ArenaAllocator = null,
    valid: bool = true,
    stamp: [5]i128 = .{ 0, 0, 0, 0, 0 },
    checked_ns: ?i96 = null,
    /// The digest of the key a router relays under (router_caller.zig): only its requests may name their caller.
    router_key: ?[32]u8 = null,

    /// ``keys`` from --api-key, ``environment`` from TENSORFOLD_API_KEY; errors carry Python's message.
    pub fn init(gpa: Allocator, keys: []const []const u8, environment: []const u8, path: ?[]const u8, metrics_open: bool, problem: *[]const u8) !Store {
        var store: Store = .{ .gpa = gpa, .path = path, .metrics_open = metrics_open };
        errdefer store.deinit();
        for (keys, 1..) |key, i| {
            const d = digest(key) orelse return fail(problem, "API keys must be nonempty text without whitespace");
            try store.static.ensureUnusedCapacity(gpa, 1);
            store.static.appendAssumeCapacity(.{ .digest = d, .label = try std.fmt.allocPrint(gpa, "cli-{d}", .{i}) });
        }
        var it = std.mem.splitScalar(u8, environment, ',');
        var i: usize = 0;
        while (it.next()) |raw| {
            i += 1;
            const key = std.mem.trim(u8, raw, " \t\r\n\x0b\x0c");
            if (key.len == 0) continue;
            const d = digest(key) orelse return fail(problem, "API keys must be nonempty text without whitespace");
            try store.static.ensureUnusedCapacity(gpa, 1);
            store.static.appendAssumeCapacity(.{ .digest = d, .label = try std.fmt.allocPrint(gpa, "env-{d}", .{i}) });
        }
        if (path != null) {
            store.readFile(problem) catch |e| switch (e) {
                error.Unsafe => {
                    if (problem.len == 0) problem.* = "API key file cannot be opened safely";
                    return error.KeyFile;
                },
                error.Invalid => return error.KeyFile,
                error.OutOfMemory => return error.OutOfMemory,
            };
        }
        return store;
    }

    pub fn deinit(s: *Store) void {
        for (s.static.items) |key| s.gpa.free(key.label);
        s.static.deinit(s.gpa);
        if (s.file_arena) |*arena| arena.deinit();
    }

    fn fail(problem: *[]const u8, message: []const u8) error{KeyFile} {
        problem.* = message;
        return error.KeyFile;
    }

    /// Trusts ``key``, the one the router started this child with, to name the client it relays for; blank trusts none.
    pub fn trustRouterKey(s: *Store, key: []const u8) void {
        s.router_key = digest(std.mem.trim(u8, key, " \t\r\n\x0b\x0c"));
    }

    /// Whether ``d`` is the router's key, compared in constant time.
    pub fn isRouterKey(s: *const Store, d: [32]u8) bool {
        const mine = s.router_key orelse return false;
        return std.crypto.timing_safe.eql([32]u8, mine, d);
    }

    pub fn enabled(s: *const Store) bool {
        return s.static.items.len > 0 or s.path != null;
    }

    /// Reads the key file, replacing the file's keys; Unsafe for an OS error, Invalid with ``problem`` set.
    fn readFile(s: *Store, problem: *[]const u8) error{ Unsafe, Invalid, OutOfMemory }!void {
        const path = s.path.?;
        const pathz = try s.gpa.dupeSentinel(u8, path, 0);
        defer s.gpa.free(pathz);
        const fd = openKeys(pathz) catch return error.Unsafe;
        defer _ = platform.c.close(fd);
        const st = meta(fd, null) orelse return error.Unsafe;
        if ((st.mode & platform.c.S.IFMT) != platform.c.S.IFREG or st.mode & 0o066 != 0) {
            // the path and mode read, for a chmod 600 that did not take; once, as refresh retries a refused file
            if (s.valid) log.line("API key file {s}: mode 0{o}, {s}", .{ path, st.mode & 0o7777, if ((st.mode & platform.c.S.IFMT) != platform.c.S.IFREG) "not a regular file" else "readable or writable by other users" });
            problem.* = "API key file must be a regular file unreadable and unwritable by other users; use chmod 600";
            return error.Invalid;
        }
        if (st.size > 1 << 20) {
            problem.* = "API key file exceeds 1 MiB";
            return error.Invalid;
        }
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const text = try a.alloc(u8, (1 << 20) + 1);
        var got: usize = 0;
        while (got < text.len) {
            const n = readKeys(fd, text[got..]) catch return error.Unsafe;
            if (n == 0) break;
            got += n;
        }
        if (got > 1 << 20) {
            problem.* = "API key file exceeds 1 MiB";
            return error.Invalid;
        }
        if (!std.unicode.utf8ValidateSlice(text[0..got])) return error.Unsafe;
        var keys: std.ArrayList(Key) = .empty;
        // one key, one set of scopes: a restricted line cannot be shadowed by a full copy of the same key
        var assigned: std.AutoHashMapUnmanaged([32]u8, scope.Scopes) = .empty;
        for (s.static.items) |old| try assigned.put(a, old.digest, old.scopes);
        var lines = std.mem.splitAny(u8, text[0..got], "\n\r");
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\x0b\x0c\x1c\x1d\x1e\x1f");
            if (line.len == 0 or line[0] == '#') continue;
            var label: []const u8 = undefined;
            var scopes = scope.full;
            var key: []const u8 = line;
            if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
                const parsed = scope.parseLabel(std.mem.trim(u8, line[0..colon], " \t")) catch |e| {
                    problem.* = if (e == error.InvalidLabel)
                        "API key labels need 1-64 letters, digits, dots, underscores or hyphens"
                    else
                        "API key scopes are [inference], [read], [inference,read], [switch], [inference,switch], [read,switch] or [admin]";
                    return error.Invalid;
                };
                label = parsed.name;
                scopes = parsed.scopes;
                key = std.mem.trim(u8, line[colon + 1 ..], " \t");
            } else label = try std.fmt.allocPrint(a, "file-{d}", .{keys.items.len + 1});
            const d = digest(key) orelse {
                problem.* = "API keys must be nonempty text without whitespace";
                return error.Invalid;
            };
            const seen = try assigned.getOrPut(a, d);
            if (seen.found_existing and !seen.value_ptr.eql(scopes)) {
                problem.* = "the same API key cannot have different scopes";
                return error.Invalid;
            }
            seen.value_ptr.* = scopes;
            try keys.append(a, .{ .digest = d, .label = try a.dupe(u8, label), .scopes = scopes });
        }
        if (keys.items.len == 0) {
            problem.* = "API key file contains no keys";
            return error.Invalid;
        }
        if (s.file_arena) |*old| old.deinit();
        s.file_arena = arena;
        s.file = keys.items;
        s.stamp = .{ st.dev, st.ino, st.mtime_ns, st.size, st.mode };
    }

    fn statStamp(s: *Store) ?[5]i128 {
        const pathz = s.gpa.dupeSentinel(u8, s.path.?, 0) catch return null;
        defer s.gpa.free(pathz);
        const st = meta(-1, pathz) orelse return null;
        return .{ st.dev, st.ino, st.mtime_ns, st.size, st.mode };
    }

    /// Rereads the key file when SIGHUP asked or, at most once a second, when its stamp changed.
    fn refresh(s: *Store, now_ns: i96) void {
        if (s.path == null) return;
        const forced = reload_requested.swap(false, .acq_rel);
        if (!forced) if (s.checked_ns) |last| if (now_ns - last < std.time.ns_per_s) return;
        s.checked_ns = now_ns;
        var problem: []const u8 = "";
        const stamp = s.statStamp();
        if (stamp == null or forced or !s.valid or !std.mem.eql(i128, &stamp.?, &s.stamp)) {
            const ok = if (stamp == null) false else if (s.readFile(&problem)) |_| true else |_| false;
            if (ok) {
                s.valid = true;
            } else {
                if (s.valid) log.line("API key file reload refused; authenticated routes remain closed", .{});
                if (s.file_arena) |*old| old.deinit();
                s.file_arena = null;
                s.file = &.{};
                s.valid = false;
            }
        }
    }

    /// The label of the key a request carries (Authorization: Bearer, or x-api-key), or null.
    pub fn match(s: *Store, a: Allocator, authorization: ?[]const u8, x_api_key: ?[]const u8) ?[]const u8 {
        return if (s.matchIdentity(a, authorization, x_api_key)) |matched| matched.label else null;
    }

    /// The key a request carries with its scopes; the first configured key wins when headers hold one.
    pub fn matchIdentity(s: *Store, a: Allocator, authorization: ?[]const u8, x_api_key: ?[]const u8) ?Matched {
        return s.matchIdentityHeaders(a, authorization, x_api_key, null);
    }

    /// Constant-time key verification across Authorization: Bearer, x-api-key and x-goog-api-key.
    pub fn matchIdentityHeaders(s: *Store, a: Allocator, authorization: ?[]const u8, x_api_key: ?[]const u8, x_goog_api_key: ?[]const u8) ?Matched {
        const m = log.io();
        s.mutex.lockUncancelable(m);
        defer s.mutex.unlock(m);
        s.refresh(std.Io.Clock.awake.now(m).toNanoseconds());
        var candidates: [3][32]u8 = undefined;
        candidates[0] = emptyDigest();
        if (authorization) |value| {
            if (std.mem.indexOfScalar(u8, value, ' ')) |space| {
                if (std.ascii.eqlIgnoreCase(value[0..space], "bearer")) candidates[0] = headerDigest(a, std.mem.trim(u8, value[space + 1 ..], latin1_space));
            }
        }
        candidates[1] = if (x_api_key) |value| headerDigest(a, value) else emptyDigest();
        candidates[2] = if (x_goog_api_key) |value| headerDigest(a, value) else emptyDigest();
        var selected: ?Key = null;
        for ([_][]Key{ s.static.items, s.file }) |keys| for (keys) |key| {
            var matched = false;
            for (candidates) |c| matched = std.crypto.timing_safe.eql([32]u8, key.digest, c) or matched;
            if (matched and selected == null) selected = key;
        };
        if (!s.valid) return null;
        const key = selected orelse return null;
        // the request's own copy: a reload frees the file's
        return .{ .label = a.dupe(u8, key.label) catch return null, .digest = key.digest, .scopes = key.scopes };
    }

    /// The key with this digest in the current store, after its refresh; null once it is gone or the file is refused.
    pub fn byDigest(s: *Store, a: Allocator, d: [32]u8) ?Matched {
        const m = log.io();
        s.mutex.lockUncancelable(m);
        defer s.mutex.unlock(m);
        s.refresh(std.Io.Clock.awake.now(m).toNanoseconds());
        if (!s.valid) return null;
        for ([_][]Key{ s.static.items, s.file }) |keys| for (keys) |key| {
            if (std.crypto.timing_safe.eql([32]u8, key.digest, d))
                return .{ .label = a.dupe(u8, key.label) catch return null, .digest = d, .scopes = key.scopes };
        };
        return null;
    }
};

const latin1_space = " \t\r\n\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0";

/// A header value is latin-1 text whose UTF-8 is hashed, as Python decodes and encodes it.
fn headerDigest(a: Allocator, value: []const u8) [32]u8 {
    const text = @import("http_conn.zig").latin1(a, value) catch return emptyDigest();
    return digest(text) orelse emptyDigest();
}

fn emptyDigest() [32]u8 {
    var out: [32]u8 = undefined;
    Sha256.hash("", &out, .{});
    return out;
}

/// A managed-start key is 1-256 UTF-8 bytes whose scalars fit Latin-1 and exclude whitespace or controls.
pub fn validKey(key: []const u8) bool {
    if (key.len == 0 or key.len > 256) return false;
    var view = std.unicode.Utf8View.init(key) catch return false;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| if (cp > 0xff or cp < 0x20 or (cp >= 0x7f and cp <= 0x9f) or isSpace(cp)) return false;
    return true;
}

/// SHA-256 of a server key, preserving main's acceptance of any-length UTF-8 without C0 controls or Unicode whitespace.
fn digest(key: []const u8) ?[32]u8 {
    if (key.len == 0) return null;
    var view = std.unicode.Utf8View.init(key) catch return null;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| if (cp < 32 or isSpace(cp)) return null;
    var out: [32]u8 = undefined;
    Sha256.hash(key, &out, .{});
    return out;
}

fn isSpace(cp: u21) bool {
    return switch (cp) {
        ' ', 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

/// Every route needs a key except the explicit public page, health and opened metrics paths.
pub fn gated(raw_path: []const u8, metrics_open: bool) bool {
    const path = routePath(raw_path);
    if (path.len == 0 or std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/slide") or publicAsset(path)) return false;
    if (metrics_open and (std.mem.eql(u8, path, "/metrics") or std.mem.eql(u8, path, "/v1/metrics") or std.mem.eql(u8, path, "/v1/load"))) return false;
    return true;
}

/// A request path without its query and trailing slashes.
pub fn routePath(raw: []const u8) []const u8 {
    const q = std.mem.indexOfScalar(u8, raw, '?') orelse raw.len;
    return std.mem.trimEnd(u8, raw[0..q], "/");
}

/// Whether ``host`` is a loopback address (a server without keys warns otherwise).
pub fn loopback(host: []const u8) bool {
    return loopback_policy.isLoopbackHost(host);
}

pub fn loopbackAddress(ip: std.Io.net.IpAddress) bool {
    return loopback_policy.isLoopbackIp(ip);
}

test "gates and digests" {
    try std.testing.expect(gated("/v1/models", false));
    try std.testing.expect(!gated("/health", false));
    try std.testing.expect(gated("/memory?reset_peak=1", true));
    try std.testing.expect(gated("/v1/memory/", true));
    try std.testing.expect(!gated("/metrics/", true));
    try std.testing.expect(gated("/alternative/chat/completions", false));
    try std.testing.expect(digest("has space") == null);
    try std.testing.expect(loopback("127.0.0.1") and loopback("::1") and loopback("[::1]") and !loopback("0.0.0.0") and !loopback("127.0.0.1.evil.com"));
}

test "the delete route sits behind the server's key, as every /v1 route and the --slide start do" {
    for ([_][]const u8{ "/v1/slide/fact/2", "/v1/slide/fact/2/", "/v1/slide/fact/2?x=1" }) |path| {
        try std.testing.expect(gated(path, false));
        try std.testing.expect(gated(path, true));
    }
}

test "auth cleanup after invalid initialization" {
    var problem: []const u8 = "";
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.KeyFile, Store.init(gpa, &.{ "sk-one", "has space" }, "", null, false, &problem));
    try std.testing.expectError(error.KeyFile, Store.init(gpa, &.{"sk-one"}, "sk-two,has space", null, false, &problem));
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const missing = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/missing", .{tmp.sub_path});
    defer gpa.free(missing);
    try std.testing.expectError(error.KeyFile, Store.init(gpa, &.{"sk-one"}, "sk-two", missing, false, &problem));
}

test "auth cleanup on every initialization allocation failure" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "keys", .data = "ops: sk-file\nsk-unlabelled\n" });
    const path = try std.fmt.allocPrintSentinel(gpa, ".zig-cache/tmp/{s}/keys", .{tmp.sub_path}, 0);
    defer gpa.free(path);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, 0o600, 0));
    try @import("file_acl.zig").restrictToOwner(path); // Windows: the folder's inherited ACL lets its users read it
    const Case = struct {
        fn run(a: Allocator, file: ?[]const u8) !void {
            var problem: []const u8 = "";
            var s = try Store.init(a, &.{ "sk-one", "sk-two", "sk-three", "sk-four" }, "sk-env", file, false, &problem);
            defer s.deinit();
            try std.testing.expectEqual(@as(usize, 5), s.static.items.len);
            try std.testing.expectEqual(@as(usize, if (file == null) 0 else 2), s.file.len);
        }
    };
    try std.testing.checkAllAllocationFailures(gpa, Case.run, .{null});
    try std.testing.checkAllAllocationFailures(gpa, Case.run, .{@as(?[]const u8, path)});
}

/// The key file opened for reading, never through a link (tool_id_key.zig opens its key file the same way).
pub fn openKeys(pathz: [*:0]const u8) !platform.c.fd_t {
    if (builtin.os.tag != .windows) return posix.openatZ(posix.AT.FDCWD, pathz, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true }, 0);
    const fd = platform.c.open(pathz, .{ .ACCMODE = .RDONLY });
    return if (fd < 0) error.OpenFailed else fd;
}

pub fn readKeys(fd: platform.c.fd_t, buf: []u8) !usize {
    if (builtin.os.tag != .windows) return posix.read(fd, buf);
    const n = platform.c.read(fd, buf.ptr, buf.len);
    return if (n < 0) error.ReadFailed else @intCast(n);
}

test "the key file: refused while others can read it, read at 0600, reread after an edit" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // refusal by mode bits; NTFS keeps access in ACLs
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "keys", .data = "ops: sk-one\n" });
    const path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/keys", .{tmp.sub_path}, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, 0o644, 0));
    var problem: []const u8 = "";
    try std.testing.expectError(error.KeyFile, Store.init(a, &.{}, "", path, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "chmod 600") != null);
    for ([_]platform.c.mode_t{ 0o620, 0o602, 0o622 }) |mode| {
        try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, mode, 0));
        try std.testing.expectError(error.KeyFile, Store.init(a, &.{}, "", path, false, &problem));
    }
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, 0o600, 0));
    var s = try Store.init(std.testing.allocator, &.{"sk-cli"}, "sk-env", path, false, &problem);
    defer s.deinit();
    try std.testing.expectEqualStrings("cli-1", s.match(a, "Bearer sk-cli", null).?);
    try std.testing.expectEqualStrings("env-1", s.match(a, null, "sk-env").?);
    try std.testing.expectEqualStrings("ops", s.match(a, "Bearer sk-one", null).?);
    const seen = meta(-1, path).?;
    try std.testing.expectEqual(@as(u64, 12), seen.size);
    try std.testing.expectEqual(@as(u32, 0o600), seen.mode & 0o777);
    try tmp.dir.writeFile(io, .{ .sub_path = "keys", .data = "ops: sk-one\nci: sk-two\n" });
    try std.testing.expect(!std.mem.eql(i128, &s.stamp, &s.statStamp().?));
    s.checked_ns = null;
    try std.testing.expectEqualStrings("ci", s.match(a, null, "sk-two").?);
}

test "the key file refusal logs the path and the mode the file system reported, once at startup and once a reload" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // refusal by mode bits; NTFS keeps access in ACLs
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "keys", .data = "ops: sk-one\n" });
    const path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/keys", .{tmp.sub_path}, 0);
    const Capture = struct {
        bytes: [1024]u8 = undefined,
        len: usize = 0,
        fn line(ctx: *anyopaque, text: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(self.bytes[self.len..][0..text.len], text);
            self.len += text.len;
        }
    };
    var capture: Capture = .{};
    log.Test.sink = .{ .ctx = &capture, .call = Capture.line };
    defer log.Test.sink = null;
    const mode_line = try std.fmt.allocPrint(a, "[tensorfold] API key file {s}: mode 0640, readable or writable by other users\n", .{path});
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, 0o640, 0));
    var problem: []const u8 = "";
    try std.testing.expectError(error.KeyFile, Store.init(a, &.{}, "", path, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "chmod 600") != null);
    try std.testing.expectEqualStrings(mode_line, capture.bytes[0..capture.len]);
    // a file read at 0600 and then refused: the line once, with the reload's own, not again on each retry
    capture.len = 0;
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, 0o600, 0));
    var s = try Store.init(std.testing.allocator, &.{}, "", path, false, &problem);
    defer s.deinit();
    try std.testing.expectEqual(@as(usize, 0), capture.len);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, 0o640, 0));
    const once = try std.mem.concat(a, u8, &.{ mode_line, "[tensorfold] API key file reload refused; authenticated routes remain closed\n" });
    for (0..2) |_| {
        s.checked_ns = null;
        try std.testing.expect(s.match(a, "Bearer sk-one", null) == null);
        try std.testing.expectEqualStrings(once, capture.bytes[0..capture.len]);
    }
}

test "a request's key label outlives a reload of the key file" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // refusal by mode bits; NTFS keeps access in ACLs
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "keys", .data = "ops: sk-one\n" });
    const path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/keys", .{tmp.sub_path}, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, 0o600, 0));
    var problem: []const u8 = "";
    var s = try Store.init(gpa, &.{}, "", path, false, &problem);
    defer if (s.file_arena) |*keys| keys.deinit();
    const label = s.match(a, "Bearer sk-one", null).?; // a request holds its label until it answers
    try tmp.dir.writeFile(io, .{ .sub_path = "keys", .data = "ops: sk-one\nci: sk-two\n" });
    s.checked_ns = null;
    try std.testing.expectEqualStrings("ci", s.match(a, null, "sk-two").?); // another request rereads the file
    try std.testing.expectEqualStrings("ops", label);
    const kept = s.match(a, null, "sk-two").?;
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, 0o644, 0));
    s.checked_ns = null;
    try std.testing.expect(s.match(a, "Bearer sk-one", null) == null); // a refused reload frees the file's keys too
    try std.testing.expectEqualStrings("ci", kept);
}

test {
    _ = @import("auth_routes_test.zig");
    _ = @import("loopback_auth_test.zig");
    _ = @import("loopback_auth_wiring_test.zig");
}

pub fn gatedRequest(method: []const u8, raw_path: []const u8, metrics_open: bool) bool {
    return !std.mem.eql(u8, method, "GET") or gated(raw_path, metrics_open);
}

fn publicAsset(path: []const u8) bool {
    for ([_][]const u8{ "data.js", "panel.js", "flat.js", "scene.js", "tower.js", "fx.js", "bloom.js", "layout.js" }) |name| {
        if (std.mem.startsWith(u8, path, "/slide/") and std.mem.eql(u8, path[7..], name)) return true;
    }
    return false;
}

test "security: every System One alias requires a key" {
    for ([_][]const u8{ "/systemone", "/systemone/", "/systemone?x=1", "/alternative/systemone", "/v1/systemone" }) |path| {
        try std.testing.expect(gated(path, false));
        try std.testing.expect(gated(path, true));
    }
}

test "security: key files cannot be written by another user" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "keys", .data = "ops: sk-local\n" });
    const path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/keys", .{tmp.sub_path}, 0);
    defer a.free(path);
    var problem: []const u8 = "";
    for ([_]u32{ 0o620, 0o602, 0o622 }) |mode| {
        try std.testing.expectEqual(@as(c_int, 0), platform.c.fchmodat(posix.AT.FDCWD, path, @intCast(mode), 0));
        if (Store.init(a, &.{}, "", path, false, &problem)) |value| {
            var store = value;
            store.deinit();
            return error.UnsafeKeyFileAccepted;
        } else |err| try std.testing.expectEqual(error.KeyFile, err);
    }
}
