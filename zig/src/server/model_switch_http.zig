//! The `--allow-switch` fixtures' HTTP client (#4816): one request per connection, and the waits the host tests use.
const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;

pub const Reply = struct { status: u16, head: []const u8, body: []const u8 };

/// One request on its own connection, the whole response read; `key` adds a bearer when non-empty.
pub fn request(a: Allocator, io: std.Io, port: u16, method: []const u8, path: []const u8, body: []const u8, key: []const u8) !Reply {
    const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    const stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    const auth = if (key.len > 0) try std.fmt.allocPrint(a, "Authorization: Bearer {s}\r\n", .{key}) else "";
    const head = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ method, path, auth, body.len, body });
    var wbuf: [4096]u8 = undefined;
    var w = std.Io.net.Stream.Writer.init(stream, io, &wbuf);
    try w.interface.writeAll(head);
    try w.interface.flush();
    var rbuf: [16384]u8 = undefined;
    var r = std.Io.net.Stream.Reader.init(stream, io, &rbuf);
    const text = try r.interface.allocRemaining(a, .limited(1 << 22));
    const split = std.mem.indexOf(u8, text, "\r\n\r\n") orelse return error.Head;
    var payload: []const u8 = text[split + 4 ..];
    if (std.mem.indexOf(u8, text[0..split], "chunked") != null) payload = try unchunk(a, payload);
    return .{ .status = try std.fmt.parseInt(u16, text[9..12], 10), .head = text[0..split], .body = payload };
}

fn unchunk(a: Allocator, s: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        const eol = std.mem.indexOfPos(u8, s, i, "\r\n") orelse break;
        const n = try std.fmt.parseInt(usize, std.mem.trim(u8, s[i..eol], " "), 16);
        if (n == 0) break;
        try out.appendSlice(a, s[eol + 2 .. eol + 2 + n]);
        i = eol + 2 + n + 2;
    }
    return out.items;
}

/// Whether the server says its engine is parked, read from the public ledger (no internal state needed).
pub fn isParked(a: Allocator, io: std.Io, port: u16) bool {
    const reply = request(a, io, port, "GET", "/v1/load", "", "") catch return false;
    return std.mem.indexOf(u8, reply.body, "\"parked\": true") != null;
}

/// Waits for the idle unload's own park, through the ledger it publishes; panics when it never comes.
pub fn waitParked(a: Allocator, io: std.Io, port: u16) void {
    var waited: usize = 0;
    while (!isParked(a, io, port)) : (waited += 1) {
        if (waited == 500) @panic("the idle unload did not park the engine");
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    }
}

/// Waits (1 ms a turn) for `cond`; a fixture that never gets there fails the test rather than hanging it.
pub fn waitUntil(io: std.Io, comptime cond: fn () bool) void {
    var waited: usize = 0;
    while (!cond()) : (waited += 1) {
        if (waited == 20_000) @panic("the fixture did not reach its condition");
        std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    }
}

/// A chat body whose prompt marks the reply (`@hold`, `@slow`), streamed or not.
pub fn chatBody(a: Allocator, marker: []const u8, stream: bool) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"user\",\"content\":\"go {s}\"}}],\"stream\":{},\"max_tokens\":64}}", .{ marker, stream });
}

pub fn switchBody(a: Allocator, name: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"model\":{s}}}", .{try json.quote(a, name, .{})});
}

pub fn expectStatus(r: Reply, code: u16) !void {
    if (r.status != code) {
        std.debug.print("expected {d}, got {d}: {s}\n", .{ code, r.status, r.body[0..@min(r.body.len, 400)] });
        return error.UnexpectedStatus;
    }
}

/// The error body's message, as a failed reply carries it.
pub fn errorMessage(a: Allocator, body: []const u8) ?[]const u8 {
    const parsed = json.parse(a, body) catch return null;
    const v = switch (parsed) {
        .ok => |x| x,
        .err => return null,
    };
    return (v.get("error") orelse return null).strField("message");
}

/// The reply's message text, as the OpenAI shape carries it.
pub fn messageContent(a: Allocator, body: []const u8) ?[]const u8 {
    const parsed = json.parse(a, body) catch return null;
    const v = switch (parsed) {
        .ok => |x| x,
        .err => return null,
    };
    const choices = (v.get("choices") orelse return null).items() orelse return null;
    if (choices.len == 0) return null;
    return (choices[0].get("message") orelse return null).strField("content");
}

/// One request on its own thread, for a test that must look at the server while it is in progress.
pub const Background = struct {
    a: Allocator,
    io: std.Io,
    port: u16,
    path: []const u8,
    body: []const u8,
    key: []const u8 = "",
    reply: ?Reply = null,
    failed: bool = false,
    pub fn run(b: *Background) void {
        b.reply = request(b.a, b.io, b.port, "POST", b.path, b.body, b.key) catch {
            b.failed = true;
            return;
        };
    }
};

/// Writes one file into `dir/name` as a real cache's own tokenizer or weight file would be.
pub fn writeInto(gpa: Allocator, io: std.Io, dir: []const u8, name: []const u8, file: []const u8, data: []const u8) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, name, file });
    defer gpa.free(path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = data });
}

/// Writes a key file only its owner may read, as auth.Store requires: mode 0600 on POSIX, an owner-only ACL on Windows.
pub fn writeKeyFile(gpa: Allocator, io: std.Io, path: []const u8, data: []const u8) !void {
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = data });
    const sys = @import("sys");
    const pathz = try std.fmt.allocPrintSentinel(gpa, "{s}", .{path}, 0);
    defer gpa.free(pathz);
    if (@import("builtin").os.tag == .windows) return @import("file_acl.zig").restrictToOwner(pathz);
    if (sys.c.fchmodat(sys.posix.AT.FDCWD, pathz, 0o600, 0) != 0) return error.KeyPermissions;
}
