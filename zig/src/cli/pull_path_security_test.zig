//! Credential hub regressions: EXLR8 path containment and credential reflection/redaction.
const std = @import("std");
const Allocator = std.mem.Allocator;
const pull = @import("pull.zig");
const auth_mod = @import("pull_auth.zig");
const Auth = auth_mod.Auth;
const exlr8_pull = @import("pull_exlr8.zig");
const runs = @import("pull_runs.zig");
const single = @import("pull_file.zig");
const FakeHub = @import("pull_test.zig").FakeHub;
const Map = std.process.Environ.Map;
const credential = @import("sys").credential;

pub const redaction_marker = "[redacted]";

pub const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
pub const plain_token = "fixture-token";
pub const literal_token = "fixture%2Ftoken";

pub fn target(head: []const u8) []const u8 {
    const start = std.mem.indexOfScalar(u8, head, ' ') orelse return "";
    const rest = head[start + 1 ..];
    return rest[0 .. std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len];
}

pub fn method(head: []const u8) []const u8 {
    return head[0 .. std.mem.indexOfScalar(u8, head, ' ') orelse return ""];
}

pub fn redirect(fake: *FakeHub, conn: std.Io.net.Stream, location: []const u8) bool {
    var buf: [8192]u8 = undefined;
    fake.sendAll(conn, std.fmt.bufPrint(&buf, "HTTP/1.1 302 Found\r\nLocation: {s}\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n", .{location}) catch return false);
    return true;
}

pub fn encoded(a: Allocator, text: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (text) |c| try out.print(a, "%{X:0>2}", .{c});
    return out.items;
}

pub fn envWithToken(a: Allocator, fake: *FakeHub, token: []const u8) !Map {
    var env: Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", try fake.endpoint(a));
    try env.put("HF_TOKEN", token);
    return env;
}

pub fn expectAbsent(text: []const u8, secret: []const u8) !void {
    try std.testing.expect(std.mem.indexOf(u8, text, secret) == null);
}

pub fn expectFinalContainment(a: Allocator, out: []const u8, err_out: []const u8, secret: []const u8) !void {
    for ([_][]const u8{ out, err_out }) |text| {
        var matcher = credential.Matcher.init(a, text);
        defer matcher.deinit();
        try std.testing.expect((try matcher.spanFrom(0, secret)) == null);
    }
}

// Pull configures one active token, so marker synthesis stays within that one-token API.
pub fn markerModelType(a: Allocator, io: std.Io, fake: *FakeHub, root: []const u8, secret: []const u8, model_type: []const u8) !void {
    const env = try envWithToken(a, fake, secret);
    fake.config = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\"}}", .{model_type});
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try pull.run(a, io, &out.writer, &err_out.writer, &env, root, "Org/Flash"));
    try expectFinalContainment(a, out.written(), err_out.written(), secret);
}

fn expectNoFile(io: std.Io, path: []const u8) !void {
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    return error.UnsafeHubPathCreatedFile;
}

// Finding 1: even a valid LFS response must not make an unsafe path reachable.
var traversal_requests: std.atomic.Value(u32) = .init(0);

fn traversalFixture(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
    const prefix = "/Org/Flash/resolve/" ++ sha ++ "/";
    if (!std.mem.startsWith(u8, target(head), prefix)) return null;
    _ = traversal_requests.fetchAdd(1, .monotonic);
    if (std.mem.eql(u8, method(head), "HEAD")) {
        fake.sendAll(conn, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n");
        return true;
    }
    var buf: [256]u8 = undefined;
    fake.sendAll(conn, std.fmt.bufPrint(&buf, "HTTP/1.1 206 Partial Content\r\nContent-Length: {d}\r\nContent-Range: bytes 0-{d}/{d}\r\nConnection: keep-alive\r\n\r\n", .{ fake.weights.len, fake.weights.len - 1, fake.weights.len }) catch return false);
    fake.sendAll(conn, fake.weights);
    return true;
}

test "security: EXLR8 LFS paths obey snapshotPathOk before filesystem or URL use" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var fake = FakeHub.open() catch return error.SkipZigTest;
    fake.route = traversalFixture;
    fake.start();
    defer fake.stopServer();
    const hub: Auth = .{ .endpoint = try fake.endpoint(a) };
    var client = @import("pull_http.zig").client(a, io);
    defer client.deinit();
    var digest: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&digest, fake.weights_sha_hex);

    const stamp = std.Io.Clock.awake.now(io).toNanoseconds();
    const sandbox = try std.fmt.allocPrint(a, ".tf-pull-credential-paths-{d}", .{stamp});
    defer std.Io.Dir.cwd().deleteTree(io, sandbox) catch {};
    const names = [_][]const u8{
        "../outside",                         "absolute",                           "a/../b",                      "..\\outside",
        ".tensorfold-save-pending",           "nested/.TensorFold-Original/graphs", "weights.tensorfold-rollback", ".ten\u{17f}orfold-save-pending",
        "weights.tensorfold-rollbac\u{212a}",
    };
    for (names, 0..) |name, i| {
        const case_root = try std.fmt.allocPrint(a, "{s}/case-{d}", .{ sandbox, i });
        const dir = try std.fs.path.join(a, &.{ case_root, "destination" });
        const absolute = try std.fmt.allocPrint(a, "/{s}/case-{d}/absolute-outside", .{ sandbox, i });
        const path = if (std.mem.eql(u8, name, "absolute")) absolute else name;
        const entry = single.Entry{ .path = path, .size = fake.weights.len, .sha256 = digest };
        const final = try std.fs.path.join(a, &.{ dir, path });
        traversal_requests.store(0, .monotonic);
        var out: std.Io.Writer.Allocating = .init(a);
        var err_out: std.Io.Writer.Allocating = .init(a);
        const result = exlr8_pull.fetchWhole(a, io, &client, &out.writer, &err_out.writer, hub, "Org/Flash", sha, dir, &.{entry});
        if (result) |_| {
            try expectNoFile(io, final);
            if (std.mem.eql(u8, name, "absolute")) try expectNoFile(io, absolute);
            try std.testing.expectEqual(@as(u32, 0), traversal_requests.load(.monotonic));
            return error.UnsafeExlr8PathAccepted;
        } else |err| {
            try std.testing.expectEqual(error.SnapshotPath, err);
        }
        try expectNoFile(io, final);
        if (std.mem.eql(u8, name, "../outside")) {
            try expectNoFile(io, try std.fs.path.join(a, &.{ case_root, "outside" }));
        }
        if (std.mem.eql(u8, name, "absolute")) try expectNoFile(io, absolute);
        try std.testing.expectEqual(@as(u32, 0), traversal_requests.load(.monotonic));
    }
}

const SpecialPathHub = struct {
    fake: FakeHub,
    matched_encoded: std.atomic.Value(u32) = .init(0),
    any_requests: std.atomic.Value(u32) = .init(0),
    const special_rel = "notes/my file#b%c.txt";
    const special_enc = "notes/my%20file%23b%25c.txt";
    const special_body = "encoded-path-ok";

    fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
        const self: *SpecialPathHub = @fieldParentPtr("fake", fake);
        _ = self.any_requests.fetchAdd(1, .monotonic);
        const req_target = target(head);
        const path = if (std.mem.indexOfScalar(u8, req_target, '?')) |q| req_target[0..q] else req_target;
        if (std.mem.eql(u8, path, "/api/models/Org/Flash/tree/" ++ sha)) {
            var buf: [512]u8 = undefined;
            const tree = std.fmt.bufPrint(&buf,
                \\[{{"type":"file","path":"config.json","size":{d},"oid":"{s}"}},
                \\{{"type":"file","path":"{s}","size":{d},"oid":"{s}"}}]
            , .{ fake.config.len, &fake.config_git_hex, special_rel, special_body.len, FakeHub.gitHex(special_body) }) catch return false;
            fake.respond(conn, tree);
            return true;
        }
        if (std.mem.eql(u8, req_target, "/Org/Flash/resolve/" ++ sha ++ "/" ++ special_enc)) {
            _ = self.matched_encoded.fetchAdd(1, .monotonic);
            fake.respond(conn, special_body);
            return true;
        }
        return null;
    }
};

test "security: resolve URLs percent-encode special path bytes and EXLR8 rejects malformed repo IDs" {
    var client_io: @import("pull_test_client.zig").Client = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    const io = client_io.io();

    var server: SpecialPathHub = .{ .fake = FakeHub.open() catch return error.SkipZigTest };
    server.fake.route = SpecialPathHub.route;
    server.fake.start();
    defer server.fake.stopServer();
    var env: Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", try server.fake.endpoint(a));

    const root = try std.fmt.allocPrint(a, ".tf-pull-bug7-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqualStrings("notes/my%20file%3Fa%23b%25c.txt", try single.encodeUrlPath(a, "notes/my file?a#b%c.txt"));
    try std.testing.expectEqual(@as(u8, 0), try pull.run(a, io, &out.writer, &err_out.writer, &env, root, "Org/Flash"));
    try std.testing.expectEqual(@as(u32, 1), server.matched_encoded.load(.monotonic));
    const landed = try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots", sha, SpecialPathHub.special_rel });
    try std.testing.expectEqualStrings(SpecialPathHub.special_body, try std.Io.Dir.cwd().readFileAlloc(io, landed, a, .limited(64)));

    server.any_requests.store(0, .monotonic);
    for ([_][]const u8{ "org/model/../../other", "no-slash", "org/model?x=1" }) |bad_repo| {
        var eout: std.Io.Writer.Allocating = .init(a);
        var eerr: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 2), try exlr8_pull.run(a, io, &eout.writer, &eerr.writer, &env, bad_repo, .{ .profile = "home", .node = .{}, .dir = root }));
    }
    try std.testing.expectEqual(@as(u32, 0), server.any_requests.load(.monotonic));
}
