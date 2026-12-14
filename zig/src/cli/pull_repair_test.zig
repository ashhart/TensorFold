//! Published snapshots lose completion evidence when a same-revision repair fails.
const std = @import("std");
const pull = @import("pull.zig");
const FakeHub = @import("pull_test.zig").FakeHub;
const TestClient = @import("pull_test_client.zig").Client;

fn refuseWeight(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
    if (!std.mem.startsWith(u8, head, "GET ") or std.mem.indexOf(u8, head, FakeHub.weights_path) == null) return null;
    fake.sendAll(conn, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    return false;
}

test "pull revokes completion before a failed repair of a published snapshot" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake = FakeHub.open() catch return error.SkipZigTest;
    fake.start();
    defer fake.stopServer();
    const root = try std.fmt.allocPrint(a, ".tf-pull-repair-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", try fake.endpoint(a));
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const sizes: pull.Sizes = .{ .threshold = 1 << 20 };
    const spec = "Org/Flash";
    try std.testing.expectEqual(@as(u8, 0), try pull.runWith(a, io, &out.writer, &err.writer, &env, root, spec, sizes));

    const repo = try std.fs.path.join(a, &.{ root, "models--Org--Flash" });
    const ref_path = try std.fs.path.join(a, &.{ repo, "refs/main" });
    const snapshot = try std.fs.path.join(a, &.{ repo, "snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1" });
    try std.Io.Dir.cwd().deleteFile(io, try std.fs.path.join(a, &.{ repo, "blobs", fake.weights_sha_hex }));
    fake.route = refuseWeight;
    try std.testing.expectEqual(@as(u8, 1), try pull.runWith(a, io, &out.writer, &err.writer, &env, root, spec, sizes));
    try std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ snapshot, "config.json" }), .{});
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, ref_path, .{}));

    fake.route = null;
    try std.testing.expectEqual(@as(u8, 0), try pull.runWith(a, io, &out.writer, &err.writer, &env, root, spec, sizes));
    const ref = try std.Io.Dir.cwd().readFileAlloc(io, ref_path, a, .limited(64));
    try std.testing.expectEqualStrings("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1", ref);
}

test "pull leaves a published snapshot untouched when its ref cannot be read" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake = FakeHub.open() catch return error.SkipZigTest;
    fake.start();
    defer fake.stopServer();
    const root = try std.fmt.allocPrint(a, ".tf-pull-ref-read-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", try fake.endpoint(a));
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const sizes: pull.Sizes = .{ .threshold = 1 << 20 };
    try std.testing.expectEqual(@as(u8, 0), try pull.runWith(a, io, &out.writer, &err.writer, &env, root, "Org/Flash", sizes));

    const repo = try std.fs.path.join(a, &.{ root, "models--Org--Flash" });
    const ref_path = try std.fs.path.join(a, &.{ repo, "refs/main" });
    const snapshot = try std.fs.path.join(a, &.{ repo, "snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1" });
    const blob = try std.fs.path.join(a, &.{ repo, "blobs", fake.weights_sha_hex });
    try std.Io.Dir.cwd().deleteFile(io, blob);
    try std.Io.Dir.cwd().deleteFile(io, ref_path);
    try std.Io.Dir.cwd().createDirPath(io, ref_path);
    fake.route = refuseWeight;
    try std.testing.expectError(error.IsDir, pull.runWith(a, io, &out.writer, &err.writer, &env, root, "Org/Flash", sizes));
    try std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ snapshot, "config.json" }), .{});
    try std.Io.Dir.cwd().access(io, ref_path, .{});
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, blob, .{}));
}

test "pull reads the ref before creating absent blob or snapshot directories" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake = FakeHub.open() catch return error.SkipZigTest;
    fake.start();
    defer fake.stopServer();
    const root = try std.fmt.allocPrint(a, ".tf-pull-ref-directories-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", try fake.endpoint(a));
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const sizes: pull.Sizes = .{ .threshold = 1 << 20 };
    try std.testing.expectEqual(@as(u8, 0), try pull.runWith(a, io, &out.writer, &err.writer, &env, root, "Org/Flash", sizes));

    const repo = try std.fs.path.join(a, &.{ root, "models--Org--Flash" });
    const blobs = try std.fs.path.join(a, &.{ repo, "blobs" });
    const snapshots = try std.fs.path.join(a, &.{ repo, "snapshots" });
    const ref_path = try std.fs.path.join(a, &.{ repo, "refs/main" });
    try std.Io.Dir.cwd().deleteTree(io, blobs);
    try std.Io.Dir.cwd().deleteTree(io, snapshots);
    try std.Io.Dir.cwd().deleteFile(io, ref_path);
    try std.Io.Dir.cwd().createDirPath(io, ref_path);
    try std.testing.expectError(error.IsDir, pull.runWith(a, io, &out.writer, &err.writer, &env, root, "Org/Flash", sizes));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, blobs, .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, snapshots, .{}));
}

test "pull succeeds through symlinked cache root and parent directories" {
    if (comptime @import("builtin").os.tag == .windows) return;
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake = FakeHub.open() catch return error.SkipZigTest;
    fake.start();
    defer fake.stopServer();

    const base = try std.fmt.allocPrint(a, ".tf-pull-symlink-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, base) catch {};
    const real_hub = try std.fs.path.join(a, &.{ base, "real_hub" });
    const link_hub = try std.fs.path.join(a, &.{ base, "link_hub" });
    try std.Io.Dir.cwd().createDirPath(io, real_hub);
    try std.Io.Dir.cwd().symLink(io, "real_hub", link_hub, .{ .is_directory = true });

    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", try fake.endpoint(a));
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const sizes: pull.Sizes = .{ .threshold = 1 << 20 };
    try std.testing.expectEqual(@as(u8, 0), try pull.runWith(a, io, &out.writer, &err.writer, &env, link_hub, "Org/Flash", sizes));
    try std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ real_hub, "models--Org--Flash/snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/config.json" }), .{});

    const real_parent = try std.fs.path.join(a, &.{ base, "real_parent" });
    const link_parent = try std.fs.path.join(a, &.{ base, "link_parent" });
    try std.Io.Dir.cwd().createDirPath(io, real_parent);
    try std.Io.Dir.cwd().symLink(io, "real_parent", link_parent, .{ .is_directory = true });
    const nested_hub = try std.fs.path.join(a, &.{ link_parent, "huggingface/hub" });
    try std.testing.expectEqual(@as(u8, 0), try pull.runWith(a, io, &out.writer, &err.writer, &env, nested_hub, "Org/Flash", sizes));
    try std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ real_parent, "huggingface/hub/models--Org--Flash/snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/config.json" }), .{});
}

test "pull reports a blocked cache root with credential redaction instead of throwing NotDir" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();

    const base = try std.fmt.allocPrint(a, ".tf-pull-blocked-root-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, base) catch {};
    try std.Io.Dir.cwd().createDirPath(io, base);
    const secret = "hf_secret_dir_token_12345";
    const file_root = try std.fs.path.join(a, &.{ base, secret });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file_root, .data = "not a directory" });

    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_TOKEN", secret);
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const sizes: pull.Sizes = .{ .threshold = 1 << 20 };
    try std.testing.expectEqual(@as(u8, 1), try pull.runWith(a, io, &out.writer, &err.writer, &env, file_root, "Org/Flash", sizes));
    const msg = err.written();
    try std.testing.expect(std.mem.indexOf(u8, msg, "NotDir") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "[withheld]") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, secret) == null);

    if (comptime @import("builtin").os.tag != .windows) {
        const dangling = try std.fs.path.join(a, &.{ base, "dangling_root" });
        try std.Io.Dir.cwd().symLink(io, "missing_target", dangling, .{ .is_directory = true });
        var err2: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 1), try pull.runWith(a, io, &out.writer, &err2.writer, &env, dangling, "Org/Flash", sizes));
        try std.testing.expect(std.mem.indexOf(u8, err2.written(), "NotDir") != null);
    }
}

test "pull publishes verified members through a redirected snapshots directory" {
    if (comptime @import("builtin").os.tag == .windows) return;
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    const io = client_io.io();
    var fake = FakeHub.open() catch return error.SkipZigTest;
    fake.start();
    defer fake.stopServer();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.createDirPath(io, "hub/models--Org--Flash");
    try tmp.dir.createDirPath(io, "elsewhere/members");
    const redirected = try std.fs.path.join(a, &.{ base, "elsewhere/members" });
    try tmp.dir.symLink(io, redirected, "hub/models--Org--Flash/snapshots", .{ .is_directory = true });
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", try fake.endpoint(a));
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const root = try std.fs.path.join(a, &.{ base, "hub" });
    try std.testing.expectEqual(@as(u8, 0), try pull.runWith(a, io, &out.writer, &err.writer, &env, root, "Org/Flash", .{ .threshold = 1 << 20 }));
    const snapshot = try std.fs.path.join(a, &.{ redirected, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1" });
    for ([_][]const u8{ "config.json", "weights.safetensors", "tensors/model-00001-of-00001.safetensors" }, [_][]const u8{ fake.config, fake.weights, fake.nested }) |path, expected| {
        const read = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ snapshot, path }), a, .limited(1 << 20));
        try std.testing.expectEqualSlices(u8, expected, read);
    }
}

test "pull reports a blocked repo directory cleanly instead of throwing NotDir" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake = FakeHub.open() catch return error.SkipZigTest;
    fake.start();
    defer fake.stopServer();

    const root = try std.fmt.allocPrint(a, ".tf-pull-blocked-repo-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    const repo = try std.fs.path.join(a, &.{ root, "models--Org--Flash" });
    try std.Io.Dir.cwd().createDirPath(io, repo);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ repo, "blobs" }), .data = "not a directory" });

    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", try fake.endpoint(a));
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    const sizes: pull.Sizes = .{ .threshold = 1 << 20 };
    try std.testing.expectEqual(@as(u8, 1), try pull.runWith(a, io, &out.writer, &err.writer, &env, root, "Org/Flash", sizes));
    const msg = err.written();
    try std.testing.expect(std.mem.indexOf(u8, msg, "NotDir") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "model cache folder") != null);
}
