//! `pull` against a fake hub on 127.0.0.1: downloads, retries, resume, shared pieces and the whole-file fallback.
const std = @import("std");
const Allocator = std.mem.Allocator;
const pull = @import("pull.zig");
const ranged = @import("pull_parts.zig");
const single = @import("pull_file.zig");
const exlr8_pull = @import("pull_exlr8.zig");
const TestClient = @import("pull_test_client.zig").Client;
pub const FakeHub = @import("pull_fake_hub.zig").FakeHub;
const exlr8 = @import("exlr8");

pub fn testEnv(a: Allocator, endpoint_url: []const u8) !std.process.Environ.Map {
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", endpoint_url);
    return env;
}

const Exlr8Hub = struct {
    fake: FakeHub,
    manifest: ?[]const u8,
    manifest_size: usize,
    manifest_oid: [40]u8,
    manifest_requests: std.atomic.Value(u32) = .init(0),
    bulk_requests: std.atomic.Value(u32) = .init(0),

    const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1";
    const prefix = "/Org/Flash/resolve/" ++ sha ++ "/";
    const manifest_path = "manifests/exlr8-manifest-bit262.json";

    fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
        const self: *Exlr8Hub = @fieldParentPtr("fake", fake);
        var fields = std.mem.tokenizeScalar(u8, head, ' ');
        _ = fields.next();
        const path = fields.next() orelse return false;
        if (std.mem.startsWith(u8, path, "/api/models/Org/Flash/tree/" ++ sha ++ "?")) {
            var manifest_buf: [192]u8 = undefined;
            const manifest_entry = if (self.manifest != null) std.fmt.bufPrint(&manifest_buf,
                \\,{{"type":"file","path":"{s}","size":{d},"oid":"{s}"}}
            , .{ manifest_path, self.manifest_size, self.manifest_oid }) catch return false else "";
            var tree_buf: [512]u8 = undefined;
            fake.respond(conn, std.fmt.bufPrint(&tree_buf,
                \\[
                \\  {{"type":"file","path":"weights.safetensors","size":{d},"lfs":{{"oid":"{s}"}}}}
                \\  {s}
                \\]
            , .{ fake.weights.len, fake.weights_sha_hex, manifest_entry }) catch return false);
            return true;
        }
        if (std.mem.eql(u8, path, prefix ++ manifest_path)) {
            _ = self.manifest_requests.fetchAdd(1, .monotonic);
            fake.respond(conn, self.manifest orelse return false);
            return true;
        }
        if (std.mem.startsWith(u8, path, prefix)) _ = self.bulk_requests.fetchAdd(1, .monotonic);
        return null; // The shared fake serves the whole-file HEAD and ranged GET.
    }
};

test "EXLR8 node pull checks the selected profile before any bulk file request" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    const io = client_io.io();
    const v2 = try std.fmt.allocPrint(a,
        \\{{"format":"exlr8-v2-manifest","name":"bit262","set_id":"{s}","layers":{{}}}}
    , .{std.fmt.bytesToHex(exlr8.node.setId(&.{}), .lower)});
    const cases = [_]struct {
        manifest: ?[]const u8,
        size: ?usize = null,
        wrong_oid: bool = false,
        diagnostic: ?[]const u8,
        manifest_requests: u32,
    }{
        .{ .manifest = "{\"format\":\"exlr8-v4-manifest\"}", .diagnostic = "requires exlr8-v2-manifest", .manifest_requests = 1 },
        .{ .manifest = "{\"format\":\"exlr8-v2-manifest\",\"name\":\"bit262\",\"layers\":[]}", .diagnostic = "BadExlr8Manifest", .manifest_requests = 1 },
        .{ .manifest = null, .diagnostic = "no " ++ Exlr8Hub.manifest_path, .manifest_requests = 0 },
        .{ .manifest = v2, .size = (64 << 20) + 1, .diagnostic = "manifest exceeds", .manifest_requests = 0 },
        .{ .manifest = v2, .wrong_oid = true, .diagnostic = "ShaMismatch", .manifest_requests = 2 },
        .{ .manifest = v2, .diagnostic = null, .manifest_requests = 1 },
    };
    for (cases, 0..) |case, i| {
        const body: []const u8 = case.manifest orelse "";
        const root = try std.fmt.allocPrint(a, ".tf-pull-exlr8-preflight-{d}-{d}", .{ std.Io.Clock.awake.now(io).toNanoseconds(), i });
        defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
        var server: Exlr8Hub = .{
            .fake = try FakeHub.open(),
            .manifest = case.manifest,
            .manifest_size = case.size orelse body.len,
            .manifest_oid = FakeHub.gitHex(if (case.wrong_oid) "" else body),
        };
        server.fake.route = Exlr8Hub.route;
        server.fake.start();
        defer server.fake.stopServer();
        const env = try testEnv(a, try server.fake.endpoint(a));
        var out: std.Io.Writer.Allocating = .init(a);
        var err_out: std.Io.Writer.Allocating = .init(a);
        const status = try exlr8_pull.run(a, io, &out.writer, &err_out.writer, &env, "Org/Flash", .{ .profile = "bit262", .node = .{}, .dir = root });

        if (case.diagnostic) |diagnostic| {
            try std.testing.expectEqual(@as(u32, 0), server.bulk_requests.load(.monotonic));
            try std.testing.expectEqual(@as(u8, 1), status);
            try std.testing.expect(std.mem.indexOf(u8, err_out.written(), diagnostic) != null);
            try std.testing.expectError(error.NotAnExlr8Node, exlr8.node.Record.read(io, a, root));
            const manifest = try std.fs.path.join(a, &.{ root, Exlr8Hub.manifest_path });
            try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, manifest, .{}));
        } else {
            try std.testing.expectEqualStrings("", err_out.written());
            try std.testing.expectEqual(@as(u8, 0), status);
            try std.testing.expectEqual(@as(u32, 2), server.bulk_requests.load(.monotonic));
            try std.testing.expectEqualSlices(u8, server.fake.weights, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ root, "weights.safetensors" }), a, .limited(1 << 20)));
            const record = try exlr8.node.Record.read(io, a, root);
            try std.testing.expectEqualStrings("bit262", record.profile);
            try std.testing.expectEqualStrings(Exlr8Hub.sha, record.revision);
            try std.testing.expectEqual(@as(u32, 2), record.whole_files);

            // A verified cached manifest and weights can be reused without another file request.
            try std.testing.expectEqual(@as(u8, 0), try exlr8_pull.run(a, io, &out.writer, &err_out.writer, &env, "Org/Flash", .{ .profile = "bit262", .node = .{}, .dir = root }));
            try std.testing.expectEqual(@as(u32, 2), server.bulk_requests.load(.monotonic));
        }
        try std.testing.expectEqual(case.manifest_requests, server.manifest_requests.load(.monotonic));
    }
}

test "pull downloads, verifies, retries a cut body, resumes and refuses a family Zig cannot serve" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake_hub = FakeHub.open() catch {
        return error.SkipZigTest;
    };
    fake_hub.start();
    defer fake_hub.stopServer();
    const root = try std.fmt.allocPrint(a, ".tf-pull-test-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    var env = try testEnv(a, try fake_hub.endpoint(a));
    try env.put("HF_TOKEN", "fixture-resume-token");
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try pull.run(a, io, &out.writer, &err_out.writer, &env, root, "Org/Flash"));
    const snapshot = try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1" });
    const config_link = try std.fs.path.join(a, &.{ snapshot, "config.json" });
    const weights_link = try std.fs.path.join(a, &.{ snapshot, "weights.safetensors" });
    const config_read = try std.Io.Dir.cwd().readFileAlloc(io, config_link, a, .limited(1 << 20));
    try std.testing.expectEqualStrings(FakeHub.config_body, config_read);
    const weights_read = try std.Io.Dir.cwd().readFileAlloc(io, weights_link, a, .limited(1 << 20));
    try std.testing.expectEqualSlices(u8, FakeHub.weights_body, weights_read);
    // A shard in a folder inside the model folder lands as a real subfolder in the snapshot, still a blob link.
    const nested_link = try std.fs.path.join(a, &.{ snapshot, "tensors/model-00001-of-00001.safetensors" });
    const nested_read = try std.Io.Dir.cwd().readFileAlloc(io, nested_link, a, .limited(1 << 20));
    try std.testing.expectEqualSlices(u8, FakeHub.nested_body, nested_read);
    try std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/blobs", fake_hub.nested_sha_hex }), .{});
    const ref = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/refs/main" }), a, .limited(64));
    try std.testing.expectEqualStrings("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1", std.mem.trim(u8, ref, " \r\n"));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "weights.safetensors") != null);
    try std.testing.expectEqual(@as(u32, 1), fake_hub.weight_requests.load(.monotonic));
    // The blob is named by the hub's bare-hex oid, and the body cut short once came down on the retry.
    try std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/blobs", fake_hub.weights_sha_hex }), .{});
    try std.testing.expectEqual(@as(u32, 2), fake_hub.flaky_requests.load(.monotonic));
    // Small files are blobs named by their git blob sha1, as huggingface_hub names them.
    try std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/blobs", &fake_hub.config_git_hex }), .{});
    try std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/blobs", &fake_hub.flaky_git_hex }), .{});
    try std.testing.expectEqualStrings(FakeHub.flaky_body, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ snapshot, "flaky.json" }), a, .limited(1 << 20)));

    // A second pull skips the verified blob and touches the weights endpoint no more.
    var out2: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try pull.run(a, io, &out2.writer, &err_out.writer, &env, root, "Org/Flash"));
    try std.testing.expectEqual(@as(u32, 1), fake_hub.weight_requests.load(.monotonic));
    try std.testing.expect(std.mem.indexOf(u8, out2.written(), "weights.safetensors: cached") != null);
    try std.testing.expect(std.mem.indexOf(u8, out2.written(), "tensors/model-00001-of-00001.safetensors: cached") != null);
    try std.testing.expect(std.mem.indexOf(u8, out2.written(), "flaky.json: cached") != null);
    try std.testing.expectEqual(@as(u32, 2), fake_hub.flaky_requests.load(.monotonic));

    // A partial blob resumes from its own length.
    const blob_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/blobs", fake_hub.weights_sha_hex });
    std.Io.Dir.cwd().deleteFile(io, blob_path) catch {};
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}.incomplete", .{blob_path}), .data = FakeHub.weights_body[0..2000] });
    var out3: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try pull.run(a, io, &out3.writer, &err_out.writer, &env, root, "Org/Flash"));
    try std.testing.expectEqual(@as(u64, 2000), fake_hub.range_starts.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 2), fake_hub.weight_requests.load(.monotonic));
    const resumed = try std.Io.Dir.cwd().readFileAlloc(io, weights_link, a, .limited(1 << 20));
    try std.testing.expectEqualSlices(u8, FakeHub.weights_body, resumed);

    // A stop before publishing leaves a complete staged blob. Only verified bytes can skip the GET.
    const partial = try std.fmt.allocPrint(a, "{s}.incomplete", .{blob_path});
    const corrupt = try a.dupe(u8, FakeHub.weights_body);
    corrupt[corrupt.len - 1] ^= 1;
    for ([_][]const u8{ FakeHub.weights_body, corrupt }, [_]u32{ 2, 3 }) |bytes, expected_gets| {
        try std.Io.Dir.cwd().deleteFile(io, blob_path);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = partial, .data = bytes });
        try std.testing.expectEqual(@as(u8, 0), try pull.run(a, io, &out3.writer, &err_out.writer, &env, root, "Org/Flash"));
        try std.testing.expectEqual(expected_gets, fake_hub.weight_requests.load(.monotonic));
        try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, partial, .{}));
        try std.testing.expectEqualSlices(u8, FakeHub.weights_body, try std.Io.Dir.cwd().readFileAlloc(io, weights_link, a, .limited(1 << 20)));
    }

    // A family Zig cannot serve is refused with the 0.6 line, after the config check only.
    var refused_out: std.Io.Writer.Allocating = .init(a);
    var refused_err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try pull.run(a, io, &refused_out.writer, &refused_err.writer, &env, root, "Org/Draft"));
    try std.testing.expect(std.mem.indexOf(u8, refused_err.written(), "model_type gemma3n") != null);
    try std.testing.expect(std.mem.indexOf(u8, refused_err.written(), "tensorfold@0.6") != null);

    // A DFlash2 drafter repo comes down for serve --drafter although no family serves its model_type.
    var drafter_out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try pull.run(a, io, &drafter_out.writer, &err_out.writer, &env, root, "Org/DFlash"));
    try std.testing.expect(std.mem.indexOf(u8, drafter_out.written(), "DFlash2 drafter (qwen3)") != null);
    try std.testing.expectEqualStrings(FakeHub.drafter_config, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ root, "models--Org--DFlash/snapshots/ddddddddddddddddddddddddddddddddddddddd4/config.json" }), a, .limited(1 << 20)));

    // CLI classification accepts a Transcribe-shaped DFlash2 config; it is not a runtime-support receipt.
    var transcribe_out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try pull.run(a, io, &transcribe_out.writer, &err_out.writer, &env, root, "Org/TranscribeDraft"));
    try std.testing.expect(std.mem.indexOf(u8, transcribe_out.written(), "DFlash2 drafter (nemotron_parse)") != null);
    try std.testing.expectEqualStrings(FakeHub.transcribe_drafter_config, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ root, "models--Org--TranscribeDraft/snapshots", FakeHub.transcribe_drafter_sha, "config.json" }), a, .limited(1 << 20)));

    const before_lilicorr = fake_hub.weight_requests.load(.monotonic);
    var lilicorr_out: std.Io.Writer.Allocating = .init(a);
    var lilicorr_err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try pull.run(a, io, &lilicorr_out.writer, &lilicorr_err.writer, &env, root, "Org/LiLiCorr"));
    try std.testing.expect(std.mem.indexOf(u8, lilicorr_err.written(), "no LiLiCorr drafter backend") != null);
    try std.testing.expect(std.mem.indexOf(u8, lilicorr_err.written(), "refusing before download") != null);
    try std.testing.expect(std.mem.indexOf(u8, lilicorr_out.written(), "DFlash2 drafter") == null);
    try std.testing.expectEqual(before_lilicorr, fake_hub.weight_requests.load(.monotonic));
    const lilicorr_config_path = try std.fs.path.join(a, &.{ root, "models--Org--LiLiCorr/snapshots", FakeHub.lilicorr_sha, "config.json" });
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().readFileAlloc(io, lilicorr_config_path, a, .limited(1 << 20)));

    // A bad repo id is usage.
    var bad_err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 2), try pull.run(a, io, &out.writer, &bad_err.writer, &env, root, "no-slash"));
}

test "large files come down as shared pieces, and whole files when the hub ignores ranges" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake_hub = FakeHub.open() catch return error.SkipZigTest;
    fake_hub.start();
    defer fake_hub.stopServer();
    const root = try std.fmt.allocPrint(a, ".tf-pull-pieces-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    const env = try testEnv(a, try fake_hub.endpoint(a));
    const small: pull.Sizes = .{ .threshold = 4096, .piece = 1250 };

    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try pull.runWith(a, io, &out.writer, &err_out.writer, &env, root, "Org/Flash", small));
    try std.testing.expectEqual(@as(u32, 4), fake_hub.weight_requests.load(.monotonic));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "weights.safetensors: 0.00 MiB in 4 pieces") != null);
    const flash = try std.fs.path.join(a, &.{ root, "models--Org--Flash" });
    try std.testing.expectEqualSlices(u8, FakeHub.weights_body, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ flash, "snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/weights.safetensors" }), a, .limited(1 << 20)));
    const blob = try std.fs.path.join(a, &.{ flash, "blobs", fake_hub.weights_sha_hex });
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, try std.fmt.allocPrint(a, "{s}.ranges.part0", .{blob}), .{}));

    // A repo whose weights ignore ranges: the pieces give way to one stream, and no piece file is left behind.
    var out2: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try pull.runWith(a, io, &out2.writer, &err_out.writer, &env, root, "Org/Whole", small));
    const whole = try std.fs.path.join(a, &.{ root, "models--Org--Whole" });
    try std.testing.expectEqualSlices(u8, FakeHub.weights_body, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ whole, "snapshots/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2/weights.safetensors" }), a, .limited(1 << 20)));
    const whole_blob = try std.fs.path.join(a, &.{ whole, "blobs", fake_hub.weights_sha_hex });
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, try std.fmt.allocPrint(a, "{s}.ranges", .{whole_blob}), .{}));
}

test "shared pieces fill every byte across files, restart only unmarked pieces and refuse a server without ranges" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake_hub = FakeHub.open() catch return error.SkipZigTest;
    fake_hub.start();
    defer fake_hub.stopServer();
    const root = try std.fmt.allocPrint(a, ".tf-pull-ranges-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    try std.Io.Dir.cwd().createDirPath(io, root);
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    const url = try std.fmt.allocPrint(a, "{s}{s}", .{ try fake_hub.endpoint(a), FakeHub.weights_path });
    const size = FakeHub.weights_body.len;
    const files = [_]ranged.File{
        .{ .url = url, .path = try std.fs.path.join(a, &.{ root, "first.ranges" }), .size = size },
        .{ .url = url, .path = try std.fs.path.join(a, &.{ root, "second.ranges" }), .size = size },
    };

    try ranged.fetch(a, io, &files, 1250, .{}, null);
    try std.testing.expectEqual(@as(u32, 8), fake_hub.weight_requests.load(.monotonic));
    for (files) |f| try std.testing.expectEqualSlices(u8, FakeHub.weights_body, try std.Io.Dir.cwd().readFileAlloc(io, f.path, a, .limited(1 << 20)));

    // Pieces 0 and 2 already marked done: only 1 and 3 are fetched again.
    const first = files[0];
    try std.Io.Dir.cwd().deleteFile(io, first.path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = first.path, .data = FakeHub.weights_body });
    for ([_]u32{ 0, 2 }) |i| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}.part{d}", .{ first.path, i }), .data = "" });
    try ranged.fetch(a, io, &.{first}, 1250, .{}, null);
    try std.testing.expectEqual(@as(u32, 10), fake_hub.weight_requests.load(.monotonic));
    try std.testing.expectEqualSlices(u8, &(try ranged.digest(a, io, first.path, size)), &(try hexBytes(fake_hub.weights_sha_hex)));

    // A server that answers a range with the whole file (the config endpoint here) is refused for pieces.
    const config_url = try std.fmt.allocPrint(a, "{s}{s}", .{ try fake_hub.endpoint(a), FakeHub.config_path });
    try std.testing.expectError(error.RangeUnsupported, ranged.fetch(a, io, &.{.{ .url = config_url, .path = try std.fs.path.join(a, &.{ root, "config.ranges" }), .size = FakeHub.config_body.len }}, 50, .{}, null));
}

fn hexBytes(text: []const u8) ![32]u8 {
    var out: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&out, text);
    return out;
}

test "an EXLR8 node's whole files land in a relative directory, small files and LFS pieces alike" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake_hub = FakeHub.open() catch return error.SkipZigTest;
    fake_hub.start();
    defer fake_hub.stopServer();
    const dir = try std.fmt.allocPrint(a, ".tf-pull-exlr8-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};
    var sha256: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&sha256, fake_hub.weights_sha_hex);
    var git_sha1: [20]u8 = undefined;
    _ = try std.fmt.hexToBytes(&git_sha1, &fake_hub.config_git_hex);
    const whole = [_]single.Entry{
        .{ .path = "config.json", .size = FakeHub.config_body.len, .git_sha1 = git_sha1 },
        .{ .path = "weights.safetensors", .size = FakeHub.weights_body.len, .sha256 = sha256 },
    };
    var client = @import("pull_http.zig").client(a, io);
    defer client.deinit();
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u32, 2), try exlr8_pull.fetchWhole(a, io, &client, &out.writer, &err_out.writer, .{ .endpoint = try fake_hub.endpoint(a) }, "Org/Flash", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1", dir, &whole));
    const cwd = std.Io.Dir.cwd();
    try std.testing.expectEqualStrings(FakeHub.config_body, try cwd.readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(1 << 20)));
    try std.testing.expectEqualSlices(u8, FakeHub.weights_body, try cwd.readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "weights.safetensors" }), a, .limited(1 << 20)));
}

test "security: a hub response cannot write beyond the manifest file size" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    const io = client_io.io();
    var fake = try FakeHub.open();
    fake.start();
    defer fake.stopServer();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const url = try std.fmt.allocPrint(a, "{s}{s}", .{ try fake.endpoint(a), FakeHub.weights_path });
    var client = @import("pull_http.zig").client(a, io);
    defer client.deinit();
    var out: std.Io.Writer.Allocating = .init(a);
    const overflow_entry: single.Entry = .{
        .path = "overflow.bin",
        .size = 8,
        .git_sha1 = @splat(0xaa),
    };
    try std.testing.expectError(error.SizeMismatch, single.downloadRetrying(a, io, &client, .{}, &out.writer, url, dir, overflow_entry));
    const partial = try std.fmt.allocPrint(a, "{s}.incomplete", .{try std.fs.path.join(a, &.{ dir, try single.blobName(a, overflow_entry) })});
    const written = single.fileStat(io, partial) catch |err| switch (err) {
        error.FileNotFound => 0,
        else => return err,
    };
    try std.testing.expect(written <= 8);
}

test "security: a shard in a folder inside the model folder lands inside the snapshot" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake_hub = FakeHub.open() catch return error.SkipZigTest;
    fake_hub.start();
    defer fake_hub.stopServer();
    const root = try std.fmt.allocPrint(a, ".tf-pull-nested-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    const env = try testEnv(a, try fake_hub.endpoint(a));
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try pull.run(a, io, &out.writer, &err_out.writer, &env, root, "Org/Flash"));
    const snapshot = try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1" });
    // NVIDIA's own export puts every shard in `tensors/`; the snapshot keeps that folder and still links the blob.
    const link = try std.fs.path.join(a, &.{ snapshot, "tensors/model-00001-of-00001.safetensors" });
    const body = try std.Io.Dir.cwd().readFileAlloc(io, link, a, .limited(1 << 20));
    try std.testing.expectEqualSlices(u8, FakeHub.nested_body, body);
    try std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/blobs", fake_hub.nested_sha_hex }), .{});
}

test "security: a hub tree path TensorFold reserves is refused, naming the path and why" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena_state = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = client_io.io();
    var fake_hub = FakeHub.open() catch return error.SkipZigTest;
    fake_hub.start();
    defer fake_hub.stopServer();
    const root = try std.fmt.allocPrint(a, ".tf-pull-reserved-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    const env = try testEnv(a, try fake_hub.endpoint(a));
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);

    try std.testing.expectEqual(@as(u8, 1), try pull.run(a, io, &out.writer, &err_out.writer, &env, root, "Org/Reserved"));
    const text = err_out.written();
    try std.testing.expect(std.mem.indexOf(u8, text, ".tensorfold-save-pending") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "refusing") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "reserves") != null);
    // the planted name is not linked into the snapshot
    const planted = try std.fs.path.join(a, &.{ root, "models--Org--Reserved/snapshots/eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee5/.tensorfold-save-pending" });
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, planted, .{}));

    var out_u: std.Io.Writer.Allocating = .init(a);
    var err_u: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try pull.run(a, io, &out_u.writer, &err_u.writer, &env, root, "Org/ReservedUnicode"));
    try std.testing.expect(std.mem.indexOf(u8, err_u.written(), "reserves") != null);

    var out_a: std.Io.Writer.Allocating = .init(a);
    var err_a: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try pull.run(a, io, &out_a.writer, &err_a.writer, &env, root, "Org/AliasConfig"));
    try std.testing.expect(std.mem.indexOf(u8, err_a.written(), "unsafe file path") != null);
}

test "pull refuses cache mutation while rm holds the cache directory" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    const io = client_io.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const env = try testEnv(a, "http://127.0.0.1:1");
    const lease = try @import("sys").folder_lock.hold(a, root, true);
    defer lease.release();
    var out: std.Io.Writer.Allocating = .init(a);
    var err: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try pull.run(a, io, &out.writer, &err.writer, &env, root, "Org/Flash"));
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "cache") != null);
    try std.testing.expect(std.mem.indexOf(u8, err.written(), "Busy") != null);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash" }), .{}));
}

const ParamsHub = struct {
    fake: FakeHub,
    params_body: []const u8,
    params_oid: [40]u8,
    tekken_body: []const u8 = "{}",
    tekken_oid: [40]u8,
    bulk_requests: std.atomic.Value(u32) = .init(0),

    const sha = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2";
    const prefix = "/Org/NemoParams/resolve/" ++ sha ++ "/";

    fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
        const self: *ParamsHub = @fieldParentPtr("fake", fake);
        var fields = std.mem.tokenizeScalar(u8, head, ' ');
        _ = fields.next();
        const path = fields.next() orelse return false;
        if (std.mem.eql(u8, path, "/api/models/Org/NemoParams/revision/main")) {
            fake.respond(conn, "{\"sha\":\"" ++ sha ++ "\"}");
            return true;
        }
        if (std.mem.startsWith(u8, path, "/api/models/Org/NemoParams/tree/" ++ sha ++ "?")) {
            var buf: [1024]u8 = undefined;
            fake.respond(conn, std.fmt.bufPrint(&buf,
                \\[
                \\  {{"type":"file","path":"params.json","size":{d},"oid":"{s}"}},
                \\  {{"type":"file","path":"tekken.json","size":{d},"oid":"{s}"}},
                \\  {{"type":"file","path":"consolidated-00001.safetensors","size":{d},"lfs":{{"oid":"{s}"}}}}
                \\]
            , .{
                self.params_body.len, self.params_oid,
                self.tekken_body.len, self.tekken_oid,
                fake.weights.len,     fake.weights_sha_hex,
            }) catch return false);
            return true;
        }
        if (std.mem.eql(u8, path, prefix ++ "params.json")) {
            fake.respond(conn, self.params_body);
            return true;
        }
        if (std.mem.eql(u8, path, prefix ++ "tekken.json")) {
            fake.respond(conn, self.tekken_body);
            return true;
        }
        if (std.mem.startsWith(u8, path, prefix)) {
            _ = self.bulk_requests.fetchAdd(1, .monotonic);
            fake.respond(conn, fake.weights);
            return true;
        }
        return null;
    }
};

test "pull admits raw Mistral 5 params.json checkpoints without config.json and refuses non-Mistral params.json" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    const io = client_io.io();

    const hub = @import("hub.zig");
    const m5_params = "{\"dim\":4096,\"hybrid_layer_pattern\":\"M-M*E\",\"gdp\":{\"n_qk_heads\":32}}";
    const has_m5 = hub.family("mistral_large5") != null;
    const cases = [_]struct { body: []const u8, conv: bool = false, ok: bool, expect_err: ?[]const u8 }{
        .{ .body = m5_params, .ok = has_m5, .expect_err = if (has_m5) null else "model_type mistral_large5" },
        .{ .body = m5_params, .conv = true, .ok = true, .expect_err = null },
        .{ .body = "{\"dim\":4096}", .ok = false, .expect_err = "not a supported Mistral 5" },
        .{ .body = "not-json", .ok = false, .expect_err = "params.json must be a JSON object" },
    };
    for (cases, 0..) |case, i| {
        const root = try std.fmt.allocPrint(a, ".tf-pull-params-{d}-{d}", .{ std.Io.Clock.awake.now(io).toNanoseconds(), i });
        defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
        var server: ParamsHub = .{
            .fake = FakeHub.open() catch return error.SkipZigTest,
            .params_body = case.body,
            .params_oid = FakeHub.gitHex(case.body),
            .tekken_oid = FakeHub.gitHex("{}"),
        };
        server.fake.route = ParamsHub.route;
        server.fake.start();
        defer server.fake.stopServer();
        const env = try testEnv(a, try server.fake.endpoint(a));
        var out: std.Io.Writer.Allocating = .init(a);
        var err_out: std.Io.Writer.Allocating = .init(a);
        const rc = if (case.conv)
            try pull.runForConversion(a, io, &out.writer, &err_out.writer, &env, root, "Org/NemoParams")
        else
            try pull.run(a, io, &out.writer, &err_out.writer, &env, root, "Org/NemoParams");
        if (case.ok) {
            try std.testing.expectEqual(@as(u8, 0), rc);
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "mistral_large5") != null);
            const snap_params = try std.fs.path.join(a, &.{ root, "models--Org--NemoParams/snapshots/" ++ ParamsHub.sha ++ "/params.json" });
            try std.Io.Dir.cwd().access(io, snap_params, .{});
        } else {
            try std.testing.expectEqual(@as(u8, 1), rc);
            try std.testing.expect(std.mem.indexOf(u8, err_out.written(), case.expect_err.?) != null);
            try std.testing.expectEqual(@as(u32, 0), server.bulk_requests.load(.monotonic));
        }
    }
}
