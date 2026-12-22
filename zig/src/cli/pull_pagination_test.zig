//! Regression tests for >1000-file RFC 8288 Link pagination, 64-page cap, 429 vs 401/403 probes, and GGUF sizing.
const std = @import("std");
const pull = @import("pull.zig");
const tree = @import("pull_tree.zig");
const fit_source = @import("fit_source.zig");
const Auth = @import("pull_auth.zig").Auth;
const route = @import("pull_route.zig");
const FakeHub = @import("pull_fake_hub.zig").FakeHub;
const TestClient = @import("pull_test_client.zig").Client;
const Entry = @import("pull_file.zig").Entry;
const t = std.testing;

test "pull tree: RFC 8288 Link parser handles multi-link, commas inside URIs, and quoted rel tokens" {
    try t.expectEqualStrings(
        "/api/models/Org/Big/tree/sha?cursor=2",
        tree.parseNextLinkValue("</api/models/Org/Big/tree/sha?cursor=2>; rel=\"next\"").?,
    );
    try t.expectEqualStrings(
        "https://hub.example/tree?a=1,2&cursor=3",
        tree.parseNextLinkValue(
            "<https://hub.example/tree?cursor=1>; rel=\"prev\", " ++
                "<https://hub.example/tree?a=1,2&cursor=3>; title=\"a,b\"; rel=\"collection NEXT\"",
        ).?,
    );
    try t.expectEqualStrings(
        "/next-unquoted",
        tree.parseNextLinkValue("</prev>; rel=prev, </next-unquoted>; rel=next").?,
    );
    try t.expect(tree.parseNextLinkValue("</only-prev>; rel=\"prev\"") == null);
    try t.expect(tree.parseNextLinkValue("</nextish>; rel=\"next-page\"") == null);
}

test "pull tree: listTree follows RFC 8288 Link rel=next across >1000 files without truncation" {
    const PagedHub = struct {
        fake: FakeHub,
        pages_served: std.atomic.Value(u32) = .init(0),

        const sha = "1111111111111111111111111111111111111111";

        fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
            const self: *@This() = @fieldParentPtr("fake", fake);
            const line_end = std.mem.indexOf(u8, head, "\r\n") orelse return false;
            var parts = std.mem.tokenizeScalar(u8, head[0..line_end], ' ');
            _ = parts.next();
            const raw = parts.next() orelse return false;
            if (!std.mem.startsWith(u8, raw, "/api/models/Org/Huge/tree/" ++ sha)) return null;
            _ = self.pages_served.fetchAdd(1, .monotonic);
            const page: usize = if (std.mem.indexOf(u8, raw, "page=2") != null)
                2
            else if (std.mem.indexOf(u8, raw, "page=3") != null)
                3
            else
                1;
            const start: usize = switch (page) {
                1 => 0,
                2 => 400,
                else => 800,
            };
            const stop: usize = switch (page) {
                1 => 400,
                2 => 800,
                else => 1050,
            };
            var body: std.Io.Writer.Allocating = .init(fake.allocator);
            defer body.deinit();
            body.writer.writeByte('[') catch return false;
            for (start..stop) |idx| {
                if (idx > start) body.writer.writeByte(',') catch return false;
                body.writer.print(
                    "{{\"type\":\"file\",\"path\":\"shards/f-{d:0>4}.bin\",\"size\":16,\"oid\":\"1111111111111111111111111111111111111111\"}}",
                    .{idx},
                ) catch return false;
            }
            body.writer.writeByte(']') catch return false;
            var hdr_buf: [512]u8 = undefined;
            const hdr = if (page < 3)
                std.fmt.bufPrint(
                    &hdr_buf,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" ++
                        "Link: </api/models/Org/Huge/tree/" ++ sha ++ "?recursive=true&page={d}>; rel=\"next\"\r\n" ++
                        "Content-Length: {d}\r\nConnection: keep-alive\r\n\r\n",
                    .{ page + 1, body.written().len },
                ) catch return false
            else
                std.fmt.bufPrint(
                    &hdr_buf,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" ++
                        "Content-Length: {d}\r\nConnection: keep-alive\r\n\r\n",
                    .{body.written().len},
                ) catch return false;
            fake.sendAll(conn, hdr);
            fake.sendAll(conn, body.written());
            return true;
        }
    };

    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    var srv: PagedHub = .{ .fake = FakeHub.open() catch return error.SkipZigTest };
    srv.fake.route = PagedHub.route;
    srv.fake.start();
    defer srv.fake.stopServer();

    var client = @import("pull_http.zig").client(a, client_io.io());
    defer client.deinit();
    route.reset(client_io.io());
    try route.configure(a, null);
    const auth: Auth = .{ .endpoint = try srv.fake.endpoint(a) };
    const entries = try pull.listTree(a, &client, auth, "Org/Huge", PagedHub.sha);
    try t.expectEqual(@as(usize, 1050), entries.len);
    try t.expectEqual(@as(u32, 3), srv.pages_served.load(.monotonic));
    try t.expectEqualStrings("shards/f-0000.bin", entries[0].path);
    try t.expectEqualStrings("shards/f-1049.bin", entries[1049].path);
}

test "pull tree: 64-page ceiling fails closed with TreeTruncated and rejects cross-origin next links" {
    const CapHub = struct {
        fake: FakeHub,
        pages: std.atomic.Value(u32) = .init(0),

        const sha_cap = "2222222222222222222222222222222222222222";
        const sha_xorg = "3333333333333333333333333333333333333333";

        fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
            const self: *@This() = @fieldParentPtr("fake", fake);
            const line_end = std.mem.indexOf(u8, head, "\r\n") orelse return false;
            var parts = std.mem.tokenizeScalar(u8, head[0..line_end], ' ');
            _ = parts.next();
            const raw = parts.next() orelse return false;
            if (std.mem.startsWith(u8, raw, "/api/models/Org/EndLess/tree/" ++ sha_cap)) {
                const n = self.pages.fetchAdd(1, .monotonic) + 1;
                var body_buf: [256]u8 = undefined;
                const body = std.fmt.bufPrint(
                    &body_buf,
                    "[{{\"type\":\"file\",\"path\":\"p/f-{d}.bin\",\"size\":4,\"oid\":\"1111111111111111111111111111111111111111\"}}]",
                    .{n},
                ) catch return false;
                var hdr_buf: [512]u8 = undefined;
                const hdr = std.fmt.bufPrint(
                    &hdr_buf,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" ++
                        "Link: </api/models/Org/EndLess/tree/" ++ sha_cap ++ "?p={d}>; rel=\"next\"\r\n" ++
                        "Content-Length: {d}\r\nConnection: keep-alive\r\n\r\n",
                    .{ n + 1, body.len },
                ) catch return false;
                fake.sendAll(conn, hdr);
                fake.sendAll(conn, body);
                return true;
            }
            if (std.mem.startsWith(u8, raw, "/api/models/Org/Cross/tree/" ++ sha_xorg)) {
                const body = "[{\"type\":\"file\",\"path\":\"config.json\",\"size\":2,\"oid\":\"1111111111111111111111111111111111111111\"}]";
                var hdr_buf: [512]u8 = undefined;
                const hdr = std.fmt.bufPrint(
                    &hdr_buf,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" ++
                        "Link: <https://evil.example/tree?p=2>; rel=\"next\"\r\n" ++
                        "Content-Length: {d}\r\nConnection: keep-alive\r\n\r\n",
                    .{body.len},
                ) catch return false;
                fake.sendAll(conn, hdr);
                fake.sendAll(conn, body);
                return true;
            }
            return null;
        }
    };

    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    var srv: CapHub = .{ .fake = FakeHub.open() catch return error.SkipZigTest };
    srv.fake.route = CapHub.route;
    srv.fake.start();
    defer srv.fake.stopServer();

    var client = @import("pull_http.zig").client(a, client_io.io());
    defer client.deinit();
    route.reset(client_io.io());
    try route.configure(a, null);
    const auth: Auth = .{ .endpoint = try srv.fake.endpoint(a), .bearer = "Bearer secret-tok" };

    try t.expectError(error.TreeTruncated, pull.listTree(a, &client, auth, "Org/EndLess", CapHub.sha_cap));
    try t.expectEqual(@as(u32, pull.max_tree_pages), srv.pages.load(.monotonic));
    try t.expectError(error.HubCrossOriginNext, pull.listTree(a, &client, auth, "Org/Cross", CapHub.sha_xorg));
}

test "pull range probe: distinguishes HTTP 429 rate limits from 401/403 gated denials and 206/200" {
    const ProbeHub = struct {
        fake: FakeHub,

        const sha429 = "4444444444444444444444444444444444444444";

        fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
            const line_end = std.mem.indexOf(u8, head, "\r\n") orelse return false;
            var parts = std.mem.tokenizeScalar(u8, head[0..line_end], ' ');
            _ = parts.next();
            const raw = parts.next() orelse return false;
            if (std.mem.eql(u8, raw, "/probe/429")) {
                fake.sendAll(
                    conn,
                    "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 17\r\n" ++
                        "Content-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                );
                return true;
            }
            if (std.mem.eql(u8, raw, "/probe/401")) {
                fake.sendAll(conn, "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n");
                return true;
            }
            if (std.mem.eql(u8, raw, "/probe/403")) {
                fake.sendAll(conn, "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n");
                return true;
            }
            if (std.mem.eql(u8, raw, "/api/models/Org/Rate/revision/main")) {
                fake.respond(conn, "{\"sha\": \"" ++ sha429 ++ "\"}");
                return true;
            }
            if (std.mem.startsWith(u8, raw, "/api/models/Org/Rate/tree/" ++ sha429)) {
                const body = std.fmt.allocPrint(
                    fake.allocator,
                    "[{{\"type\":\"file\",\"path\":\"config.json\",\"size\":{d},\"oid\":\"{s}\"}}," ++
                        "{{\"type\":\"file\",\"path\":\"weights.safetensors\",\"size\":{d}," ++
                        "\"lfs\":{{\"oid\":\"{s}\",\"size\":{d}}}}}]",
                    .{ fake.config.len, &fake.config_git_hex, fake.weights.len, fake.weights_sha_hex, fake.weights.len },
                ) catch return false;
                defer fake.allocator.free(body);
                fake.respond(conn, body);
                return true;
            }
            if (std.mem.eql(u8, raw, "/Org/Rate/resolve/" ++ sha429 ++ "/config.json")) {
                fake.respond(conn, fake.config);
                return true;
            }
            if (std.mem.eql(u8, raw, "/Org/Rate/resolve/" ++ sha429 ++ "/weights.safetensors")) {
                fake.sendAll(
                    conn,
                    "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 30\r\n" ++
                        "Content-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                );
                return true;
            }
            return null;
        }
    };

    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    const io = client_io.io();
    var srv: ProbeHub = .{ .fake = FakeHub.open() catch return error.SkipZigTest };
    srv.fake.route = ProbeHub.route;
    srv.fake.start();
    defer srv.fake.stopServer();

    const ep = try srv.fake.endpoint(a);
    const auth: Auth = .{ .endpoint = ep };
    var client = @import("pull_http.zig").client(a, io);
    defer client.deinit();
    route.reset(io);
    try route.configure(a, null);

    const p429 = try pull.probeRange(&client, auth, try std.fmt.allocPrint(a, "{s}/probe/429", .{ep}));
    try t.expectEqual(pull.RangeProbe{ .rate_limited = 17 }, p429);
    const p401 = try pull.probeRange(&client, auth, try std.fmt.allocPrint(a, "{s}/probe/401", .{ep}));
    try t.expectEqual(pull.RangeProbe.denied, p401);
    const p403 = try pull.probeRange(&client, auth, try std.fmt.allocPrint(a, "{s}/probe/403", .{ep}));
    try t.expectEqual(pull.RangeProbe.denied, p403);
    const p206 = try pull.probeRange(&client, auth, try std.fmt.allocPrint(a, "{s}{s}", .{ ep, FakeHub.weights_path }));
    try t.expectEqual(pull.RangeProbe.supported, p206);
    const p200 = try pull.probeRange(&client, auth, try std.fmt.allocPrint(a, "{s}{s}", .{ ep, FakeHub.config_path }));
    try t.expectEqual(pull.RangeProbe.whole_file, p200);

    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", ep);
    const root = try std.fmt.allocPrint(a, ".tf-pull-429-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const code = try pull.runWith(
        a,
        io,
        &out.writer,
        &err_out.writer,
        &env,
        root,
        "Org/Rate",
        .{ .threshold = 4096, .piece = 1250 },
    );
    try t.expectEqual(@as(u8, 1), code);
    try t.expect(std.mem.indexOf(u8, err_out.written(), "HTTP 429") != null);
    try t.expect(std.mem.indexOf(u8, err_out.written(), "gated or private") == null);
}

test "pull and fit_source: auxiliary mmproj/mtp/dflash GGUFs are excluded from base quant sizing" {
    const entries = [_]Entry{
        .{ .path = "Qwen3-32B-Q4_K_M.gguf", .size = 18 << 30 },
        .{ .path = "mmproj-F16.gguf", .size = 2 << 30 },
        .{ .path = "Qwen3-32B-mtp-Q8_0.gguf", .size = 1 << 30 },
        .{ .path = "Qwen3-32B-dflash2-Q8_0.gguf", .size = 512 << 20 },
        .{ .path = "smtp-classifier-Q4_K_M.gguf", .size = 256 << 20 },
        .{ .path = "config.json", .size = 1024 },
    };
    const normal = pull.ggufQuantSizing(&entries, "Org/Qwen3-32B-GGUF");
    try t.expectEqual(@as(usize, 2), normal.base_gguf_files);
    try t.expectEqual((18 << 30) + (256 << 20), normal.base_gguf_bytes);
    try t.expectEqual(@as(usize, 3), normal.excluded_aux_files);
    try t.expectEqual((3 << 30) + (512 << 20), normal.excluded_aux_bytes);

    try t.expect(!pull.isAuxiliaryGguf("Org/Qwen3-mmproj-GGUF", "mmproj-F16.gguf"));
    try t.expect(!pull.isAuxiliaryGguf("Org/Qwen3-DFlash2-GGUF", "Qwen3-32B-dflash2-Q8_0.gguf"));
    try t.expect(!pull.isAuxiliaryGguf("Org/Qwen3-MTP-GGUF", "Qwen3-32B-mtp-Q8_0.gguf"));

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const io = t.io;
    const base_dir = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(base_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-Q4_K_M.gguf", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mmproj-BF16.gguf", .data = "01234" });
    try tmp.dir.writeFile(io, .{ .sub_path = "draft-dflash-Q8_0.gguf", .data = "012" });
    const local_sizing = try fit_source.ggufSizingInDir(t.allocator, io, base_dir, "Org/Model-GGUF");
    try t.expectEqual(@as(u64, 10), local_sizing.base_gguf_bytes);
    try t.expectEqual(@as(usize, 1), local_sizing.base_gguf_files);
    try t.expectEqual(@as(u64, 8), local_sizing.excluded_aux_bytes);
    try t.expectEqual(@as(usize, 2), local_sizing.excluded_aux_files);
}

test "pull range: multi-shard 429 on shard 1 reports HTTP 429 without discarding shard 0 resumable state" {
    const MultiShardHub = struct {
        fake: FakeHub,
        shard0_whole: std.atomic.Value(u32) = .init(0),
        shard1_429: std.atomic.Value(u32) = .init(0),

        const sha = "5555555555555555555555555555555555555555";
        var s1_body_storage: [5000]u8 = @splat(0x3C);

        fn shaHex(bytes: []const u8) [64]u8 {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(bytes);
            var d: [32]u8 = undefined;
            h.final(&d);
            return std.fmt.bytesToHex(d, .lower);
        }

        fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
            const self: *@This() = @fieldParentPtr("fake", fake);
            const line_end = std.mem.indexOf(u8, head, "\r\n") orelse return false;
            var parts = std.mem.tokenizeScalar(u8, head[0..line_end], ' ');
            const method = parts.next() orelse return false;
            const raw = parts.next() orelse return false;
            if (!std.mem.eql(u8, method, "GET")) return null;
            if (std.mem.eql(u8, raw, "/api/models/Org/MultiRate/revision/main")) {
                fake.respond(conn, "{\"sha\": \"" ++ sha ++ "\"}");
                return true;
            }
            if (std.mem.startsWith(u8, raw, "/api/models/Org/MultiRate/tree/" ++ sha)) {
                const s1_hex = shaHex(&s1_body_storage);
                const body = std.fmt.allocPrint(
                    fake.allocator,
                    "[{{\"type\":\"file\",\"path\":\"config.json\",\"size\":{d},\"oid\":\"{s}\"}}," ++
                        "{{\"type\":\"file\",\"path\":\"shard0.safetensors\",\"size\":{d}," ++
                        "\"lfs\":{{\"oid\":\"{s}\",\"size\":{d}}}}}," ++
                        "{{\"type\":\"file\",\"path\":\"shard1.safetensors\",\"size\":{d}," ++
                        "\"lfs\":{{\"oid\":\"{s}\",\"size\":{d}}}}}]",
                    .{
                        fake.config.len,
                        &fake.config_git_hex,
                        fake.weights.len,
                        fake.weights_sha_hex,
                        fake.weights.len,
                        s1_body_storage.len,
                        s1_hex[0..],
                        s1_body_storage.len,
                    },
                ) catch return false;
                defer fake.allocator.free(body);
                fake.respond(conn, body);
                return true;
            }
            if (std.mem.eql(u8, raw, "/Org/MultiRate/resolve/" ++ sha ++ "/config.json")) {
                fake.respond(conn, fake.config);
                return true;
            }
            if (std.mem.eql(u8, raw, "/Org/MultiRate/resolve/" ++ sha ++ "/shard0.safetensors")) {
                var from: ?u64 = null;
                var last: ?u64 = null;
                var it = std.mem.splitSequence(u8, head[line_end + 2 ..], "\r\n");
                while (it.next()) |h| {
                    const colon = std.mem.indexOfScalar(u8, h, ':') orelse continue;
                    if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, h[0..colon], " "), "range")) continue;
                    const val = std.mem.trim(u8, h[colon + 1 ..], " ");
                    if (!std.mem.startsWith(u8, val, "bytes=")) continue;
                    const spec = val[6..];
                    const dash = std.mem.indexOfScalar(u8, spec, '-') orelse spec.len;
                    from = std.fmt.parseInt(u64, spec[0..dash], 10) catch null;
                    if (dash + 1 < spec.len) last = std.fmt.parseInt(u64, spec[dash + 1 ..], 10) catch null;
                }
                const start = from orelse {
                    _ = self.shard0_whole.fetchAdd(1, .monotonic);
                    return false;
                };
                const stop = if (last) |e| @min(e + 1, fake.weights.len) else fake.weights.len;
                const chunk = fake.weights[start..stop];
                var hbuf: [256]u8 = undefined;
                const htxt = std.fmt.bufPrint(
                    &hbuf,
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {d}\r\n" ++
                        "Content-Range: bytes {d}-{d}/{d}\r\nConnection: keep-alive\r\n\r\n",
                    .{ chunk.len, start, stop - 1, fake.weights.len },
                ) catch return false;
                fake.sendAll(conn, htxt);
                fake.sendAll(conn, chunk);
                return true;
            }
            if (std.mem.eql(u8, raw, "/Org/MultiRate/resolve/" ++ sha ++ "/shard1.safetensors")) {
                _ = self.shard1_429.fetchAdd(1, .monotonic);
                fake.sendAll(
                    conn,
                    "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 20\r\n" ++
                        "Content-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                );
                return true;
            }
            return null;
        }
    };

    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    const io = client_io.io();
    var srv: MultiShardHub = .{ .fake = FakeHub.open() catch return error.SkipZigTest };
    srv.fake.route = MultiShardHub.route;
    srv.fake.start();
    defer srv.fake.stopServer();

    const ep = try srv.fake.endpoint(a);
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", ep);
    try env.put("HF_TOKEN", "fixture-multishard-token");
    const root = try std.fmt.allocPrint(a, ".tf-pull-m429-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const code = try pull.runWith(
        a,
        io,
        &out.writer,
        &err_out.writer,
        &env,
        root,
        "Org/MultiRate",
        .{ .threshold = 4096, .piece = 1250 },
    );
    try t.expectEqual(@as(u8, 1), code);
    try t.expect(std.mem.indexOf(u8, err_out.written(), "HTTP 429") != null);
    try t.expect(std.mem.indexOf(u8, err_out.written(), "gated or private") == null);
    try t.expectEqual(@as(u32, 0), srv.shard0_whole.load(.monotonic));
    try t.expect(srv.shard1_429.load(.monotonic) >= 1);

    const shard0_ranges = try std.fmt.allocPrint(
        a,
        "{s}/models--Org--MultiRate/blobs/{s}.ranges",
        .{ root, srv.fake.weights_sha_hex },
    );
    const shard0_part0 = try std.fmt.allocPrint(a, "{s}.part0", .{shard0_ranges});
    try std.Io.Dir.cwd().access(io, shard0_ranges, .{});
    try std.Io.Dir.cwd().access(io, shard0_part0, .{});
}
