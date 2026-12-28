//! Host tests for `tensorfold cluster pair`, `cluster status`, and `cluster up` security and UX.
const std = @import("std");
const platform = @import("sys");
const cli = @import("cli.zig");
const config = @import("config.zig");
const mcdma_link = @import("mcdma_link.zig");
const pair = @import("pair.zig");
const pair_up = @import("pair_up.zig");
const store = @import("pair_store.zig");
const exchange = @import("pair_exchange.zig");
const launch = @import("launch.zig");
const fixtures = @import("probe_fixtures.zig");

const io = std.testing.io;

const RunResult = struct { out: []const u8, err: []const u8, code: u8 };

fn runCli(a: std.mem.Allocator, args: []const []const u8) !RunResult {
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    var sys: cli.System = .{ .io = io };
    const code = try cli.run(.{ .io = io, .a = a, .out = &out.writer, .err = &err_w.writer, .runner = sys.runner() }, args);
    return .{ .out = out.written(), .err = err_w.written(), .code = code };
}

fn runPairWithConfirm(a: std.mem.Allocator, args: []const []const u8, confirm: pair.ConfirmFn, ctx: ?*anyopaque) !RunResult {
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    var sys: cli.System = .{ .io = io };
    const code = try pair.pairCmd(.{ .io = io, .a = a, .out = &out.writer, .err = &err_w.writer, .runner = sys.runner(), .confirm = confirm, .confirm_ctx = ctx }, args);
    return .{ .out = out.written(), .err = err_w.written(), .code = code };
}

fn has(text: []const u8, needle: []const u8) bool {
    if (std.mem.indexOf(u8, text, needle) != null) return true;
    std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, text });
    return false;
}

fn statPerm(a: std.mem.Allocator, path: []const u8) !u32 {
    const pz = try a.dupeSentinel(u8, path, 0);
    const fd = platform.c.open(pz, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    try std.testing.expect(fd >= 0);
    defer _ = platform.c.close(fd);
    if (@import("builtin").os.tag == .linux) {
        var sx: std.os.linux.Statx = undefined;
        try std.testing.expectEqual(@as(c_int, 0), platform.c.statx(fd, "", 0x1000, .{ .MODE = true }, &sx));
        return sx.mode & 0o777;
    }
    var st: platform.c.Stat = undefined;
    try std.testing.expectEqual(@as(c_int, 0), platform.c.fstat(fd, &st));
    return @as(u32, @intCast(st.mode)) & 0o777;
}

/// Extracts and decodes the base64 cluster.json payload transmitted by `launch.nodeCommandWithSecret`.
fn decodeTransmittedJson(a: std.mem.Allocator, launches: []const u8, node_prefix: []const u8) ![]u8 {
    var lines = std.mem.splitScalar(u8, launches, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, node_prefix)) continue;
        const marker = "printf %s ";
        const start = (std.mem.indexOf(u8, line, marker) orelse return error.MissingPayload) + marker.len;
        const rest = line[start..];
        const end = std.mem.indexOf(u8, rest, " | base64 --decode") orelse return error.MissingPayload;
        const raw_token = std.mem.trim(u8, rest[0..end], "'");
        const decoded_len = try std.base64.standard.Decoder.calcSizeForSlice(raw_token);
        const out = try a.alloc(u8, decoded_len);
        try std.base64.standard.Decoder.decode(out, raw_token);
        return out;
    }
    return error.MissingLaunchLine;
}

fn writeGb10Probe(dir: std.Io.Dir, name: []const u8, mid: []const u8) !void {
    try dir.createDirPath(io, name);
    var sub = try dir.openDir(io, name, .{});
    defer sub.close(io);
    const files = [_][2][]const u8{
        .{ "meminfo.txt", "MemTotal:       131072000 kB\nMemAvailable:    96000000 kB\n" },
        .{ "nvidia.txt", "NVIDIA GB10, [N/A], [N/A]\n" },
        .{ "ibv_devinfo.txt", @embedFile("testdata/gb10-ibv.txt") },
        .{ "df-root.txt", "Filesystem     1K-blocks      Used Available Use% Mounted on\n/dev/nvme0n1p2 900000000 100000000 750000000  12% /\n" },
        .{ "machine-id.txt", mid },
    };
    for (files) |f| try sub.writeFile(io, .{ .sub_path = f[0], .data = f[1] });
}

test "pair_store: random tokens, SHA-256 constant-time verification, and strict injection rejection" {
    const code_a = try store.generateCode(io);
    const code_b = try store.generateCode(io);
    try std.testing.expectEqual(@as(usize, 43), code_a.len);
    try std.testing.expect(!std.mem.eql(u8, &code_a, &code_b));
    try store.validateCode(&code_a);

    const fp = store.codeFingerprint(&code_a);
    const formatted = store.formatFingerprint(&fp);
    try std.testing.expect(std.mem.startsWith(u8, &formatted, "sha256:"));
    try std.testing.expect(store.verifyFingerprint(&fp, &formatted));
    var hex_plain = std.fmt.bytesToHex(fp, .upper);
    try std.testing.expect(store.verifyFingerprint(&fp, &hex_plain));

    var flipped = formatted;
    flipped[7] = if (flipped[7] == '0') '1' else '0';
    try std.testing.expect(!store.verifyFingerprint(&fp, &flipped));
    try std.testing.expect(!store.verifyFingerprint(&fp, "sha256:not-valid"));

    for ([_][]const u8{ "127.0.0.1", "spark-1.local", "mac-studio.lan", "[::1]", "::1" }) |ok_host| {
        try store.validateHost(ok_host);
    }
    const zero_v4 = "0." ++ "0.0.0";
    for ([_][]const u8{ "", zero_v4, "::", "[::]", "spark;rm -rf /", "host name", "a..b", "bad\nhost", "../etc/passwd", "host$HOME", "host|cat", "-bad.local", "bad-.local" }) |bad_host| {
        try std.testing.expectError(error.InvalidHost, store.validateHost(bad_host));
    }
    for ([_][]const u8{ "", "too-short", "0123456789abcdef0123456;id", "0123456789abcdef01234567 89", "0123456789abcdef01234567\n89" }) |bad_code| {
        try std.testing.expectError(error.InvalidCode, store.validateCode(bad_code));
    }
    try std.testing.expectError(error.InvalidModel, store.validateModelArg(""));
    try std.testing.expectError(error.InvalidModel, store.validateModelArg("model;id"));
    try std.testing.expectError(error.InvalidModel, store.validateModelArg("model\nnext"));
}

test "pair CLI: SHA-256 fingerprint confirmation, 0600 permission enforcement, and symlink refusal" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cfg_path = try std.fs.path.join(a, &.{ root, "cfg", "cluster.json" });
    const key_path = try std.fs.path.join(a, &.{ root, "cfg", "cluster-rank.key" });

    const init = try runCli(a, &.{ "cluster", "pair", "--init", "--name", "spark-1", "--host", "127.0.0.1", "--backend", "cuda", "--transport", "roce", "--gpu-limit-gb", "100", "--config", cfg_path, "--json" });
    if (init.code != 0) std.debug.print("{s}{s}", .{ init.out, init.err });
    try std.testing.expectEqual(@as(u8, 0), init.code);
    const init_doc = try std.json.parseFromSlice(std.json.Value, a, init.out, .{});
    const code = init_doc.value.object.get("code").?.string;
    const fp = init_doc.value.object.get("fingerprint").?.string;
    const pair_cmd = init_doc.value.object.get("pair_command").?.string;
    try std.testing.expect(std.mem.startsWith(u8, fp, "sha256:"));
    try std.testing.expect(std.mem.indexOf(u8, pair_cmd, "--code-stdin") != null);
    try std.testing.expect(std.mem.indexOf(u8, pair_cmd, code) == null);
    try store.verifyPrivateRegularFile(a, cfg_path);
    try store.verifyPrivateRegularFile(a, key_path);

    const CodeReader = struct {
        secret: []const u8,
        fn read(ctx: ?*anyopaque, buf: []u8) ?[]const u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            @memcpy(buf[0..self.secret.len], self.secret);
            return buf[0..self.secret.len];
        }
    };
    var reader: CodeReader = .{ .secret = code };
    const stdin_cfg = try std.fs.path.join(a, &.{ root, "stdin-peer", "cluster.json" });
    var stdin_out: std.Io.Writer.Allocating = .init(a);
    var stdin_err: std.Io.Writer.Allocating = .init(a);
    var sys_stdin: cli.System = .{ .io = io };
    const stdin_rc = try pair.pairCmd(.{ .io = io, .a = a, .out = &stdin_out.writer, .err = &stdin_err.writer, .runner = sys_stdin.runner(), .read_code = CodeReader.read, .read_code_ctx = &reader }, &.{ "spark-2.local", "--code-stdin", "--fingerprint", fp, "--name", "spark-2", "--local-name", "spark-1", "--local-host", "127.0.0.1", "--backend", "cuda", "--config", stdin_cfg, "--json" });
    if (stdin_rc != 0) std.debug.print("{s}{s}", .{ stdin_out.written(), stdin_err.written() });
    try std.testing.expectEqual(@as(u8, 0), stdin_rc);
    try std.testing.expect(std.mem.indexOf(u8, stdin_out.written(), code) == null);
    try std.testing.expect(has(stdin_out.written(), "\"rank_secret\":\"[REDACTED]\""));

    const existing_dir = try std.fs.path.join(a, &.{ root, "existing-0755" });
    try tmp.dir.createDirPath(io, "existing-0755");
    const existing_z = try a.dupeSentinel(u8, existing_dir, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.chmod(existing_z, 0o755));
    const in_existing_cfg = try std.fs.path.join(a, &.{ existing_dir, "cluster.json" });
    const in_existing_key = try std.fs.path.join(a, &.{ existing_dir, "cluster-rank.key" });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "--init", "--name", "spark-1", "--host", "127.0.0.1", "--backend", "cuda", "--config", in_existing_cfg })).code);
    try std.testing.expectEqual(@as(u32, 0o755), try statPerm(a, existing_dir));
    try std.testing.expectEqual(@as(u32, 0o600), try statPerm(a, in_existing_cfg));
    try std.testing.expectEqual(@as(u32, 0o600), try statPerm(a, in_existing_key));
    const nested_sub = try std.fs.path.join(a, &.{ existing_dir, "new-private-sub" });
    const nested_cfg = try std.fs.path.join(a, &.{ nested_sub, "cluster.json" });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "--init", "--name", "spark-1", "--host", "127.0.0.1", "--backend", "cuda", "--config", nested_cfg })).code);
    try std.testing.expectEqual(@as(u32, 0o755), try statPerm(a, existing_dir));
    try std.testing.expectEqual(@as(u32, 0o700), try statPerm(a, nested_sub));
    try std.testing.expectEqual(@as(u32, 0o600), try statPerm(a, nested_cfg));

    const peer_cfg = try std.fs.path.join(a, &.{ root, "peer", "cluster.json" });
    var wrong_fp = try a.dupe(u8, fp);
    wrong_fp[7] = if (wrong_fp[7] == 'a') 'b' else 'a';
    const mismatch = try runCli(a, &.{ "cluster", "pair", "spark-2.local", "--code", code, "--fingerprint", wrong_fp, "--config", peer_cfg });
    try std.testing.expectEqual(@as(u8, 1), mismatch.code);
    try std.testing.expect(has(mismatch.err, "SHA-256 fingerprint mismatch"));
    try std.testing.expect((try store.loadCluster(a, io, peer_cfg)) == null);

    const ConfirmState = struct {
        saw_fp: bool = false,
        accept: bool = false,
        fn cb(ctx: ?*anyopaque, seen: []const u8) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.saw_fp = std.mem.startsWith(u8, seen, "sha256:");
            return self.accept;
        }
    };
    var reject_state: ConfirmState = .{ .accept = false };
    const declined = try runPairWithConfirm(a, &.{ "spark-2.local", "--code", code, "--config", peer_cfg }, ConfirmState.cb, &reject_state);
    try std.testing.expectEqual(@as(u8, 1), declined.code);
    try std.testing.expect(reject_state.saw_fp);
    try std.testing.expect(has(declined.err, "fingerprint not confirmed"));
    try std.testing.expect((try store.loadCluster(a, io, peer_cfg)) == null);

    var accept_state: ConfirmState = .{ .accept = true };
    const accepted = try runPairWithConfirm(a, &.{ "spark-2.local", "--code", code, "--name", "spark-2", "--local-name", "spark-1", "--local-host", "127.0.0.1", "--backend", "cuda", "--config", peer_cfg, "--json" }, ConfirmState.cb, &accept_state);
    if (accepted.code != 0) std.debug.print("{s}{s}", .{ accepted.out, accepted.err });
    try std.testing.expectEqual(@as(u8, 0), accepted.code);
    try std.testing.expect(accept_state.saw_fp);
    try std.testing.expect(std.mem.indexOf(u8, accepted.out, code) == null);
    try std.testing.expect(has(accepted.out, "\"rank_secret\":\"[REDACTED]\""));

    const st = try runCli(a, &.{ "cluster", "status", "--config", peer_cfg, "--json" });
    try std.testing.expectEqual(@as(u8, 0), st.code);
    try std.testing.expect(has(st.out, "\"permissions\":\"0600\""));
    try std.testing.expect(has(st.out, "\"rank_secret\":\"[REDACTED]\""));
    try std.testing.expect(std.mem.indexOf(u8, st.out, code) == null);

    const cfg_z = try a.dupeSentinel(u8, cfg_path, 0);
    const key_z = try a.dupeSentinel(u8, key_path, 0);
    for ([_]platform.c.mode_t{ 0o644, 0o640, 0o604, 0o620 }) |bad_mode| {
        try std.testing.expectEqual(@as(c_int, 0), platform.c.chmod(cfg_z, bad_mode));
        const bad_st = try runCli(a, &.{ "cluster", "status", "--config", cfg_path });
        try std.testing.expectEqual(@as(u8, 1), bad_st.code);
        try std.testing.expect(has(bad_st.err, "permissions are too open"));
    }
    try std.testing.expectEqual(@as(c_int, 0), platform.c.chmod(cfg_z, 0o600));
    try std.testing.expectEqual(@as(c_int, 0), platform.c.chmod(key_z, 0o644));
    const bad_key_st = try runCli(a, &.{ "cluster", "status", "--config", cfg_path });
    try std.testing.expectEqual(@as(u8, 1), bad_key_st.code);
    try std.testing.expect(has(bad_key_st.err, "permissions are too open"));
    try std.testing.expectEqual(@as(c_int, 0), platform.c.chmod(key_z, 0o600));

    const link_path = try std.fs.path.join(a, &.{ root, "symlink.json" });
    const link_z = try a.dupeSentinel(u8, link_path, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.symlink(cfg_z, link_z));
    const sym_st = try runCli(a, &.{ "cluster", "status", "--config", link_path });
    try std.testing.expectEqual(@as(u8, 1), sym_st.code);
    try std.testing.expect(has(sym_st.err, "is a symlink"));
}

test "pair_exchange: live loopback mutual HMAC pairing succeeds once, rejects wrong code and replay" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const peer_cfg = try std.fs.path.join(a, &.{ root, "peer", "cluster.json" });
    const peer_key = try std.fs.path.join(a, &.{ root, "peer", "cluster-rank.key" });

    const code = try store.generateCode(io);
    const fp = store.codeFingerprint(&code);
    const fp_str = store.formatFingerprint(&fp);
    var srv = try exchange.bindListener(io, "127.0.0.1", 0);
    defer srv.deinit(io);
    const port = srv.socket.address.getPort();
    var port_buf: [8]u8 = undefined;
    const port_str = try std.fmt.bufPrint(&port_buf, "{d}", .{port});

    const SrvCtx = struct {
        srv: *std.Io.net.Server,
        code: [43]u8,
        used: std.atomic.Value(bool) = .init(false),
        paired: bool = false,
        session_key: [32]u8 = @splat(0),
        fn run(self: *@This()) void {
            var thr_arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
            defer thr_arena.deinit();
            const ta = thr_arena.allocator();
            const coord: exchange.LocalIdentity = .{ .name = "spark-1", .host = "127.0.0.1", .backend = .cuda, .transport = .roce };
            var i: usize = 0;
            while (i < 3) : (i += 1) {
                const stream = self.srv.accept(io) catch break;
                const got = exchange.serveStream(ta, io, stream, &self.code, coord, &self.used, 3_000) catch null;
                if (got) |res| {
                    self.paired = true;
                    self.session_key = res.session_key;
                }
            }
        }
    };
    var sctx: SrvCtx = .{ .srv = &srv, .code = code };
    const thr = try std.Thread.spawn(.{}, SrvCtx.run, .{&sctx});
    var joined = false;
    defer if (!joined) thr.join();

    var bad_code = code;
    bad_code[0] = if (bad_code[0] == 'A') 'B' else 'A';
    const bad_fp = store.codeFingerprint(&bad_code);
    const bad_fp_str = store.formatFingerprint(&bad_fp);
    const wrong = try runCli(a, &.{ "cluster", "pair", "127.0.0.1", "--port", port_str, "--code", &bad_code, "--fingerprint", &bad_fp_str, "--connect", "--config", peer_cfg });
    try std.testing.expectEqual(@as(u8, 1), wrong.code);
    try std.testing.expect(has(wrong.err, "authentication failed"));
    try std.testing.expect((try store.loadCluster(a, io, peer_cfg)) == null);

    const ok = try runCli(a, &.{ "cluster", "pair", "127.0.0.1", "--port", port_str, "--code", &code, "--fingerprint", &fp_str, "--local-name", "spark-2", "--local-host", "127.0.0.1", "--backend", "cuda", "--transport", "roce", "--connect", "--config", peer_cfg, "--json" });
    if (ok.code != 0) std.debug.print("{s}{s}", .{ ok.out, ok.err });
    try std.testing.expectEqual(@as(u8, 0), ok.code);
    try std.testing.expect(has(ok.out, "\"live_handshake\":true"));
    try std.testing.expect(has(ok.out, "\"peer\":\"spark-1\""));
    try std.testing.expect(std.mem.indexOf(u8, ok.out, &code) == null);

    const replay = try runCli(a, &.{ "cluster", "pair", "127.0.0.1", "--port", port_str, "--code", &code, "--fingerprint", &fp_str, "--local-name", "spark-3", "--local-host", "127.0.0.1", "--connect", "--config", peer_cfg });
    try std.testing.expectEqual(@as(u8, 1), replay.code);
    try std.testing.expect(has(replay.err, "already consumed"));

    thr.join();
    joined = true;
    try std.testing.expect(sctx.paired);
    const peer_key_text = (try store.readPrivateFileAlloc(a, io, peer_key, 256)).?;
    const want_hex = std.fmt.bytesToHex(sctx.session_key, .lower);
    try std.testing.expectEqualStrings(&want_hex, std.mem.trimEnd(u8, peer_key_text, "\r\n"));
}

test "pair: rejects name collisions without clobbering coordinator or burning live token" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const offline_cfg = try std.fs.path.join(a, &.{ root, "offline", "cluster.json" });
    const coord_cfg = try std.fs.path.join(a, &.{ root, "coord", "cluster.json" });
    const peer_cfg = try std.fs.path.join(a, &.{ root, "live", "cluster.json" });
    const init = try runCli(a, &.{ "cluster", "pair", "--init", "--name", "spark-1", "--host", "127.0.0.1", "--config", coord_cfg, "--json" });
    try std.testing.expectEqual(@as(u8, 0), init.code);
    const doc = (try std.json.parseFromSlice(std.json.Value, a, init.out, .{})).value.object;
    const code = doc.get("code").?.string;
    const fp_str = doc.get("fingerprint").?.string;
    const offline = try runCli(a, &.{ "cluster", "pair", "spark-1.local", "--code", code, "--fingerprint", fp_str, "--local-name", "spark-1", "--name", "spark-1", "--config", offline_cfg });
    try std.testing.expect(offline.code == 1 and has(offline.err, "collides with local node"));
    const clobber = try runCli(a, &.{ "cluster", "pair", "spark-2.local", "--code", code, "--fingerprint", fp_str, "--name", "spark-1", "--config", coord_cfg });
    try std.testing.expect(clobber.code == 1 and has(clobber.err, "collides with existing coordinator"));
    const add_n0 = try runCli(a, &.{ "cluster", "pair", "node-0.local", "--code", code, "--fingerprint", fp_str, "--name", "node-0", "--config", coord_cfg, "--json" });
    try std.testing.expect(add_n0.code == 0 and has(add_n0.out, "\"peer_count\":2"));
    var srv = try exchange.bindListener(io, "127.0.0.1", 0);
    defer srv.deinit(io);
    var port_buf: [8]u8 = undefined;
    const port_str = try std.fmt.bufPrint(&port_buf, "{d}", .{srv.socket.address.getPort()});
    const SrvCtx = struct {
        srv: *std.Io.net.Server,
        code: []const u8,
        used: std.atomic.Value(bool) = .init(false),
        paired: bool = false,
        fn run(self: *@This()) void {
            var ta: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
            defer ta.deinit();
            const coord: exchange.LocalIdentity = .{ .name = "spark-1", .host = "127.0.0.1", .backend = .cuda, .transport = .roce };
            for (0..2) |_| if ((exchange.serveStream(ta.allocator(), io, self.srv.accept(io) catch break, self.code, coord, &self.used, 3_000) catch null) != null) {
                self.paired = true;
            };
        }
    };
    var sctx: SrvCtx = .{ .srv = &srv, .code = code };
    const thr = try std.Thread.spawn(.{}, SrvCtx.run, .{&sctx});
    var joined = false;
    defer if (!joined) thr.join();
    const collide = try runCli(a, &.{ "cluster", "pair", "127.0.0.1", "--port", port_str, "--code", code, "--fingerprint", fp_str, "--local-name", "spark-1", "--local-host", "127.0.0.1", "--connect", "--config", peer_cfg });
    try std.testing.expect(collide.code == 1 and has(collide.err, "collides with coordinator") and !sctx.used.load(.acquire));
    const ok = try runCli(a, &.{ "cluster", "pair", "127.0.0.1", "--port", port_str, "--code", code, "--fingerprint", fp_str, "--local-name", "spark-2", "--local-host", "127.0.0.1", "--connect", "--config", peer_cfg, "--json" });
    try std.testing.expect(ok.code == 0 and has(ok.out, "\"peer_count\":2"));
    thr.join();
    joined = true;
    try std.testing.expect(sctx.paired);
}

test "cluster up: 2x GB10 ConnectX-7 RoCEv2, 2x Mac TB5, mixed disaggregated, unreachable and 0644 refusals" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    try writeGb10Probe(tmp.dir, "spark-1", "11111111111111111111111111111111\n");
    try writeGb10Probe(tmp.dir, "spark-2", "22222222222222222222222222222222\n");
    const spark_cfg = try std.fs.path.join(a, &.{ root, "sparks", "cluster.json" });
    const spark_key = try std.fs.path.join(a, &.{ root, "sparks", "cluster-rank.key" });

    const code = try store.generateCode(io);
    const fp = store.codeFingerprint(&code);
    const fp_str = store.formatFingerprint(&fp);
    const paired = try runCli(a, &.{ "cluster", "pair", "spark-2.local", "--code", &code, "--fingerprint", &fp_str, "--name", "spark-2", "--local-name", "spark-1", "--local-host", "spark-1.local", "--cluster", "sparks", "--backend", "cuda", "--transport", "auto", "--gpu-limit-gb", "100", "--library", "/bin/sh", "--rdma-iface", "enp1s0f0np0", "--config", spark_cfg });
    if (paired.code != 0) std.debug.print("{s}{s}", .{ paired.out, paired.err });
    try std.testing.expectEqual(@as(u8, 0), paired.code);

    const dry = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", spark_cfg, "--probes", root, "--dry-run", "--json" });
    if (dry.code != 0) std.debug.print("{s}{s}", .{ dry.out, dry.err });
    try std.testing.expectEqual(@as(u8, 0), dry.code);
    try std.testing.expect(has(dry.out, "\"interconnect\":\"roce\""));
    try std.testing.expect(has(dry.out, "\"interconnect_label\":\"ConnectX-7 RoCEv2\""));
    try std.testing.expect(has(dry.out, "\"transport\":\"mcdma\""));
    try std.testing.expect(has(dry.out, "\"link_count\":1"));
    try std.testing.expect(has(dry.out, "\"mode\":\"converged\""));
    try std.testing.expect(has(dry.out, "\"tp\":2"));
    try std.testing.expect(has(dry.out, "\"pipeline\":1"));
    try std.testing.expect(has(dry.out, "\"total_usable_gib\":200"));
    try std.testing.expect(has(dry.out, "\"rank_secret\":\"[REDACTED]\""));
    try std.testing.expect(has(dry.out, "\"coordinator_started\":false"));
    try std.testing.expectError(error.FileNotFound, tmp.dir.readFileAlloc(io, "launches.log", a, .limited(1 << 20)));

    const live = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", spark_cfg, "--probes", root });
    if (live.code != 0) std.debug.print("{s}{s}", .{ live.out, live.err });
    try std.testing.expectEqual(@as(u8, 0), live.code);
    try std.testing.expect(has(live.out, "interconnect=ConnectX-7 RoCEv2, transport=mcdma"));
    try std.testing.expect(has(live.out, "coordinator spark-1 verified and launched 1 peer(s)"));
    const launches = try tmp.dir.readFileAlloc(io, "launches.log", a, .limited(1 << 20));
    try std.testing.expect(has(launches, "spark-2:"));
    try std.testing.expect(has(launches, "spark-1:"));
    try std.testing.expect(has(launches, "--rank-secret"));
    try std.testing.expect(has(launches, "cluster-rank.key"));
    const key_bytes = (try store.readPrivateFileAlloc(a, io, spark_key, 256)).?;
    try std.testing.expect(std.mem.indexOf(u8, launches, std.mem.trimEnd(u8, key_bytes, "\n")) == null);

    // Decode the exact transmitted JSON and feed it into production `cluster node` parsing/lookup.
    const tx_roce_tp2 = try decodeTransmittedJson(a, launches, "spark-2:");
    var probs_roce: config.Problems = .{ .a = a };
    const parsed_roce = try config.parse(a, tx_roce_tp2, &probs_roce);
    try std.testing.expect(probs_roce.ok());
    try std.testing.expectEqual(config.Transport.mcdma, parsed_roce.transport);
    try std.testing.expectEqual(@as(usize, 1), parsed_roce.links.len);
    const m_roce = parsed_roce.model("deepseek-v4.1").?;
    try std.testing.expectEqual(@as(u32, 2), m_roce.layout.tensor);
    try std.testing.expectEqual(@as(u32, 1), m_roce.layout.pipeline);
    const tx_path = try std.fs.path.join(a, &.{ root, "tx-roce-tp2.json" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tx-roce-tp2.json", .data = tx_roce_tp2 });
    const node_lookup = try runCli(a, &.{ "node", "--name", "spark-2", "--model", "deepseek-v4.1", "--cluster", tx_path });
    try std.testing.expect(std.mem.indexOf(u8, node_lookup.err, "no model") == null);
    try std.testing.expect(has(node_lookup.err, "real backend.Shard"));

    // Disaggregated RoCE must emit complete MCDMA links passing mcdma_link.specAll and production serve/node admission.
    tmp.dir.deleteFile(io, "launches.log") catch {};
    const disagg_roce = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", spark_cfg, "--mode", "disaggregated", "--transport", "roce", "--probes", root });
    if (disagg_roce.code != 0) std.debug.print("{s}{s}", .{ disagg_roce.out, disagg_roce.err });
    try std.testing.expectEqual(@as(u8, 0), disagg_roce.code);
    const launches_droce = try tmp.dir.readFileAlloc(io, "launches.log", a, .limited(1 << 20));
    const tx_droce = try decodeTransmittedJson(a, launches_droce, "spark-2:");
    var probs_droce: config.Problems = .{ .a = a };
    const parsed_droce = try config.parse(a, tx_droce, &probs_droce);
    try std.testing.expect(probs_droce.ok());
    try std.testing.expectEqual(config.Transport.mcdma, parsed_droce.transport);
    try std.testing.expectEqual(@as(usize, 1), parsed_droce.links.len);
    var mcdma_why: []const u8 = "";
    try mcdma_link.specAll(a, parsed_droce, parsed_droce.model("deepseek-v4.1").?, .{}, &mcdma_why);
    const droce_path = try std.fs.path.join(a, &.{ root, "tx-disagg-roce.json" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tx-disagg-roce.json", .data = tx_droce });
    const serve_droce = try runCli(a, &.{ "serve", "deepseek-v4.1", "--cluster", droce_path, "--leader", "spark-1", "--dry-run" });
    if (serve_droce.code != 0) std.debug.print("{s}{s}", .{ serve_droce.out, serve_droce.err });
    try std.testing.expectEqual(@as(u8, 0), serve_droce.code);
    try std.testing.expect(has(serve_droce.out, "link \"l0-1\" to spark-2"));
    const badlib_tx = try std.mem.replaceOwned(u8, a, tx_droce, "\"/bin/sh\"", "\"/nonexistent/libmcdma-fabric.so\"");
    const badlib_path = try std.fs.path.join(a, &.{ root, "tx-disagg-roce-badlib.json" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tx-disagg-roce-badlib.json", .data = badlib_tx });
    const node_droce = try runCli(a, &.{ "node", "--name", "spark-2", "--model", "deepseek-v4.1", "--cluster", badlib_path });
    try std.testing.expectEqual(@as(u8, 3), node_droce.code);
    try std.testing.expect(std.mem.indexOf(u8, node_droce.err, "no link between") == null);
    try std.testing.expect(has(node_droce.err, "no MCDMA library at /nonexistent/libmcdma-fabric.so"));

    // Without RDMA library/interface metadata, --transport roce fails closed and --transport auto falls back to TCP.
    const no_rdma_cfg = try std.fs.path.join(a, &.{ root, "no-rdma", "cluster.json" });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "spark-2.local", "--code", &code, "--fingerprint", &fp_str, "--name", "spark-2", "--local-name", "spark-1", "--local-host", "spark-1.local", "--cluster", "nordma", "--backend", "cuda", "--transport", "auto", "--gpu-limit-gb", "100", "--config", no_rdma_cfg })).code);
    const roce_refused = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", no_rdma_cfg, "--mode", "disaggregated", "--transport", "roce", "--probes", root, "--dry-run" });
    try std.testing.expectEqual(@as(u8, 1), roce_refused.code);
    try std.testing.expect(has(roce_refused.err, "requires complete RDMA/MCDMA metadata"));
    const auto_fallback = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", no_rdma_cfg, "--mode", "disaggregated", "--transport", "auto", "--probes", root, "--dry-run", "--json" });
    try std.testing.expectEqual(@as(u8, 0), auto_fallback.code);
    try std.testing.expect(has(auto_fallback.out, "\"transport\":\"tcp\""));
    try std.testing.expect(has(auto_fallback.out, "\"fallback_reason\":"));

    // Compare transmitted JSON across --tp 1 vs --tp 2, disaggregated vs converged, and RoCE vs TCP.
    tmp.dir.deleteFile(io, "launches.log") catch {};
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", spark_cfg, "--tp", "1", "--probes", root })).code);
    const launches_tp1 = try tmp.dir.readFileAlloc(io, "launches.log", a, .limited(1 << 20));
    const tx_tp1 = try decodeTransmittedJson(a, launches_tp1, "spark-2:");
    try std.testing.expect(!std.mem.eql(u8, tx_roce_tp2, tx_tp1));
    var probs_tp1: config.Problems = .{ .a = a };
    const parsed_tp1 = try config.parse(a, tx_tp1, &probs_tp1);
    try std.testing.expectEqual(@as(u32, 1), parsed_tp1.model("deepseek-v4.1").?.layout.tensor);
    try std.testing.expectEqual(@as(u32, 2), parsed_tp1.model("deepseek-v4.1").?.layout.pipeline);

    tmp.dir.deleteFile(io, "launches.log") catch {};
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", spark_cfg, "--mode", "disaggregated", "--transport", "tcp", "--probes", root })).code);
    const launches_disagg = try tmp.dir.readFileAlloc(io, "launches.log", a, .limited(1 << 20));
    const tx_disagg_tcp = try decodeTransmittedJson(a, launches_disagg, "spark-2:");
    try std.testing.expect(!std.mem.eql(u8, tx_roce_tp2, tx_disagg_tcp));
    var probs_disagg: config.Problems = .{ .a = a };
    const parsed_disagg = try config.parse(a, tx_disagg_tcp, &probs_disagg);
    try std.testing.expectEqual(config.Transport.tcp, parsed_disagg.transport);
    const disagg_path = try std.fs.path.join(a, &.{ root, "tx-disagg-tcp.json" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tx-disagg-tcp.json", .data = tx_disagg_tcp });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "check", "--cluster", disagg_path, "--model", "deepseek-v4.1" })).code);
    const serve_disagg = try runCli(a, &.{ "serve", "deepseek-v4.1", "--cluster", disagg_path, "--leader", "spark-1", "--rank-secret", spark_key, "--dry-run" });
    try std.testing.expectEqual(@as(u8, 0), serve_disagg.code);
    try std.testing.expect(has(serve_disagg.out, "transport tcp (rank-secret HMAC+AEAD)"));

    const key_z = try a.dupeSentinel(u8, spark_key, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.chmod(key_z, 0o644));
    const open_key = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", spark_cfg, "--probes", root, "--dry-run" });
    try std.testing.expectEqual(@as(u8, 1), open_key.code);
    try std.testing.expect(has(open_key.err, "permissions are too open"));
    try std.testing.expectEqual(@as(c_int, 0), platform.c.chmod(key_z, 0o600));

    const mac_names = [_][]const u8{ "mac-1", "mac-2" };
    const tb_cable = [_]fixtures.Cable{.{ .a = 0, .a_bus = 1, .b = 1, .b_bus = 1 }};
    try fixtures.writeHosts(io, a, tmp.dir, &mac_names, &tb_cable);
    const mac_cfg = try std.fs.path.join(a, &.{ root, "macs", "cluster.json" });
    const mac_pair = try runCli(a, &.{ "cluster", "pair", "mac-2.local", "--code", &code, "--fingerprint", &fp_str, "--name", "mac-2", "--local-name", "mac-1", "--local-host", "mac-1.local", "--cluster", "studios", "--backend", "metal", "--library", "/bin/sh", "--config", mac_cfg });
    try std.testing.expectEqual(@as(u8, 0), mac_pair.code);
    const mac_up = try runCli(a, &.{ "cluster", "up", "qwen3.5", "--config", mac_cfg, "--probes", root, "--dry-run", "--json" });
    if (mac_up.code != 0) std.debug.print("{s}{s}", .{ mac_up.out, mac_up.err });
    try std.testing.expectEqual(@as(u8, 0), mac_up.code);
    try std.testing.expect(has(mac_up.out, "\"interconnect\":\"tb5\""));
    try std.testing.expect(has(mac_up.out, "\"transport\":\"mcdma\""));
    try std.testing.expect(has(mac_up.out, "\"link_count\":1"));
    try std.testing.expect(has(mac_up.out, "\"tp\":2"));

    const mix_cfg = try std.fs.path.join(a, &.{ root, "mix", "cluster.json" });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "--init", "--name", "spark-1", "--host", "spark-1.local", "--backend", "cuda", "--gpu-limit-gb", "100", "--config", mix_cfg })).code);
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "mac-1.local", "--code", &code, "--fingerprint", &fp_str, "--name", "mac-1", "--backend", "metal", "--config", mix_cfg })).code);
    const mix_up = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", mix_cfg, "--probes", root, "--dry-run", "--json" });
    try std.testing.expectEqual(@as(u8, 0), mix_up.code);
    try std.testing.expect(has(mix_up.out, "\"mode\":\"disaggregated\""));
    const bad_tp = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", mix_cfg, "--probes", root, "--mode", "tp", "--dry-run" });
    try std.testing.expectEqual(@as(u8, 1), bad_tp.code);
    try std.testing.expect(has(bad_tp.err, "mixed CUDA and Metal"));

    const miss_cfg = try std.fs.path.join(a, &.{ root, "miss", "cluster.json" });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "ghost-1.local", "--code", &code, "--fingerprint", &fp_str, "--name", "ghost-1", "--local-name", "spark-1", "--local-host", "spark-1.local", "--backend", "cuda", "--gpu-limit-gb", "100", "--config", miss_cfg })).code);
    const unreach = try runCli(a, &.{ "cluster", "up", "deepseek-v4.1", "--config", miss_cfg, "--probes", root, "--dry-run" });
    try std.testing.expectEqual(@as(u8, 1), unreach.code);
    try std.testing.expect(has(unreach.err, "unreachable or probe failed"));
}

test "cluster up: real coordinator fixture exiting 42 fails closed with coordinator_started false; live fixture passes" {
    if (comptime platform.windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const abs_root = try tmp.dir.realPathFileAlloc(io, ".", a);
    try writeGb10Probe(tmp.dir, "spark-1", "11111111111111111111111111111111\n");
    try writeGb10Probe(tmp.dir, "spark-2", "22222222222222222222222222222222\n");
    try tmp.dir.writeFile(io, .{ .sub_path = "fail-coord.sh", .data = "#!/bin/sh\nexit 42\n", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.writeFile(io, .{ .sub_path = "ok-coord.sh", .data = "#!/bin/sh\nsleep 2\n", .flags = .{ .permissions = .fromMode(0o755) } });
    const fail_bin = try std.fs.path.join(a, &.{ abs_root, "fail-coord.sh" });
    const ok_bin = try std.fs.path.join(a, &.{ abs_root, "ok-coord.sh" });

    const HybridRunner = struct {
        saved: launch.Saved,
        real: cli.System,
        fn run(ptr: *anyopaque, alloc: std.mem.Allocator, name: []const u8, argv: []const []const u8) anyerror!launch.Output {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const cmd = argv[argv.len - 1];
            if (std.mem.eql(u8, name, "spark-1") and std.mem.indexOf(u8, cmd, " node --name ") != null) {
                return self.real.runner().run(self.real.runner().ptr, alloc, name, argv);
            }
            return self.saved.runner().run(self.saved.runner().ptr, alloc, name, argv);
        }
    };
    var hybrid: HybridRunner = .{ .saved = .{ .io = io, .dir = abs_root }, .real = .{ .io = io } };
    const code = try store.generateCode(io);
    const fp = store.codeFingerprint(&code);
    const fp_str = store.formatFingerprint(&fp);

    const fail_cfg = try std.fs.path.join(a, &.{ abs_root, "fail-coord", "cluster.json" });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "spark-2.local", "--code", &code, "--fingerprint", &fp_str, "--name", "spark-2", "--local-name", "spark-1", "--local-host", "spark-1.local", "--backend", "cuda", "--gpu-limit-gb", "100", "--bin", fail_bin, "--config", fail_cfg })).code);
    var f_out: std.Io.Writer.Allocating = .init(a);
    var f_err: std.Io.Writer.Allocating = .init(a);
    const f_rc = try pair_up.upCmd(.{ .io = io, .a = a, .out = &f_out.writer, .err = &f_err.writer, .runner = .{ .ptr = &hybrid, .run = HybridRunner.run } }, &.{ "deepseek-v4.1", "--config", fail_cfg, "--mode", "disaggregated", "--transport", "tcp", "--probes", abs_root, "--json" });
    try std.testing.expectEqual(@as(u8, 1), f_rc);
    try std.testing.expect(has(f_err.written(), "exit 42"));
    const f_doc = try std.json.parseFromSlice(std.json.Value, a, f_out.written(), .{});
    try std.testing.expect(!f_doc.value.object.get("coordinator_started").?.bool);

    const ok_cfg = try std.fs.path.join(a, &.{ abs_root, "ok-coord", "cluster.json" });
    try std.testing.expectEqual(@as(u8, 0), (try runCli(a, &.{ "cluster", "pair", "spark-2.local", "--code", &code, "--fingerprint", &fp_str, "--name", "spark-2", "--local-name", "spark-1", "--local-host", "spark-1.local", "--backend", "cuda", "--gpu-limit-gb", "100", "--bin", ok_bin, "--config", ok_cfg })).code);
    var o_out: std.Io.Writer.Allocating = .init(a);
    var o_err: std.Io.Writer.Allocating = .init(a);
    const o_rc = try pair_up.upCmd(.{ .io = io, .a = a, .out = &o_out.writer, .err = &o_err.writer, .runner = .{ .ptr = &hybrid, .run = HybridRunner.run } }, &.{ "deepseek-v4.1", "--config", ok_cfg, "--mode", "disaggregated", "--transport", "tcp", "--probes", abs_root, "--json" });
    if (o_rc != 0) std.debug.print("{s}{s}", .{ o_out.written(), o_err.written() });
    try std.testing.expectEqual(@as(u8, 0), o_rc);
    const o_doc = try std.json.parseFromSlice(std.json.Value, a, o_out.written(), .{});
    try std.testing.expect(o_doc.value.object.get("coordinator_started").?.bool);
    const pid: i32 = @intCast(o_doc.value.object.get("coordinator_pid").?.integer);
    try std.testing.expect(pid > 0);
    _ = platform.c.kill(pid, platform.c.SIG.TERM);
}

test {
    _ = @import("pair_plan_test.zig");
    _ = @import("pair_exchange_test.zig");
}
