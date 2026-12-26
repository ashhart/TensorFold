//! Request-local PreCogKV splice and native capture JSON field validator for chat completions.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const json = @import("json");
const api = @import("engine_api");
const errors = @import("errors.zig");
const Cx = errors.Cx;

const max_name_len: usize = 255;
const all_flags: u32 = 0x7;

/// True when `name` is a single safe basename with no path separators, NULs, or parent refs.
pub fn isSafeBasename(name: []const u8) bool {
    if (name.len == 0 or name.len > max_name_len) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |c| {
        if (c == '/' or c == '\\' or c == 0) return false;
    }
    return true;
}

fn nonNull(f: json.Value, key: []const u8) ?json.Value {
    const v = f.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn parseName(cx: *Cx, v: json.Value, key: []const u8) errors.Refused![]const u8 {
    if (v != .string) return cx.fail(.request, "{s} must be a file name string", .{key});
    if (!isSafeBasename(v.string)) {
        return cx.fail(.request, "{s} must be a basename without '/', '\\', or '..'", .{key});
    }
    return v.string;
}

fn parseU32(cx: *Cx, v: json.Value, key: []const u8, min_val: u32) errors.Refused!u32 {
    const max_u32 = std.math.maxInt(u32);
    const raw = (if (v == .bool) null else v.int64()) orelse {
        return cx.fail(.request, "{s} must be a whole number in [{d}, {d}]", .{ key, min_val, max_u32 });
    };
    const n = std.math.cast(u32, raw) orelse {
        return cx.fail(.request, "{s} must be a whole number in [{d}, {d}]", .{ key, min_val, max_u32 });
    };
    if (n < min_val) {
        return cx.fail(.request, "{s} must be at least {d}", .{ key, min_val });
    }
    return n;
}

/// Validate and populate `request.external_splice`, returning HTTP 400 on invalid or disabled use.
pub fn apply(
    allowed_dir: ?[]const u8,
    supported: bool,
    cx: *Cx,
    f: json.Value,
    request: *api.Request,
) errors.Refused!void {
    const splice_v = nonNull(f, "precog_splice_path");
    const cap_v = nonNull(f, "precog_capture_path");
    const begin_v = nonNull(f, "precog_capture_begin");
    const cnt_v = nonNull(f, "precog_capture_cnt");
    const flags_v = nonNull(f, "precog_capture_flags");
    if (splice_v == null and cap_v == null and begin_v == null and cnt_v == null and flags_v == null) return;

    if (!supported) {
        return cx.fail(.request, "precog splice/capture is not supported by this engine", .{});
    }
    const dir = allowed_dir orelse {
        return cx.fail(.request, "precog splice/capture is disabled; start the server with --precog-dir DIR", .{});
    };
    if (dir.len == 0) {
        return cx.fail(.request, "precog splice/capture is disabled; start the server with --precog-dir DIR", .{});
    }
    if (request.images.len > 0 or request.audios.len > 0) {
        return cx.fail(.request, "precog splice/capture does not support image, video, or audio inputs", .{});
    }
    if (request.handoff != null) {
        return cx.fail(.request, "precog splice/capture cannot be combined with mcdma_handoff", .{});
    }
    if (splice_v != null and cap_v != null) {
        return cx.fail(.request, "precog_splice_path and precog_capture_path cannot be combined", .{});
    }
    if (cap_v == null and (begin_v != null or cnt_v != null or flags_v != null)) {
        return cx.fail(.request, "precog_capture_begin/cnt/flags require precog_capture_path", .{});
    }

    if (splice_v) |v| {
        request.external_splice = .{
            .dir = dir,
            .splice_name = try parseName(cx, v, "precog_splice_path"),
        };
        return;
    }

    const cap_name = try parseName(cx, cap_v.?, "precog_capture_path");
    const begin: u32 = if (begin_v) |v| try parseU32(cx, v, "precog_capture_begin", 0) else 0;
    const cnt_raw = cnt_v orelse {
        return cx.fail(.request, "precog_capture_path requires precog_capture_cnt >= 1", .{});
    };
    const cnt: u32 = try parseU32(cx, cnt_raw, "precog_capture_cnt", 1);
    const flags: ?u32 = if (flags_v) |v| blk: {
        const fl = try parseU32(cx, v, "precog_capture_flags", 0);
        if ((fl & ~all_flags) != 0) {
            return cx.fail(.request, "precog_capture_flags contains unknown flag bits", .{});
        }
        break :blk fl;
    } else null;

    const cap_end: u64 = @as(u64, begin) + @as(u64, cnt);
    if (cap_end == 0 or cap_end >= request.prompt.len) {
        return cx.fail(.request, "precog_capture_begin + precog_capture_cnt must be less than prompt length", .{});
    }
    request.external_splice = .{
        .dir = dir,
        .capture_name = cap_name,
        .capture_begin = begin,
        .capture_cnt = cnt,
        .capture_flags = flags,
    };
}

/// True when `dir` opens as an accessible directory.
pub fn checkDir(dir: []const u8) bool {
    if (dir.len == 0 or dir.len >= 1024) return false;
    if (std.mem.indexOfScalar(u8, dir, 0) != null) return false;
    if (comptime builtin.os.tag == .windows) return false;
    var buf: [1024]u8 = undefined;
    @memcpy(buf[0..dir.len], dir);
    buf[dir.len] = 0;
    var flags: std.posix.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true };
    if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;
    const fd = platform.c.open(buf[0..dir.len :0], flags, @as(platform.c.mode_t, 0));
    if (fd < 0) return false;
    _ = platform.c.close(fd);
    return true;
}

/// Startup refusal when `--precog-dir` is passed to an engine that does not support external splice.
pub fn startupRefusal(dir: ?[]const u8, supported: bool) ?[]const u8 {
    if (dir != null and !supported) {
        return "--precog-dir is only supported on single-Mac Flash Next Metal engines";
    }
    return null;
}

/// Print startup refusal and return false when `--precog-dir` is unsupported or inaccessible.
pub fn admitStartup(dir: ?[]const u8, supported: bool) bool {
    if (startupRefusal(dir, supported)) |why| {
        std.debug.print("tensorfold: {s}\n", .{why});
        return false;
    }
    if (dir) |d| if (!checkDir(d)) {
        std.debug.print("tensorfold: --precog-dir '{s}' is not an accessible directory\n", .{d});
        return false;
    };
    return true;
}

test "precog_param: absent fields succeed without enabling external_splice" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    var req: api.Request = .{ .prompt = &.{ 1, 2, 3, 4 }, .max_tokens = 8 };
    try apply(null, false, &cx, (try json.parse(cx.a, "{}")).ok, &req);
    try std.testing.expect(!req.external_splice.active());
}

test "precog_param: refuses disabled server, unsupported engine, overflow, wrong types, and bad paths" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const prompt: [1024]u32 = @splat(1);
    var req: api.Request = .{ .prompt = &prompt, .max_tokens = 8 };

    // Unsupported engine and missing --precog-dir return HTTP 400.
    const sample_json = (try json.parse(cx.a, "{\"precog_splice_path\":\"a.pckv\"}")).ok;
    try std.testing.expectError(error.Refused, apply("/var/pckv", false, &cx, sample_json, &req));
    try std.testing.expectEqual(@as(u16, 400), cx.status());
    try std.testing.expectError(error.Refused, apply(null, true, &cx, sample_json, &req));
    try std.testing.expectEqual(@as(u16, 400), cx.status());
    try std.testing.expect(startupRefusal("/var/pckv", false) != null);
    try std.testing.expect(startupRefusal("/var/pckv", true) == null);
    try std.testing.expect(startupRefusal(null, false) == null);

    // Combining with mcdma_handoff is refused with HTTP 400.
    req = .{ .prompt = &prompt, .max_tokens = 8, .handoff = .{ .id = @splat(1), .transport = .mcdma } };
    try std.testing.expectError(error.Refused, apply("/var/pckv", true, &cx, sample_json, &req));
    try std.testing.expectEqual(@as(u16, 400), cx.status());

    // Combining with image inputs is refused with HTTP 400 for both splice and capture.
    const one_img: []const api.Image = &.{.{ .pixels = &.{0}, .gh = 1, .gw = 1, .at = 4, .tokens = 1 }};
    req = .{ .prompt = &prompt, .max_tokens = 8, .images = one_img };
    cx = .{ .a = arena.allocator() };
    try std.testing.expectError(error.Refused, apply("/var/pckv", true, &cx, sample_json, &req));
    try std.testing.expectEqual(@as(u16, 400), cx.status());
    const cap_json = (try json.parse(
        cx.a,
        "{\"precog_capture_path\":\"c.pckv\",\"precog_capture_cnt\":16}",
    )).ok;
    cx = .{ .a = arena.allocator() };
    try std.testing.expectError(error.Refused, apply("/var/pckv", true, &cx, cap_json, &req));
    try std.testing.expectEqual(@as(u16, 400), cx.status());

    // Overflowing u32, negative, float, bool, string, path traversal, and range errors all return 400.
    const bad_bodies = [_][]const u8{
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_begin\":4294967296,\"precog_capture_cnt\":1}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_begin\":-1,\"precog_capture_cnt\":1}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_cnt\":4294967296}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_cnt\":0}",
        "{\"precog_capture_path\":\"cap.pckv\"}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_cnt\":1,\"precog_capture_flags\":4294967296}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_cnt\":1,\"precog_capture_flags\":8}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_cnt\":\"10\"}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_cnt\":1.5}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_cnt\":true}",
        "{\"precog_splice_path\":123}",
        "{\"precog_splice_path\":\"\"}",
        "{\"precog_splice_path\":\"/tmp/x.pckv\"}",
        "{\"precog_splice_path\":\"../x.pckv\"}",
        "{\"precog_splice_path\":\"a/b.pckv\"}",
        "{\"precog_splice_path\":\"..\"}",
        "{\"precog_splice_path\":\".\"}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_begin\":1023,\"precog_capture_cnt\":1}",
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_begin\":4294967295,\"precog_capture_cnt\":10}",
        "{\"precog_splice_path\":\"a.pckv\",\"precog_capture_path\":\"b.pckv\",\"precog_capture_cnt\":1}",
        "{\"precog_capture_begin\":16}",
    };
    for (bad_bodies) |body| {
        cx = .{ .a = arena.allocator() };
        req = .{ .prompt = &prompt, .max_tokens = 8 };
        const parsed = (try json.parse(cx.a, body)).ok;
        try std.testing.expectError(error.Refused, apply("/var/pckv", true, &cx, parsed, &req));
        try std.testing.expectEqual(@as(u16, 400), cx.status());
    }
}

test "precog_param: accepts valid basename splice and capture requests" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const prompt: [1024]u32 = @splat(1);
    var req: api.Request = .{ .prompt = &prompt, .max_tokens = 8 };

    const sp_body = (try json.parse(cx.a, "{\"precog_splice_path\":\"sample.pckv\"}")).ok;
    try apply("/var/pckv", true, &cx, sp_body, &req);
    try std.testing.expectEqualStrings("/var/pckv", req.external_splice.dir);
    try std.testing.expectEqualStrings("sample.pckv", req.external_splice.splice_name);

    req = .{ .prompt = &prompt, .max_tokens = 8 };
    const cap_raw =
        "{\"precog_capture_path\":\"cap.pckv\",\"precog_capture_begin\":64," ++
        "\"precog_capture_cnt\":512,\"precog_capture_flags\":7}";
    try apply("/var/pckv", true, &cx, (try json.parse(cx.a, cap_raw)).ok, &req);
    try std.testing.expectEqualStrings("/var/pckv", req.external_splice.dir);
    try std.testing.expectEqualStrings("cap.pckv", req.external_splice.capture_name);
    try std.testing.expectEqual(@as(u32, 64), req.external_splice.capture_begin);
    try std.testing.expectEqual(@as(u32, 512), req.external_splice.capture_cnt);
    try std.testing.expectEqual(@as(?u32, 7), req.external_splice.capture_flags);
}

test "precog_param: startup directory check accepts dirs and rejects missing paths or files" {
    if (comptime builtin.os.tag == .windows) return;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    try std.testing.expect(checkDir(dir));
    try std.testing.expect(admitStartup(dir, true));
    try std.testing.expect(admitStartup(null, false));
    try std.testing.expect(!admitStartup(dir, false));
    try std.testing.expect(!checkDir(""));

    var missing_buf: [1024]u8 = undefined;
    const missing = try std.fmt.bufPrint(&missing_buf, "{s}/does-not-exist", .{dir});
    try std.testing.expect(!checkDir(missing));
    try std.testing.expect(!admitStartup(missing, true));

    const f = try tmp.dir.createFile(std.testing.io, "plain.txt", .{});
    f.close(std.testing.io);
    var file_buf: [1024]u8 = undefined;
    const file_path = try std.fmt.bufPrint(&file_buf, "{s}/plain.txt", .{dir});
    try std.testing.expect(!checkDir(file_path));
    try std.testing.expect(!admitStartup(file_path, true));
}
