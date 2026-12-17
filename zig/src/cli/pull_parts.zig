//! Large files share a piece queue; each finished piece leaves a marker so a restart fetches the rest.
const std = @import("std");
const Allocator = std.mem.Allocator;
const cancellation = @import("pull_cancel.zig");
const Auth = @import("pull_auth.zig").Auth;
const Status = @import("pull_progress.zig").Status;

/// Files at least this large come down in pieces.
pub const threshold: u64 = 64 << 20;
/// The bytes one request asks for.
pub const piece: u64 = 32 << 20;
/// Maximum file size admitted for ranged piece fetches (256 GiB).
pub const max_file_size: u64 = 256 << 30;
/// Upper bound on piece markers per file and across a single fetch call.
pub const max_pieces_per_file: u64 = 16_384;
pub const max_total_pieces: usize = 65_536;
pub const workers = 16;
const attempts = 5;

/// One file: where its bytes come from, where they land, and how many there are.
pub const File = struct { url: []const u8, path: []const u8, size: u64 };

const Piece = struct { file: usize, first: u64, end: u64, marker: []const u8 };

/// How many pieces of `bytes` each a file of `size` takes (overflow-safe; 0 when `bytes == 0`).
pub fn count(size: u64, bytes: u64) u64 {
    if (bytes == 0) return 0;
    if (size == 0) return 1;
    return 1 + (size - 1) / bytes;
}

/// Validates file size and piece size bounds before creating files or piece markers.
pub fn checkedCount(size: u64, bytes: u64) !u64 {
    if (bytes == 0) return error.InvalidPieceSize;
    if (size > max_file_size) return error.FileTooLarge;
    const n = count(size, bytes);
    if (n > max_pieces_per_file) return error.TooManyPieces;
    return n;
}

fn marker(a: Allocator, path: []const u8, i: u64) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}.part{d}", .{ path, i });
}

const Shared = struct {
    io: std.Io,
    auth: Auth,
    files: []const File,
    handles: []const std.Io.File,
    todo: []const Piece,
    bodies: []Auth.Body,
    next: std.atomic.Value(usize) = .init(0),
    bytes: std.atomic.Value(u64) = .init(0),
    running: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
};

fn openPartNoFollow(io: std.Io, path: []const u8) !std.Io.File {
    const w = std.Io.Dir.cwd();
    if (w.createFile(io, path, .{ .read = true, .exclusive = true })) |created| {
        return created;
    } else |err| switch (err) {
        error.PathAlreadyExists => {},
        else => return err,
    }
    const file = w.openFile(io, path, .{ .mode = .read_write, .follow_symlinks = false, .allow_directory = false }) catch |err| switch (err) {
        error.SymLinkLoop => return error.SymlinkEscape,
        else => return err,
    };
    errdefer file.close(io);
    const st = try file.stat(io);
    if (st.kind == .sym_link) return error.SymlinkEscape;
    if (st.kind != .file) return error.NotAFile;
    return file;
}

/// `files` as `bytes`-sized pieces over up to 16 connections; error.RangeUnsupported when a range gets the whole file.
pub fn fetch(a: Allocator, io: std.Io, files: []const File, bytes: u64, auth: Auth, progress: ?*Status) !void {
    try cancellation.check(io);
    var planned_pieces: usize = 0;
    for (files) |f| {
        const n_pieces = try checkedCount(f.size, bytes);
        planned_pieces = std.math.add(usize, planned_pieces, @intCast(n_pieces)) catch return error.TooManyPieces;
        if (planned_pieces > max_total_pieces) return error.TooManyPieces;
    }
    const w = std.Io.Dir.cwd();
    const handles = try a.alloc(std.Io.File, files.len);
    defer a.free(handles);
    var opened: usize = 0;
    defer for (handles[0..opened]) |h| h.close(io);
    var todo: std.ArrayList(Piece) = .empty;
    defer {
        for (todo.items) |p| a.free(p.marker);
        todo.deinit(a);
    }
    var left: u64 = 0;
    const bodies = try a.alloc(Auth.Body, files.len);
    defer a.free(bodies);
    for (bodies) |*body| body.* = .init(auth);
    defer for (bodies) |*body| body.deinit(std.heap.page_allocator);
    for (files, 0..) |f, k| {
        const n_pieces = try checkedCount(f.size, bytes);
        handles[k] = try openPartNoFollow(io, f.path);
        opened += 1;
        try handles[k].setLength(io, f.size);
        for (0..@intCast(n_pieces)) |i| {
            const m = try marker(a, f.path, i);
            if (auth.bearer == null) if (w.access(io, m, .{})) |_| {
                a.free(m);
                continue;
            } else |_| {};
            errdefer a.free(m);
            const first = std.math.mul(u64, @intCast(i), bytes) catch return error.TooManyPieces;
            const next_end = std.math.add(u64, first, bytes) catch f.size;
            const end = @min(f.size, next_end);
            try todo.append(a, .{ .file = k, .first = first, .end = end, .marker = m });
            left = std.math.add(u64, left, end - first) catch return error.FileTooLarge;
        }
    }
    var s: Shared = .{ .io = io, .auth = auth, .files = files, .handles = handles, .todo = todo.items, .bodies = bodies };
    var failures: [workers]?anyerror = @splat(null);
    var threads: [workers]std.Thread = undefined;
    const n = if (auth.bearer != null) @min(@as(usize, 1), todo.items.len) else @min(workers, todo.items.len);
    s.running.store(@intCast(n), .release);
    for (0..n) |i| threads[i] = std.Thread.spawn(.{}, worker, .{ &s, &failures[i] }) catch |e| {
        s.stop.store(true, .release);
        for (threads[0..i]) |t| t.join();
        return e;
    };
    const start = std.Io.Clock.awake.now(io).toNanoseconds();
    var shown = start;
    if (progress) |p| if (n > 0) p.update(0, left, 0);
    while (s.running.load(.acquire) > 0) {
        if (cancellation.requested()) s.stop.store(true, .release);
        std.Io.sleep(io, .fromMilliseconds(200), .awake) catch {};
        const now = std.Io.Clock.awake.now(io).toNanoseconds();
        if (progress == null or now - shown < 10 * std.time.ns_per_s) continue;
        shown = now;
        progress.?.update(s.bytes.load(.monotonic), left, now - start);
    }
    for (threads[0..n]) |t| t.join();
    try cancellation.check(io);
    for (failures[0..n]) |failure| if (failure) |e| {
        if (e == error.HubCredentialBody) {
            for (handles[0..opened]) |h| h.close(io);
            opened = 0;
            for (files) |f| discard(a, io, f, bytes);
        }
        return e;
    };
    finish(&s) catch |e| {
        if (e == error.HubCredentialBody) {
            for (handles[0..opened]) |h| h.close(io);
            opened = 0;
            for (files) |f| discard(a, io, f, bytes);
        }
        return e;
    };
    if (progress) |p| if (n > 0) p.update(left, left, std.Io.Clock.awake.now(io).toNanoseconds() - start);
    for (files) |f| for (0..count(f.size, bytes)) |i| {
        const m = try marker(a, f.path, i);
        defer a.free(m);
        w.deleteFile(io, m) catch {};
    };
}

/// Removes a file's bytes and piece markers, so the next fetch starts it over.
pub fn discard(a: Allocator, io: std.Io, f: File, bytes: u64) void {
    const w = std.Io.Dir.cwd();
    w.deleteFile(io, f.path) catch {};
    const n_pieces = checkedCount(f.size, bytes) catch return;
    for (0..@intCast(n_pieces)) |i| {
        const m = marker(a, f.path, i) catch continue;
        defer a.free(m);
        w.deleteFile(io, m) catch {};
    }
}

fn worker(s: *Shared, failure: *?anyerror) void {
    defer _ = s.running.fetchSub(1, .acq_rel);
    var client = @import("pull_http.zig").client(std.heap.page_allocator, s.io);
    defer client.deinit();
    while (!s.stop.load(.acquire)) {
        const i = s.next.fetchAdd(1, .monotonic);
        if (i >= s.todo.len) return;
        get(s, &client, s.todo[i]) catch |e| {
            failure.* = e;
            s.stop.store(true, .release);
            return;
        };
    }
}

/// One piece, resuming within it after a reset or stall; the marker goes down once every byte is written.
fn get(s: *Shared, client: *std.http.Client, p: Piece) !void {
    var done: u64 = 0;
    var last: anyerror = error.ReadFailed;
    for (0..attempts) |_| {
        try cancellation.check(s.io);
        range(s, client, p, &done) catch |e| {
            const stop_now = e == error.RangeUnsupported or e == error.HubDenied or
                e == error.HubRateLimited or e == error.HubCredentialBody;
            if (stop_now) return e;
            last = e;
            continue;
        };
        try std.Io.Dir.cwd().writeFile(s.io, .{ .sub_path = p.marker, .data = "" });
        return;
    }
    return last;
}

fn range(s: *Shared, client: *std.http.Client, p: Piece, done: *u64) !void {
    const from = std.math.add(u64, p.first, done.*) catch return error.RangeUnsupported;
    if (from >= p.end) return;
    var range_buf: [64]u8 = undefined;
    const headers = [_]std.http.Header{.{ .name = "Range", .value = try std.fmt.bufPrint(&range_buf, "bytes={d}-{d}", .{ from, p.end - 1 }) }};
    var req: std.http.Client.Request = undefined;
    var redirect_buf: [8 << 10]u8 = undefined;
    var response = try s.auth.send(client, &req, .GET, try std.Uri.parse(s.files[p.file].url), .{ .extra_headers = &headers, .headers = .{ .accept_encoding = .{ .override = "identity" } } }, &redirect_buf);
    defer req.deinit();
    const status = response.head.status;
    if (status == .too_many_requests) return error.HubRateLimited;
    if (status == .unauthorized or status == .forbidden) return error.HubDenied;
    if (status == .ok) return error.RangeUnsupported;
    if (status != .partial_content) return error.HubStatus;
    if (startOf(response.head) != from) return error.RangeUnsupported;
    var reader_buf: [64 << 10]u8 = undefined;
    var r = response.reader(&reader_buf);
    var chunk: [256 << 10]u8 = undefined;
    while (p.first + done.* < p.end) {
        try cancellation.check(s.io);
        const want: usize = @intCast(@min(chunk.len, p.end - p.first - done.*));
        const n = r.readSliceShort(chunk[0..want]) catch return error.ReadFailed;
        if (n == 0) return error.ShortRange;
        if (s.auth.bearer == null) {
            try s.handles[p.file].writePositionalAll(s.io, chunk[0..n], p.first + done.*);
        } else {
            const body = &s.bodies[p.file];
            const held = body.buffered();
            const safe = try body.feed(std.heap.page_allocator, chunk[0..n]);
            if (safe.len > 0) {
                try s.handles[p.file].writePositionalAll(s.io, safe, p.first + done.* - @as(u64, @intCast(held)));
                body.commit(safe.len);
            }
        }
        done.* += n;
        _ = s.bytes.fetchAdd(n, .monotonic);
    }
}

fn finish(s: *Shared) !void {
    if (s.auth.bearer == null) return;
    for (s.files, s.handles, s.bodies) |f, file, *body| {
        const tail = try body.finish(std.heap.page_allocator);
        if (tail.len > f.size) return error.SizeMismatch;
        if (tail.len > 0) try file.writePositionalAll(s.io, tail, f.size - @as(u64, @intCast(tail.len)));
    }
}

/// The first byte a 206 says it carries (Content-Range: bytes FIRST-LAST/SIZE).
fn startOf(head: std.http.Client.Response.Head) ?u64 {
    var it = head.iterateHeaders();
    while (it.next()) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "content-range")) continue;
        const v = std.mem.trim(u8, h.value, " ");
        if (!std.mem.startsWith(u8, v, "bytes ")) return null;
        const dash = std.mem.indexOfScalar(u8, v, '-') orelse return null;
        return std.fmt.parseInt(u64, v[6..dash], 10) catch null;
    }
    return null;
}

/// The sha256 of `path`'s first `size` bytes.
pub fn digest(a: Allocator, io: std.Io, path: []const u8, size: u64) ![32]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const buf = try a.alloc(u8, 4 << 20);
    defer a.free(buf);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var at: u64 = 0;
    while (at < size) {
        const n = try file.readPositionalAll(io, buf[0..@intCast(@min(buf.len, size - at))], at);
        if (n == 0) return error.ShortFile;
        hash.update(buf[0..n]);
        at += n;
    }
    var out: [32]u8 = undefined;
    hash.final(&out);
    return out;
}

test "pieces cover every byte once" {
    try std.testing.expectEqual(@as(u64, 1), count(1, piece));
    try std.testing.expectEqual(@as(u64, 4), count(128 << 20, piece));
    try std.testing.expectEqual(@as(u64, 5), count((128 << 20) + 1, piece));
    try std.testing.expectEqual(@as(u64, 4), count(5000, 1250));
    try std.testing.expectEqual(@as(u64, 0), count(5000, 0));
    try std.testing.expectEqual(@as(u64, 1 + (std.math.maxInt(u64) - 1) / piece), count(std.math.maxInt(u64), piece));
}

test "security: ranged fetch rejects oversize files and excessive piece counts before touching disk" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const out_path = try std.fs.path.join(a, &.{ root, "huge.ranges" });
    try std.testing.expectError(error.InvalidPieceSize, checkedCount(1024, 0));
    try std.testing.expectError(error.FileTooLarge, fetch(a, io, &.{.{ .url = "http://127.0.0.1:1/x", .path = out_path, .size = max_file_size + 1 }}, piece, .{}, null));
    try std.testing.expectError(error.TooManyPieces, fetch(a, io, &.{.{ .url = "http://127.0.0.1:1/x", .path = out_path, .size = max_pieces_per_file + 1 }}, 1, .{}, null));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, out_path, .{}));
}
