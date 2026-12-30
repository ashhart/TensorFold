//! One hub file into the blob store: range resume, size and sha256 checks, retries and its snapshot link.
const std = @import("std");
const platform = @import("sys");
const hub = @import("hub.zig");
const route = @import("pull_route.zig");
const cancellation = @import("pull_cancel.zig");
const Allocator = std.mem.Allocator;
const Auth = @import("pull_auth.zig").Auth;

/// One file the hub's tree lists for the revision: LFS files carry their sha256, small files their git blob sha1.
pub const Entry = struct { path: []const u8, size: u64, sha256: ?[32]u8 = null, git_sha1: ?[20]u8 = null };

const attempts = 5;
/// Resumes after no-progress timeouts before pull gives up on a file.
pub const max_resumes = 3;

/// Percent-encodes each path segment for a Hub resolve URL, keeping `/` and RFC 3986 unreserved bytes.
pub fn encodeUrlPath(a: Allocator, path: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for (path) |ch| {
        if (std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '.' or ch == '_' or ch == '~' or ch == '/') {
            try out.append(a, ch);
        } else {
            try out.print(a, "%{X:0>2}", .{ch});
        }
    }
    return out.toOwnedSlice(a);
}

/// The blob's cache name, as huggingface_hub names it: the LFS sha256 or the git blob sha1 (fail closed if neither).
pub fn blobName(a: Allocator, e: Entry) ![]const u8 {
    if (!snapshotPathOk(e.path)) return error.SnapshotPath;
    if (e.sha256) |digest| return try std.fmt.allocPrint(a, "{s}", .{std.fmt.bytesToHex(digest, .lower)});
    if (e.git_sha1) |digest| return try std.fmt.allocPrint(a, "{s}", .{std.fmt.bytesToHex(digest, .lower)});
    return error.HubMissingDigest;
}

fn partialPath(a: Allocator, blobs_dir: []const u8, e: Entry) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}.incomplete", .{try std.fs.path.join(a, &.{ blobs_dir, try blobName(a, e) })});
}

fn openBlobsDir(io: std.Io, blobs_dir: []const u8) !std.Io.Dir {
    const dir = std.Io.Dir.cwd().openDir(io, blobs_dir, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.SymLinkLoop => return error.SymlinkEscape,
        error.NotDir => {
            if (std.Io.Dir.cwd().statFile(io, blobs_dir, .{ .follow_symlinks = false })) |st| {
                if (st.kind == .sym_link) return error.SymlinkEscape;
            } else |_| {}
            return error.NotDir;
        },
        else => return err,
    };
    errdefer dir.close(io);
    if (comptime @import("builtin").os.tag == .windows) if (dir.stat(io)) |st| {
        if (st.kind == .sym_link) return error.SymlinkEscape;
    } else |_| {};
    return dir;
}

fn checkPartialNoFollow(io: std.Io, dir: std.Io.Dir, name: []const u8) !?u64 {
    const st = dir.statFile(io, name, .{ .follow_symlinks = false }) catch |err| return if (err == error.FileNotFound) null else if (err == error.SymLinkLoop) error.SymlinkEscape else err;
    if (st.kind == .sym_link) return error.SymlinkEscape;
    return if (st.kind == .file) st.size else error.NotAFile;
}

fn openPartialNoFollow(io: std.Io, dir: std.Io.Dir, name: []const u8, restart: bool) !std.Io.File {
    if (restart) if (dir.createFile(io, name, .{ .read = true, .exclusive = true })) |created| return created else |err| if (err != error.PathAlreadyExists) return err;
    const file = dir.openFile(io, name, .{ .mode = .read_write, .follow_symlinks = false, .allow_directory = false }) catch |err| switch (err) {
        error.SymLinkLoop => return error.SymlinkEscape,
        error.FileNotFound => return dir.createFile(io, name, .{ .read = true, .exclusive = true }),
        else => return err,
    };
    errdefer file.close(io);
    const st = try file.stat(io);
    if (st.kind == .sym_link) return error.SymlinkEscape;
    if (st.kind != .file) return error.NotAFile;
    if (restart) try file.setLength(io, 0);
    return file;
}

fn partialHasCredential(a: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, auth: Auth) !bool {
    if (auth.bearer == null) return false;
    const file = dir.openFile(io, name, .{ .follow_symlinks = false, .allow_directory = false }) catch |err| return if (err == error.SymLinkLoop) error.SymlinkEscape else true;
    defer file.close(io);
    const st = file.stat(io) catch return true;
    if (st.kind == .sym_link) return error.SymlinkEscape;
    if (st.kind != .file) return true;
    var body: Auth.Body = .init(auth);
    defer body.deinit(a);
    var buf: [64 << 10]u8 = undefined;
    var off: u64 = 0;
    while (off < st.size) {
        const n = file.readPositionalAll(io, buf[0..@intCast(@min(buf.len, st.size - off))], off) catch return true;
        if (n == 0) break;
        const safe = body.feed(a, buf[0..n]) catch |err| return if (err == error.HubCredentialBody) true else err;
        body.commit(safe.len);
        off += n;
    }
    _ = body.finish(a) catch |err| return if (err == error.HubCredentialBody) true else err;
    return false;
}

/// `download` again after a reset or a short body, waiting longer each time; a sha256 mismatch starts over once.
pub fn downloadRetrying(a: Allocator, io: std.Io, client: *std.http.Client, auth: Auth, out: *std.Io.Writer, url: []const u8, blobs_dir: []const u8, e: Entry) ![]const u8 {
    var wait_ms: i64 = 250;
    var restarted = false;
    var attempt: u32 = 1;
    var resumes: u32 = 0;
    while (true) : (attempt += 1) {
        try cancellation.check(io);
        const stalls = route.stalls();
        if (download(a, io, client, auth, out, url, blobs_dir, e)) |name| return name else |err| {
            if (err == error.HubCredentialBody) std.Io.Dir.cwd().deleteFile(io, try partialPath(a, blobs_dir, e)) catch {};
            if (err == error.HubCredentialBody or err == error.Canceled) return err;
            if (err == error.SymlinkEscape or err == error.HubMissingDigest or err == error.SnapshotPath) return err;
            if (route.stalls() != stalls) { // no bytes within the stall timeout: resume from the .incomplete bytes now
                resumes += 1;
                if (resumes > max_resumes) return error.Stalled;
                attempt -= 1;
                continue;
            }
            if (attempt == attempts or err == error.HubDenied or (err == error.ShaMismatch and restarted)) return err;
            if (err == error.ShaMismatch) {
                restarted = true;
                std.Io.Dir.cwd().deleteFile(io, try partialPath(a, blobs_dir, e)) catch {};
            }
            std.Io.sleep(io, .fromMilliseconds(wait_ms), .awake) catch {};
            wait_ms *= 2;
        }
    }
}

/// Downloads one file into ``blobs`` with HTTP range resume, verifies size and sha256, and returns the blob name.
fn download(a: Allocator, io: std.Io, client: *std.http.Client, auth: Auth, out: *std.Io.Writer, url: []const u8, blobs_dir: []const u8, e: Entry) ![]const u8 {
    if (e.sha256 == null and e.git_sha1 == null) return error.HubMissingDigest;
    const final_name = try blobName(a, e);
    const partial_name = try std.fmt.allocPrint(a, "{s}.incomplete", .{final_name});
    var blobs = try openBlobsDir(io, blobs_dir);
    defer blobs.close(io);
    var resume_from: u64 = 0;
    if (try checkPartialNoFollow(io, blobs, partial_name)) |size| if (e.sha256 != null) {
        if (size == e.size and try recoverComplete(a, io, auth, out, blobs, partial_name, final_name, e)) return final_name;
        resume_from = size;
    };
    var restart = false;
    if (resume_from >= e.size) {
        resume_from = 0;
        restart = true;
    }
    if (resume_from > 0 and try partialHasCredential(a, io, blobs, partial_name, auth)) return error.HubCredentialBody;

    var headers: [1]std.http.Header = undefined;
    var range_buf: [32]u8 = undefined;
    var extra: []const std.http.Header = &.{};
    if (resume_from > 0) {
        const range = try std.fmt.bufPrint(&range_buf, "bytes={d}-", .{resume_from});
        headers[0] = .{ .name = "Range", .value = range };
        extra = &headers;
    }
    const uri = std.Uri.parse(url) catch return error.BadUrl;
    var req: std.http.Client.Request = undefined;
    var redirect_buf: [8 << 10]u8 = undefined;
    // the file's own bytes: sizes, digests and ranges count them
    var response = try auth.send(client, &req, .GET, uri, .{ .extra_headers = extra, .headers = .{ .accept_encoding = .{ .override = "identity" } } }, &redirect_buf);
    defer req.deinit();
    const status = response.head.status;
    if (status != .ok and status != .partial_content) return error.HubStatus;
    if (status == .partial_content and contentRangeStart(response.head) != resume_from) return error.HubStatus;
    if (resume_from > 0 and status != .partial_content) {
        restart = true; // the hub ignored the range; start over
        resume_from = 0;
    }
    if (resume_from == 0) restart = true;
    // Read access too: a resumed blob feeds its on-disk prefix into the same digest; never follow symlinks.
    const file = try openPartialNoFollow(io, blobs, partial_name, restart);
    defer file.close(io);
    var body: Auth.Body = .init(auth);
    defer body.deinit(a);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    const check_git = e.sha256 == null and e.git_sha1 != null;
    var git = std.crypto.hash.Sha1.init(.{}); // git's blob id: sha1 of "blob SIZE\0" and the bytes
    var git_head: [32]u8 = undefined;
    if (check_git) git.update(try std.fmt.bufPrint(&git_head, "blob {d}\x00", .{e.size}));
    if (resume_from > 0) {
        // Hash the on-disk prefix in chunks with the same digest, without allocating the whole file.
        var prefix_buf: [64 << 10]u8 = undefined;
        var at: u64 = 0;
        while (at < resume_from) {
            const want: usize = @intCast(@min(prefix_buf.len, resume_from - at));
            const read = file.readPositionalAll(io, prefix_buf[0..want], at) catch 0;
            if (read == 0) break;
            hash.update(prefix_buf[0..read]);
            const safe = try body.feed(a, prefix_buf[0..read]);
            body.commit(safe.len);
            at += read;
        }
    }
    var reader_buf: [64 << 10]u8 = undefined;
    var r = response.reader(&reader_buf);
    var chunk: [32 << 10]u8 = undefined;
    var offset = resume_from;
    while (true) {
        const prefix = r.buffered(); // persist progress before any underlying read can fail and advance
        for ([_][]const u8{prefix}) |bytes| {
            if (bytes.len > e.size - offset) return error.SizeMismatch;
            hash.update(bytes);
            if (check_git) git.update(bytes);
            try writeGuarded(a, io, file, &body, bytes, offset);
            offset += bytes.len;
        }
        r.toss(prefix.len);
        var vecs = [_][]u8{&chunk};
        const got = r.readVec(&vecs);
        const left = r.buffered();
        for ([_][]const u8{ chunk[0 .. got catch 0], left }) |bytes| {
            if (bytes.len > e.size - offset) return error.SizeMismatch;
            hash.update(bytes);
            if (check_git) git.update(bytes);
            try writeGuarded(a, io, file, &body, bytes, offset);
            offset += bytes.len;
        }
        r.toss(left.len);
        _ = got catch |err| switch (err) {
            error.EndOfStream => break,
            error.ReadFailed => return if (cancellation.requested()) error.Canceled else error.ReadFailed,
        };
    }
    const total = offset;
    if (total != e.size) return error.SizeMismatch;
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    if (e.sha256) |want| {
        if (!std.mem.eql(u8, &digest, &want)) return error.ShaMismatch;
    } else if (e.git_sha1) |want| {
        if (!std.mem.eql(u8, &git.finalResult(), &want)) return error.ShaMismatch;
    } else return error.HubMissingDigest;
    const tail = try body.finish(a);
    if (tail.len > 0) {
        try file.writePositionalAll(io, tail, total - @as(u64, @intCast(tail.len)));
        body.commit(tail.len);
    }
    try file.setLength(io, total);
    try publishBlob(io, out, blobs, file, partial_name, final_name, e);
    return final_name;
}
/// A prior pull can stop after writing the last byte and before publishing the blob; never follow symlinks.
fn recoverComplete(a: Allocator, io: std.Io, auth: Auth, out: *std.Io.Writer, blobs: std.Io.Dir, partial: []const u8, final: []const u8, e: Entry) !bool {
    const file = blobs.openFile(io, partial, .{ .mode = .read_write, .follow_symlinks = false, .allow_directory = false }) catch |err| return if (err == error.SymLinkLoop) error.SymlinkEscape else false;
    defer file.close(io);
    const st = file.stat(io) catch return false;
    if (st.kind == .sym_link) return error.SymlinkEscape;
    if (st.kind != .file or st.size != e.size or !(matchesFile(io, file, e) catch false)) return false;
    if (try partialHasCredential(a, io, blobs, partial, auth)) return error.HubCredentialBody;
    try publishBlob(io, out, blobs, file, partial, final, e);
    return true;
}
fn publishBlob(io: std.Io, out: *std.Io.Writer, blobs: std.Io.Dir, file: std.Io.File, partial: []const u8, final: []const u8, e: Entry) !void {
    file.sync(io) catch {};
    try blobs.rename(partial, blobs, final, io);
    try out.print("  {s}: {d:.2} MiB\n", .{ e.path, @as(f64, @floatFromInt(e.size)) / (1 << 20) });
}

/// The first byte a 206 says it carries (Content-Range: bytes FIRST-LAST/SIZE).
fn contentRangeStart(head: std.http.Client.Response.Head) ?u64 {
    var found: ?u64 = null;
    var it = head.iterateHeaders();
    while (it.next()) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "content-range")) continue;
        if (found != null) return null;
        const v = std.mem.trim(u8, h.value, " \t");
        if (!std.mem.startsWith(u8, v, "bytes ")) return null;
        const rest = std.mem.trimStart(u8, v[6..], " \t");
        const dash = std.mem.indexOfScalar(u8, rest, '-') orelse return null;
        const start_s = rest[0..dash];
        if (start_s.len == 0) return null;
        for (start_s) |ch| if (!std.ascii.isDigit(ch)) return null;
        found = std.fmt.parseInt(u64, start_s, 10) catch return null;
    }
    return found;
}

/// Write only the proven-safe prefix, retaining ambiguous bytes at `offset - held` until later input.
fn writeGuarded(a: Allocator, io: std.Io, file: std.Io.File, body: *Auth.Body, bytes: []const u8, offset: u64) !void {
    if (body.auth.bearer == null) return file.writePositionalAll(io, bytes, offset);
    const held = body.buffered();
    const safe = try body.feed(a, bytes);
    if (safe.len == 0) return;
    try file.writePositionalAll(io, safe, offset - @as(u64, @intCast(held)));
    body.commit(safe.len);
}

/// Whether an existing cached blob still has the digest and byte count the hub advertised.
pub fn cachedMatches(io: std.Io, path: []const u8, e: Entry) !bool {
    if (e.sha256 == null and e.git_sha1 == null) return false;
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .follow_symlinks = false, .allow_directory = false }) catch |err| return if (err == error.SymLinkLoop) error.SymlinkEscape else err;
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind == .sym_link) return error.SymlinkEscape;
    if (st.kind != .file or st.size != e.size) return false;
    return matchesFile(io, file, e);
}
fn matchesFile(io: std.Io, file: std.Io.File, e: Entry) !bool {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var git = std.crypto.hash.Sha1.init(.{});
    var git_head: [32]u8 = undefined;
    if (e.git_sha1 != null) git.update(try std.fmt.bufPrint(&git_head, "blob {d}\x00", .{e.size}));
    var buf: [64 << 10]u8 = undefined;
    var at: u64 = 0;
    while (at < e.size) {
        const n = try file.readPositionalAll(io, buf[0..@intCast(@min(buf.len, e.size - at))], at);
        if (n == 0) return false;
        hash.update(buf[0..n]);
        if (e.git_sha1 != null) git.update(buf[0..n]);
        at += n;
    }
    if (e.sha256) |want| {
        var got: [32]u8 = undefined;
        hash.final(&got);
        return std.mem.eql(u8, &got, &want);
    }
    if (e.git_sha1) |want| return std.mem.eql(u8, &git.finalResult(), &want);
    return false;
}

pub fn fileStat(io: std.Io, path: []const u8) !u64 {
    const st = try std.Io.Dir.cwd().statFile(io, path, .{});
    return st.size;
}

/// Full case-folding expansion for code points APFS folds into ASCII letters, or empty for HFS+ ignorables.
fn foldAscii(cp: u21) ?[]const u8 {
    return switch (cp) {
        0x017f => "s",
        0x212a => "k",
        0x00df, 0x1e9e => "ss",
        0xfb00 => "ff",
        0xfb01 => "fi",
        0xfb02 => "fl",
        0xfb03 => "ffi",
        0xfb04 => "ffl",
        0xfb05, 0xfb06 => "st",
        0x200c...0x200f, 0x202a...0x202e, 0x206a...0x206f, 0xfeff => "",
        else => null,
    };
}

/// Whether `c` folds to an empty, trailing-dot/space or TensorFold-reserved component on APFS/HFS+.
fn reservedComponent(c: []const u8) bool {
    const view = std.unicode.Utf8View.init(c) catch return true;
    const pref_want = ".tensorfold";
    const suff_want = ".tensorfold-rollback";
    var pref: [pref_want.len]u8 = undefined;
    var pref_len: usize = 0;
    var suff: [suff_want.len]u8 = undefined;
    var total: usize = 0;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        var single_buf: [1]u8 = undefined;
        const chunk: []const u8 = if (cp < 0x80) blk: {
            single_buf[0] = std.ascii.toLower(@intCast(cp));
            break :blk &single_buf;
        } else if (foldAscii(cp)) |exp| exp else blk: {
            single_buf[0] = 0xff;
            break :blk &single_buf;
        };
        for (chunk) |b| {
            if (pref_len < pref.len) {
                pref[pref_len] = b;
                pref_len += 1;
            }
            suff[total % suff.len] = b;
            total += 1;
        }
    }
    if (total == 0) return true;
    const last = suff[(total - 1) % suff.len];
    if (last == '.' or last == ' ') return true;
    if (pref_len == pref_want.len and std.mem.eql(u8, &pref, pref_want)) return true;
    if (total >= suff_want.len) {
        var matched = true;
        for (0..suff_want.len) |j| if (suff[(total - suff_want.len + j) % suff.len] != suff_want[j]) {
            matched = false;
            break;
        };
        if (matched) return true;
    }
    return false;
}

/// Case-folded form of `path` matching APFS ASCII-target expansions and HFS+ ignorables.
pub fn foldedPath(a: Allocator, path: []const u8) ![]u8 {
    const view = std.unicode.Utf8View.init(path) catch return error.InvalidUtf8;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (cp < 0x80) {
            try out.append(a, std.ascii.toLower(@intCast(cp)));
        } else if (foldAscii(cp)) |exp| {
            try out.appendSlice(a, exp);
        } else {
            var enc: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &enc) catch return error.InvalidUtf8;
            try out.appendSlice(a, enc[0..n]);
        }
    }
    return out.toOwnedSlice(a);
}

/// A snapshot's path a hub tree names: relative, and no traversal segments.
pub fn snapshotPathOk(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/') return false;
    if (std.mem.indexOfAny(u8, path, "\\:\x00") != null) return false;
    if (comptime @import("builtin").os.tag == .windows) {
        if (std.mem.indexOfAny(u8, path, "?*\"<>|") != null) return false;
    }
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |c| {
        if (c.len == 0 or c[c.len - 1] == '.' or c[c.len - 1] == ' ') return false;
        if (std.mem.eql(u8, c, ".") or std.mem.eql(u8, c, "..")) return false;
        // TensorFold's own names in a model folder (snapshot, save marker, put-back copies) never come from a hub
        if (reservedComponent(c)) return false;
    }
    return true;
}

/// The snapshot's path points at the blob, the way huggingface_hub's cache links them.
pub fn linkIntoSnapshot(a: Allocator, io: std.Io, snapshot_dir: []const u8, path: []const u8, blob_name: []const u8) !void {
    if (!snapshotPathOk(path)) return error.SnapshotPath;
    if (!snapshotPathOk(blob_name) or std.mem.indexOfScalar(u8, blob_name, '/') != null) return error.SnapshotPath;
    const link_path = try std.fs.path.join(a, &.{ snapshot_dir, path });
    if (std.fs.path.dirname(link_path)) |parent| try hub.ensureDirPath(io, parent);
    std.Io.Dir.cwd().deleteFile(io, link_path) catch {};
    var target: std.ArrayList(u8) = .empty;
    defer target.deinit(a);
    for (0..2 + std.mem.count(u8, path, "/")) |_| try target.appendSlice(a, "../");
    try target.appendSlice(a, "blobs/");
    try target.appendSlice(a, blob_name);
    if (comptime @import("builtin").os.tag != .windows) {
        const repo_dir = std.fs.path.dirname(std.fs.path.dirname(snapshot_dir) orelse return error.SymLinkFailed) orelse return error.SymLinkFailed;
        const repo = try std.Io.Dir.cwd().realPathFileAlloc(io, repo_dir, a);
        defer a.free(repo);
        const parent = try std.Io.Dir.cwd().realPathFileAlloc(io, std.fs.path.dirname(link_path).?, a);
        defer a.free(parent);
        const expected = try std.fs.path.join(a, &.{ repo, "blobs", blob_name });
        defer a.free(expected);
        const reached = try std.fs.path.resolve(a, &.{ parent, target.items });
        defer a.free(reached);
        if (!std.mem.eql(u8, reached, expected)) {
            const blob = try std.Io.Dir.cwd().realPathFileAlloc(io, expected, a);
            defer a.free(blob);
            const corrected = try std.fs.path.relativeAlloc(a, "/", null, parent, blob);
            defer a.free(corrected);
            target.clearRetainingCapacity();
            try target.appendSlice(a, corrected);
        }
    }
    std.Io.Dir.cwd().symLink(io, target.items, link_path, .{}) catch |err| {
        // Windows grants symlinks only with Developer Mode or elevation: a hard link to the blob costs no space
        if (@import("builtin").os.tag != .windows) {
            std.log.err("cannot link {s} to its blob: {t}", .{ link_path, err });
            return error.SymLinkFailed;
        }
        const repo_dir = std.fs.path.dirname(std.fs.path.dirname(snapshot_dir) orelse return error.SymLinkFailed) orelse return error.SymLinkFailed;
        const blob = try std.fs.path.joinZ(a, &.{ repo_dir, "blobs", blob_name });
        const linked = try a.dupeSentinel(u8, link_path, 0);
        _ = platform.c.unlink(linked); // the refused symlink can leave an empty file behind
        if (platform.c.link(blob, linked) != 0) {
            std.log.err("cannot link {s} to its blob: {t}", .{ link_path, platform.c.errno(-1) });
            return error.SymLinkFailed;
        }
    };
}

test "a hub tree path stays inside the snapshot: relative, without . or .. segments" {
    for ([_][]const u8{ "config.json", "deep/nested/model.1-of-2.safetensors", "a..b/c" }) |p| try std.testing.expect(snapshotPathOk(p));
    for ([_][]const u8{ "", "/etc/passwd", "../outside", "a/../b", "./a", "a/." }) |p| try std.testing.expect(!snapshotPathOk(p));
}

test "security: remote snapshot paths are portable and cannot escape on Windows" {
    for ([_][]const u8{
        "..\\outside",        "deep\\..\\outside", "C:/outside",       "C:outside",       "\\\\host\\share\\file",
        "config.json:stream", "a\x00b",            "deep/.. /outside", "deep/../outside", "deep//weights",
        "deep/weights/",
    }) |path| {
        try std.testing.expect(!snapshotPathOk(path));
    }
}

test "security: a hub repository cannot plant TensorFold's own snapshot, marker or put-back files" {
    const planted = [_][]const u8{
        ".tensorfold-original/SHA256SUMS",          ".tensorfold-original/graphs",
        ".tensorfold-original.partial/config.json", ".tensorfold-save-pending",
        "config.json.tensorfold-rollback",          "nested/.TensorFold-Original/graphs",
        ".tensorfold-benchmark/run.json",           ".TENSORFOLD-SAVE-PENDING",
        ".ten\u{17f}orfold-save-pending",           ".ten\u{17f}orfold-original/SHA256SUMS",
        "config.json.ten\u{17f}orfold-rollback",    "config.json.tensorfold-rollbac\u{212a}",
        ".tensorfold\u{200c}-save-pending",
    };
    for (planted) |path| try std.testing.expect(!snapshotPathOk(path));
    for ([_][]const u8{
        ".gitattributes",            "tensorfold/config.json", "model.tensorfold.safetensors",
        "a.tensorfold-rollback.txt", "r\u{e9}sum\u{e9}.txt",   "notes/\u{17f}ample.txt",
    }) |path| {
        try std.testing.expect(snapshotPathOk(path));
    }
}

test "security: unsafe paths are refused before creating a blob name" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "..\\outside", "C:/outside", "config.json:stream" }) |path| {
        if (blobName(a, .{ .path = path, .size = 0 })) |name| {
            a.free(name);
            return error.UnsafeBlobNameAccepted;
        } else |err| try std.testing.expectEqual(error.SnapshotPath, err);
    }
}

test "security: nested snapshot links resolve to the verified blob" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "repo/blobs");
    try tmp.dir.createDirPath(io, "repo/snapshots/revision");
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/blobs/verified", .data = "verified content" });
    const snapshot = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/repo/snapshots/revision", .{tmp.sub_path});
    const paths = [_][]const u8{ "config.json", "deep/tokenizer.json", "deep/nested/weights.safetensors" };
    const targets = [_][]const u8{ "../../blobs/verified", "../../../blobs/verified", "../../../../blobs/verified" };
    for (paths, targets) |path, target| {
        try linkIntoSnapshot(a, io, snapshot, path, "verified");
        if (comptime @import("builtin").os.tag != .windows) {
            var buf: [std.fs.max_path_bytes]u8 = undefined;
            const n = try std.Io.Dir.cwd().readLink(io, try std.fs.path.join(a, &.{ snapshot, path }), &buf);
            try std.testing.expectEqualStrings(target, buf[0..n]);
        }
        const read = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ snapshot, path }), a, .limited(64));
        try std.testing.expectEqualStrings("verified content", read);
    }
}

test "snapshot links reach verified blobs through redirected directories" {
    if (comptime @import("builtin").os.tag == .windows) return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    for ([_][]const u8{ "snapshots", "snapshots/revision", "snapshots/revision/deep" }) |redirect| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.createDirPath(io, "repo/blobs");
        try tmp.dir.createDirPath(io, "elsewhere/members");
        try tmp.dir.writeFile(io, .{ .sub_path = "repo/blobs/verified", .data = "verified content" });
        const link = try std.fs.path.join(a, &.{ "repo", redirect });
        if (std.fs.path.dirname(link)) |parent| try tmp.dir.createDirPath(io, parent);
        const target = try std.fs.path.join(a, &.{ root, "elsewhere/members" });
        try tmp.dir.symLink(io, target, link, .{ .is_directory = true });
        const snapshot = try std.fs.path.join(a, &.{ root, "repo/snapshots/revision" });
        for ([_][]const u8{ "config.json", "deep/tokenizer.json", "deep/nested/weights.safetensors" }) |path| {
            try linkIntoSnapshot(a, io, snapshot, path, "verified");
            const member = try std.fs.path.join(a, &.{ snapshot, path });
            const read = try std.Io.Dir.cwd().readFileAlloc(io, member, a, .limited(64));
            try std.testing.expectEqualStrings("verified content", read);
            const blob = try tmp.dir.realPathFileAlloc(io, "repo/blobs/verified", a);
            const resolved = try std.Io.Dir.cwd().realPathFileAlloc(io, member, a);
            try std.testing.expectEqualStrings(blob, resolved);
        }
    }
}

/// Valid UTF-8 without terminal controls, for a path before it reaches a URL, log or local filename.
pub fn validEntryText(path: []const u8) bool {
    if (path.len == 0) return false;
    const view = std.unicode.Utf8View.init(path) catch return false;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| if (cp < 0x20 or (cp >= 0x7f and cp <= 0x9f)) return false;
    return true;
}

pub fn parseHex(comptime n: usize, text: []const u8) ?[n]u8 {
    if (text.len != 2 * n) return null;
    var out: [n]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, text) catch return null;
    return out;
}
pub fn readCapped(a: Allocator, reader: anytype, limit: usize) ![]u8 {
    var body: std.ArrayList(u8) = .empty;
    errdefer body.deinit(a);
    var chunk: [16 << 10]u8 = undefined;
    while (true) {
        const n = reader.readSliceShort(&chunk) catch return if (cancellation.requested()) error.Canceled else error.HubUnreachable;
        if (n == 0) return body.toOwnedSlice(a);
        if (n > limit -| body.items.len) return error.HubTooLarge;
        try body.appendSlice(a, chunk[0..n]);
    }
}
