//! #2349: a bundle of store files beside a manifest; import is owner-only, no links, extra files refused.
const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const copy = @import("handover_copy.zig");

/// Tests may swap the path after the first no-follow open; production leaves this null.
pub var after_open: ?*const fn ([]const u8) void = null;

pub const manifest_name = "manifest.json";
/// A bundle holds at most this many files and bytes; a manifest past either is refused before anything is read.
pub const max_files = 4096;
pub const max_bytes: u64 = 32 << 30;
pub const format = 1;

/// One store file in the bundle: its name inside the store directory, its size and its sha256 (lowercase hex).
pub const File = struct { name: []const u8, bytes: u64, sha256: []const u8 };

pub const Manifest = struct {
    format: u32 = format,
    id: []const u8, // the handover id, hex
    token_sha256: []const u8, // hex; the token itself is never written
    identity: u64, // the store family's identity on the exporting server
    store: []const u8, // the store's own directory name under its root (rows_store names it from the identity)
    model: []const u8,
    tokens: u32,
    created_ms: i64,
    expires_ms: i64,
    files: []const File,
};

/// Why a bundle can't be imported: each maps to one of the handover refusals.
pub const Error = error{ HandoverNotFound, HandoverDenied, HandoverForeignBuild, HandoverCorrupt };

/// What `write` copies: the store directory's path and the names of the state's files in it.
pub const Source = struct { dir: []const u8, names: []const []const u8 };

/// A name the manifest may carry: a plain file name of the store, never a path.
pub fn safeName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128 or name[0] == '.') return false;
    for (name) |c| switch (c) {
        'a'...'z', 'A'...'Z', '0'...'9', '.', '_', '-' => {},
        else => return false,
    };
    return true;
}

/// A store bookkeeping file (rewritten on every open), never a state: not in the manifest, allowed beside listed files.
pub const bookkeeping = "used";

/// Bundle at `<root>/<id>`: files copied into `<root>/.<id>.part/<store>/`, then sealed; failure removes the part.
pub fn write(io: Io, a: Allocator, root: []const u8, src: Source, m: Manifest) !void {
    for (src.names) |n| if (!safeName(n)) return error.HandoverCorrupt;
    if (!safeName(m.id) or !safeName(m.store)) return error.HandoverCorrupt;
    const cwd = Io.Dir.cwd();
    const part = try partPath(a, root, m.id);
    defer a.free(part);
    cwd.deleteTree(io, part) catch {};
    errdefer cwd.deleteTree(io, part) catch {};
    try prepare(io, a, root, part);
    const store_dir = try std.fs.path.join(a, &.{ part, m.store });
    defer a.free(store_dir);
    try cwd.createDirPath(io, store_dir);
    for (src.names) |n| {
        const from = try std.fs.path.join(a, &.{ src.dir, n });
        defer a.free(from);
        const data = try cwd.readFileAlloc(io, from, a, .limited(max_bytes));
        defer a.free(data);
        const to = try std.fs.path.join(a, &.{ store_dir, n });
        defer a.free(to);
        try cwd.writeFile(io, .{ .sub_path = to, .data = data });
    }
    try seal(io, a, root, part, m);
}

/// Bundles root and part directory made owner-only (0700) before anything is written, whatever the umask.
pub fn prepare(io: Io, a: Allocator, root: []const u8, part: []const u8) !void {
    const cwd = Io.Dir.cwd();
    try cwd.createDirPath(io, root);
    try ownerOnly(a, root, 0o700);
    try cwd.createDirPath(io, part);
    try ownerOnly(a, part, 0o700);
}

/// Where a bundle is made before it is sealed: `<root>/.<id>.part`.
pub fn partPath(a: Allocator, root: []const u8, id: []const u8) ![]u8 {
    const name = try std.fmt.allocPrint(a, ".{s}.part", .{id});
    defer a.free(name);
    return std.fs.path.join(a, &.{ root, name });
}

/// Hash `<part>/<m.store>/` into the manifest, write it, rename the part to `<root>/<m.id>`; never replace a bundle.
pub fn seal(io: Io, a: Allocator, root: []const u8, part: []const u8, m: Manifest) !void {
    if (!safeName(m.id) or !safeName(m.store)) return error.HandoverCorrupt;
    const cwd = Io.Dir.cwd();
    const final = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(final);
    if (cwd.statFile(io, final, .{})) |_| return error.PathAlreadyExists else |_| {}
    const store_dir = try std.fs.path.join(a, &.{ part, m.store });
    defer a.free(store_dir);
    var files: std.ArrayList(File) = .empty;
    defer {
        for (files.items) |f| {
            a.free(f.name);
            a.free(f.sha256);
        }
        files.deinit(a);
    }
    var total: u64 = 0;
    var d = try cwd.openDir(io, store_dir, .{ .iterate = true });
    var d_open = true;
    defer if (d_open) d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file) return error.HandoverCorrupt; // a link or anything but a plain file never goes in
        if (std.mem.eql(u8, e.name, bookkeeping)) continue;
        if (!safeName(e.name)) return error.HandoverCorrupt;
        if (files.items.len >= max_files) return error.HandoverTooLarge;
        const p = try std.fs.path.join(a, &.{ store_dir, e.name });
        defer a.free(p);
        try ownerOnly(a, p, 0o600);
        const got = try hashAt(io, a, d, e.name, max_bytes -| total);
        total += got.bytes;
        const h = got.digest;
        try syncPath(a, p, .file);
        const name = try a.dupe(u8, e.name);
        errdefer a.free(name);
        const sum = try a.dupe(u8, &std.fmt.bytesToHex(h, .lower));
        errdefer a.free(sum);
        try files.append(a, .{ .name = name, .bytes = got.bytes, .sha256 = sum });
    }
    if (files.items.len == 0) return error.HandoverCorrupt;
    d.close(io); // Windows renames no directory with a handle open inside it, so the store closes before the part moves
    d_open = false;
    var full = m;
    full.files = files.items;
    const text = try manifestText(a, full);
    defer a.free(text);
    const mpath = try std.fs.path.join(a, &.{ part, manifest_name });
    defer a.free(mpath);
    try cwd.writeFile(io, .{ .sub_path = mpath, .data = text });
    try ownerOnly(a, mpath, 0o600);
    try syncPath(a, mpath, .file);
    try ownerOnly(a, store_dir, 0o700);
    try ownerOnly(a, part, 0o700);
    try syncPath(a, store_dir, .dir);
    try syncPath(a, part, .dir);
    try ownerOnly(a, root, 0o700);
    try cwd.rename(part, cwd, final, io);
    try syncPath(a, root, .dir); // the rename itself, durable
}

const Hashed = struct { digest: [32]u8, bytes: u64 };

/// Import requires this user's owner-only fd: matching uid, no group or world bits, on every directory and file.
fn owned(fd: std.posix.fd_t) Error!void {
    if (builtin.os.tag == .windows) return;
    if (builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var sx: linux.Statx = undefined;
        if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .MODE = true, .UID = true }, &sx)) != .SUCCESS)
            return error.HandoverCorrupt;
        if (sx.uid != linux.getuid() or sx.mode & 0o077 != 0) return error.HandoverCorrupt;
        return;
    }
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or st.uid != std.c.getuid() or st.mode & 0o077 != 0) return error.HandoverCorrupt;
}

/// File sha256 and size from an already-open file, read in pieces through `io`, refused past `most`.
fn hashFile(io: Io, a: Allocator, f: Io.File, most: u64) !Hashed {
    const buf = try a.alloc(u8, 1 << 20);
    defer a.free(buf);
    var h = Sha256.init(.{});
    var bytes: u64 = 0;
    while (true) {
        // through `io`, not libc's read: on Windows the handle is no C descriptor and a failed read wrapped to 2^32 - 1
        const n = f.readPositional(io, &.{buf}, bytes) catch return error.HandoverCorrupt;
        if (n == 0) break;
        bytes += n;
        if (bytes > most) return error.HandoverTooLarge;
        h.update(buf[0..n]);
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return .{ .digest = d, .bytes = bytes };
}

/// File sha256 from `dir`/`name`, opened with no link following, so the path cannot be swapped.
fn hashAt(io: Io, a: Allocator, dir: Io.Dir, name: []const u8, most: u64) !Hashed {
    var f = dir.openFile(io, name, .{ .follow_symlinks = false }) catch return error.HandoverCorrupt;
    defer f.close(io);
    try owned(f.handle);
    return hashFile(io, a, f, most);
}

/// Bytes of `name` in `dir`, opened with no link following; refused past `most`.
fn slurp(io: Io, a: Allocator, dir: Io.Dir, name: []const u8, most: usize) ![]u8 {
    var f = dir.openFile(io, name, .{ .follow_symlinks = false }) catch |e| return if (e == error.FileNotFound) error.FileNotFound else error.HandoverCorrupt;
    defer f.close(io);
    try owned(f.handle);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var tmp: [4096]u8 = undefined;
    while (true) {
        const n = f.readPositional(io, &.{&tmp}, out.items.len) catch return error.HandoverCorrupt;
        if (n == 0) break;
        if (out.items.len + n > most) return error.HandoverCorrupt;
        try out.appendSlice(a, tmp[0..n]);
    }
    return out.toOwnedSlice(a);
}

pub const Synced = enum { file, dir };

/// `path` synced to stable storage: a file's data, or a directory's entries (a rename into it).
fn syncPath(a: Allocator, path: []const u8, kind: Synced) !void {
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(z);
    const c = @import("sys").c; // std.c on POSIX; Windows' shim, whose std.c has no open flags
    const fd = c.open(z, .{ .ACCMODE = syncAccess(@import("builtin").os.tag, kind) });
    if (fd < 0) return error.HandoverSync;
    defer _ = c.close(fd);
    if (c.fsync(fd) != 0) return error.HandoverSync;
}

/// Windows flushes a file only through a handle that may write (FlushFileBuffers); POSIX fsyncs a read-only one.
pub fn syncAccess(os: std.Target.Os.Tag, kind: Synced) @FieldType(@import("sys").c.O, "ACCMODE") {
    return if (os == .windows and kind == .file) .RDWR else .RDONLY;
}

/// Owner-only: `mode` on `path` (0700 a directory, 0600 a file).
fn ownerOnly(a: Allocator, path: []const u8, mode: std.c.mode_t) !void {
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(z);
    if (std.c.chmod(z, mode) != 0) return error.HandoverPermissions;
}

fn manifestText(a: Allocator, m: Manifest) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.print(a, "{{\"format\":{d},\"id\":\"{s}\",\"token_sha256\":\"{s}\",\"identity\":{d},\"store\":\"{s}\",\"model\":", .{ m.format, m.id, m.token_sha256, m.identity, m.store });
    try quote(&out, a, m.model);
    try out.print(a, ",\"tokens\":{d},\"created_ms\":{d},\"expires_ms\":{d},\"files\":[", .{ m.tokens, m.created_ms, m.expires_ms });
    for (m.files, 0..) |f, i| {
        if (i > 0) try out.append(a, ',');
        try out.print(a, "{{\"name\":\"{s}\",\"bytes\":{d},\"sha256\":\"{s}\"}}", .{ f.name, f.bytes, f.sha256 });
    }
    try out.appendSlice(a, "]}\n");
    return out.toOwnedSlice(a);
}

fn quote(out: *std.ArrayList(u8), a: Allocator, s: []const u8) !void {
    try out.append(a, '"');
    for (s) |c| switch (c) {
        '"', '\\' => try out.print(a, "\\{c}", .{c}),
        0...0x1f => try out.print(a, "\\u{x:0>4}", .{c}),
        else => try out.append(a, c),
    };
    try out.append(a, '"');
}

/// A checked bundle: its manifest, and a private 0700 copy of the listed store files (free with `deinit`).
pub const Checked = struct {
    value: Manifest,
    parsed: std.json.Parsed(std.json.Value),
    copy: []u8,
    io: Io,
    gpa: Allocator,
    pub fn deinit(self: @This()) void {
        copy.drop(self.io, self.gpa, self.copy);
        self.parsed.deinit();
    }
};

fn jsonObj(v: std.json.Value) Error!std.json.ObjectMap {
    return if (v == .object) v.object else error.HandoverCorrupt;
}
fn jsonStr(o: std.json.ObjectMap, k: []const u8) Error![]const u8 {
    const v = o.get(k) orelse return error.HandoverCorrupt;
    return if (v == .string) v.string else error.HandoverCorrupt;
}
fn jsonInt(comptime T: type, o: std.json.ObjectMap, k: []const u8) Error!T {
    const v = o.get(k) orelse return error.HandoverCorrupt;
    return switch (v) {
        .integer => |n| std.math.cast(T, n) orelse error.HandoverCorrupt,
        .number_string => |s| std.fmt.parseInt(T, s, 10) catch error.HandoverCorrupt,
        else => error.HandoverCorrupt,
    };
}
// Value parse, not a typed Manifest parse: that links compiler-rt memcpy over libSystem.
fn manifestOf(v: std.json.Value, a: Allocator) Error!Manifest {
    const o = try jsonObj(v);
    const list = o.get("files") orelse return error.HandoverCorrupt;
    if (list != .array) return error.HandoverCorrupt;
    const files = a.alloc(File, list.array.items.len) catch return error.HandoverCorrupt;
    for (files, list.array.items) |*f, item| {
        const fo = try jsonObj(item);
        f.* = .{ .name = try jsonStr(fo, "name"), .bytes = try jsonInt(u64, fo, "bytes"), .sha256 = try jsonStr(fo, "sha256") };
    }
    return .{
        .format = try jsonInt(u32, o, "format"),
        .id = try jsonStr(o, "id"),
        .token_sha256 = try jsonStr(o, "token_sha256"),
        .identity = try jsonInt(u64, o, "identity"),
        .store = try jsonStr(o, "store"),
        .model = try jsonStr(o, "model"),
        .tokens = try jsonInt(u32, o, "tokens"),
        .created_ms = try jsonInt(i64, o, "created_ms"),
        .expires_ms = try jsonInt(i64, o, "expires_ms"),
        .files = files,
    };
}

/// Import: no-follow parent (this uid, no group/world write), id dir relative, listed files hashed into a private copy.
pub fn verify(io: Io, a: Allocator, dir: []const u8, identity: u64, token_sha256: []const u8, now_ms: i64, detail: *[128]u8) Error!Checked {
    var proven = false;
    return verifyProven(io, a, dir, identity, token_sha256, now_ms, detail, &proven);
}

/// As `verify`; `proven` is set once the bundle is found and the caller's token is its own and unexpired.
pub fn verifyProven(io: Io, a: Allocator, dir: []const u8, identity: u64, token_sha256: []const u8, now_ms: i64, detail: *[128]u8, proven: *bool) Error!Checked {
    @memset(detail, 0);
    proven.* = false;
    const parent_path = std.fs.path.dirname(dir) orelse return error.HandoverCorrupt;
    const id = std.fs.path.basename(dir);
    if (!safeName(id)) return error.HandoverCorrupt;
    var root = Io.Dir.cwd().openDir(io, parent_path, .{ .iterate = true, .follow_symlinks = false }) catch |e| return switch (e) {
        error.FileNotFound => error.HandoverNotFound,
        else => error.HandoverCorrupt,
    };
    defer root.close(io);
    try notLink(io, root);
    try copy.rootOwned(root.handle);
    var d = root.openDir(io, id, .{ .iterate = true, .follow_symlinks = false }) catch |e| return switch (e) {
        error.FileNotFound => error.HandoverNotFound,
        else => error.HandoverCorrupt,
    };
    defer d.close(io);
    try notLink(io, d);
    try owned(d.handle);
    if (after_open) |f| f(dir);
    const dest = try copy.make(io, a, root, parent_path);
    errdefer copy.drop(io, a, dest);
    var dd = root.openDir(io, std.fs.path.basename(dest), .{ .follow_symlinks = false }) catch return error.HandoverCorrupt;
    defer dd.close(io);
    try plainManifest(io, d, detail); // never read through a link
    const text = slurp(io, a, d, manifest_name, 1 << 20) catch |e| return switch (e) {
        error.FileNotFound => error.HandoverNotFound,
        else => error.HandoverCorrupt,
    };
    defer a.free(text);
    const parsed = std.json.parseFromSlice(std.json.Value, a, text, .{ .allocate = .alloc_always }) catch return error.HandoverCorrupt;
    errdefer parsed.deinit();
    const m = try manifestOf(parsed.value, parsed.arena.allocator());
    if (m.format != format or !safeName(m.store) or !safeName(m.id)) return error.HandoverCorrupt;
    if (m.token_sha256.len != 64 or token_sha256.len != 64) return error.HandoverDenied;
    var want: [32]u8 = undefined;
    var got: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&want, m.token_sha256) catch return error.HandoverCorrupt;
    _ = std.fmt.hexToBytes(&got, token_sha256) catch return error.HandoverDenied;
    if (!std.crypto.timing_safe.eql([32]u8, want, got)) return error.HandoverDenied;
    if (now_ms >= m.expires_ms) return error.HandoverDenied;
    proven.* = true; // every later refusal is this caller's own bundle failing, not a stranger's guess
    if (m.identity != identity) return error.HandoverForeignBuild;
    if (m.files.len > max_files) return error.HandoverCorrupt;
    var listed_bytes: u64 = 0;
    for (m.files) |f| listed_bytes +|= f.bytes;
    if (listed_bytes > max_bytes) return error.HandoverCorrupt;
    try kinds(io, d, m.store, detail);
    var sd = d.openDir(io, m.store, .{ .iterate = true, .follow_symlinks = false }) catch return error.HandoverCorrupt;
    defer sd.close(io);
    try owned(sd.handle);
    const store_perm: Io.Dir.Permissions = comptime if (builtin.os.tag == .windows) .default_dir else .fromMode(0o700);
    dd.createDir(io, m.store, store_perm) catch return error.HandoverCorrupt;
    var ds = dd.openDir(io, m.store, .{ .iterate = true, .follow_symlinks = false }) catch return error.HandoverCorrupt;
    defer ds.close(io);
    if (builtin.os.tag != .windows and std.c.fchmod(ds.handle, 0o700) != 0) return error.HandoverCorrupt;
    for (m.files) |f| {
        if (!safeName(f.name)) return named(detail, f.name);
        const read = copy.file(io, a, sd, f.name, ds, f.bytes) catch return named(detail, f.name);
        if (read.bytes != f.bytes) return named(detail, f.name);
        if (!std.mem.eql(u8, &std.fmt.bytesToHex(read.digest, .lower), f.sha256)) return named(detail, f.name);
    }
    var it = sd.iterate();
    while (it.next(io) catch return error.HandoverCorrupt) |e| {
        if (e.kind != .file) return named(detail, e.name);
        var listed = false;
        for (m.files) |f| listed = listed or std.mem.eql(u8, f.name, e.name);
        if (!listed and !std.mem.eql(u8, e.name, bookkeeping)) return named(detail, e.name);
    }
    return .{ .value = m, .parsed = parsed, .copy = dest, .io = io, .gpa = a };
}

/// A directory opened with no follow is a directory: on Windows that open gives a link itself, which stat names.
fn notLink(io: Io, d: Io.Dir) Error!void {
    const st = d.stat(io) catch return error.HandoverCorrupt;
    if (st.kind != .directory) return error.HandoverCorrupt;
}

/// The manifest is a plain file in the bundle, not a link (a missing bundle or manifest: not found).
fn plainManifest(io: Io, d: Io.Dir, detail: *[128]u8) Error!void {
    var it = d.iterate();
    while (it.next(io) catch return error.HandoverCorrupt) |e| if (std.mem.eql(u8, e.name, manifest_name)) {
        if (e.kind != .file) return named(detail, e.name);
        return;
    };
    return error.HandoverNotFound;
}

/// Manifest a plain file, store a directory, nothing a link; every store entry a plain file. Checked before any read.
fn kinds(io: Io, d: Io.Dir, store: []const u8, detail: *[128]u8) Error!void {
    var it = d.iterate();
    var saw_store = false;
    while (it.next(io) catch return error.HandoverCorrupt) |e| {
        if (std.mem.eql(u8, e.name, store)) {
            if (e.kind != .directory) return named(detail, e.name);
            saw_store = true;
        } else if (e.kind != .file) return named(detail, e.name);
    }
    if (!saw_store) return error.HandoverCorrupt;
    var sd = d.openDir(io, store, .{ .iterate = true, .follow_symlinks = false }) catch return error.HandoverCorrupt;
    defer sd.close(io);
    try owned(sd.handle);
    var st = sd.iterate();
    while (st.next(io) catch return error.HandoverCorrupt) |e| if (e.kind != .file) return named(detail, e.name);
}

fn named(detail: *[128]u8, name: []const u8) error{HandoverCorrupt} {
    const n = @min(name.len, detail.len);
    @memcpy(detail[0..n], name[0..n]);
    return error.HandoverCorrupt;
}

const testing = std.testing;

fn fixture(io: Io, tmp: *testing.TmpDir, a: Allocator) ![]const u8 {
    const z = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(z);
    const base = try a.dupe(u8, z);
    errdefer a.free(base);
    try tmp.dir.createDirPath(io, "store/0123abcd");
    try tmp.dir.writeFile(io, .{ .sub_path = "store/0123abcd/s1.st", .data = "state metadata" });
    try tmp.dir.writeFile(io, .{ .sub_path = "store/0123abcd/b1.blk", .data = "rows of block one" });
    try tmp.dir.writeFile(io, .{ .sub_path = "store/0123abcd/b2.blk", .data = "rows of block two" });
    return base;
}

const digest_hex = "aa" ++ "bb" ++ "cc" ++ "dd" ++ "00" ++ "11" ++ "22" ++ "33" ++ "44" ++ "55" ++ "66" ++ "77" ++ "88" ++ "99" ++ "ab" ++ "cd" ++
    "aa" ++ "bb" ++ "cc" ++ "dd" ++ "00" ++ "11" ++ "22" ++ "33" ++ "44" ++ "55" ++ "66" ++ "77" ++ "88" ++ "99" ++ "ab" ++ "cd";
const other_hex = "ff" ++ digest_hex[2..];

fn sample(store: []const u8) Manifest {
    return .{ .id = "00112233445566778899aabbccddeeff", .token_sha256 = digest_hex, .identity = 7, .store = store, .model = "nemotron \"test\"", .tokens = 4096, .created_ms = 1, .expires_ms = 1000, .files = &.{} };
}

test "a written bundle verifies, and every planted fault is refused by name" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try write(io, a, root, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk", "b2.blk" } }, m);
    try testing.expectError(error.PathAlreadyExists, write(io, a, root, .{ .dir = src_dir, .names = &.{"s1.st"} }, m));
    const dir = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(dir);
    var detail: [128]u8 = undefined;
    {
        const ok = try verify(io, a, dir, 7, digest_hex, 5, &detail);
        defer ok.deinit();
        try testing.expectEqual(@as(u32, 4096), ok.value.tokens);
        try testing.expectEqual(@as(usize, 3), ok.value.files.len);
        try testing.expectEqualStrings("nemotron \"test\"", ok.value.model);
    }
    try testing.expectError(error.HandoverDenied, verify(io, a, dir, 7, other_hex, 5, &detail));
    try testing.expectError(error.HandoverDenied, verify(io, a, dir, 7, digest_hex, 1000, &detail));
    try testing.expectError(error.HandoverForeignBuild, verify(io, a, dir, 8, digest_hex, 5, &detail));
    const missing = try std.fs.path.join(a, &.{ root, "ffffffffffffffffffffffffffffffff" });
    defer a.free(missing);
    try testing.expectError(error.HandoverNotFound, verify(io, a, missing, 7, digest_hex, 5, &detail));

    const b1 = try std.fs.path.join(a, &.{ dir, "0123abcd", "b1.blk" });
    defer a.free(b1);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = b1, .data = "rows of block onE" }); // one byte flipped
    try testing.expectError(error.HandoverCorrupt, verify(io, a, dir, 7, digest_hex, 5, &detail));
    try testing.expectEqualStrings("b1.blk", std.mem.sliceTo(&detail, 0));
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = b1, .data = "rows of" }); // truncated
    try testing.expectError(error.HandoverCorrupt, verify(io, a, dir, 7, digest_hex, 5, &detail));
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = b1, .data = "rows of block one" });
    (try verify(io, a, dir, 7, digest_hex, 5, &detail)).deinit();

    const planted = try std.fs.path.join(a, &.{ dir, "0123abcd", "s9.st" });
    defer a.free(planted);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = planted, .data = "a state nobody exported" });
    try testing.expectError(error.HandoverCorrupt, verify(io, a, dir, 7, digest_hex, 5, &detail));
    try testing.expectEqualStrings("s9.st", std.mem.sliceTo(&detail, 0));
    try Io.Dir.cwd().deleteFile(io, planted);

    try Io.Dir.cwd().deleteFile(io, b1); // a block deleted
    try testing.expectError(error.HandoverCorrupt, verify(io, a, dir, 7, digest_hex, 5, &detail));
}

test "a failed write leaves no bundle and no part directory" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try testing.expectError(error.FileNotFound, write(io, a, root, .{ .dir = src_dir, .names = &.{ "s1.st", "gone.blk" } }, m));
    var d = try Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    try testing.expect((try it.next(io)) == null);
    try testing.expectError(error.HandoverCorrupt, write(io, a, root, .{ .dir = src_dir, .names = &.{"../s1.st"} }, m));
}

test "names are plain store file names" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    try testing.expect(safeName("v3-0a1b.blk"));
    try testing.expect(!safeName("../etc"));
    try testing.expect(!safeName("a/b"));
    try testing.expect(!safeName(".hidden"));
    try testing.expect(!safeName(""));
}

test "links in a bundle are refused before anything is read through them" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try write(io, a, root, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk" } }, m);
    const dir = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(dir);
    var detail: [128]u8 = undefined;
    (try verify(io, a, dir, 7, digest_hex, 5, &detail)).deinit();
    var bd = try Io.Dir.cwd().openDir(io, dir, .{});
    defer bd.close(io);
    try bd.symLink(io, "/etc/hosts", "0123abcd/b9.blk", .{});
    try testing.expectError(error.HandoverCorrupt, verify(io, a, dir, 7, digest_hex, 5, &detail));
    try testing.expectEqualStrings("b9.blk", std.mem.sliceTo(&detail, 0));
    try bd.deleteFile(io, "0123abcd/b9.blk");
    (try verify(io, a, dir, 7, digest_hex, 5, &detail)).deinit();
    try bd.rename(manifest_name, bd, "real.json", io);
    try bd.symLink(io, "real.json", manifest_name, .{});
    try testing.expectError(error.HandoverCorrupt, verify(io, a, dir, 7, digest_hex, 5, &detail));
    try testing.expectEqualStrings(manifest_name, std.mem.sliceTo(&detail, 0));
}

test "a manifest past the size cap is refused before anything is read" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try write(io, a, root, .{ .dir = src_dir, .names = &.{"s1.st"} }, m);
    const mpath = try std.fs.path.join(a, &.{ root, m.id, manifest_name });
    defer a.free(mpath);
    const text = try Io.Dir.cwd().readFileAlloc(io, mpath, a, .limited(1 << 20));
    defer a.free(text);
    const big = try std.mem.replaceOwned(u8, a, text, "\"bytes\":14", "\"bytes\":99999999999999");
    defer a.free(big);
    try testing.expect(!std.mem.eql(u8, big, text));
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = mpath, .data = big });
    var detail: [128]u8 = undefined;
    try testing.expectError(error.HandoverCorrupt, verify(io, a, std.fs.path.dirname(mpath).?, 7, digest_hex, 5, &detail));
}
