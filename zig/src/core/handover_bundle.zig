//! #2349 handover bundle: one kept state's store files beside a manifest, written whole or not at all, and checked
//! file by file against the manifest before any store opens it. A file the manifest doesn't name is refused too, so a
//! planted state can't ride in.
const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const manifest_name = "manifest.json";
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

/// The bundle at `<root>/<id>`: written into `<root>/.<id>.part` first and renamed into place after the manifest, so a
/// half bundle is never visible. Any failure removes the part directory. `m.files` is filled in here.
pub fn write(io: Io, a: Allocator, root: []const u8, src: Source, m: Manifest) !void {
    for (src.names) |n| if (!safeName(n)) return error.HandoverCorrupt;
    if (!safeName(m.id) or !safeName(m.store)) return error.HandoverCorrupt;
    const cwd = Io.Dir.cwd();
    try cwd.createDirPath(io, root);
    const final = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(final);
    if (cwd.statFile(io, final, .{})) |_| return error.PathAlreadyExists else |_| {}
    const part_name = try std.fmt.allocPrint(a, ".{s}.part", .{m.id});
    defer a.free(part_name);
    const part = try std.fs.path.join(a, &.{ root, part_name });
    defer a.free(part);
    cwd.deleteTree(io, part) catch {};
    errdefer cwd.deleteTree(io, part) catch {};
    const store_dir = try std.fs.path.join(a, &.{ part, m.store });
    defer a.free(store_dir);
    try cwd.createDirPath(io, store_dir);
    const files = try a.alloc(File, src.names.len);
    var done: usize = 0;
    defer {
        for (files[0..done]) |f| a.free(f.sha256);
        a.free(files);
    }
    for (src.names, 0..) |n, i| {
        const from = try std.fs.path.join(a, &.{ src.dir, n });
        defer a.free(from);
        const data = try cwd.readFileAlloc(io, from, a, .limited(64 << 30));
        defer a.free(data);
        var d: [32]u8 = undefined;
        Sha256.hash(data, &d, .{});
        const to = try std.fs.path.join(a, &.{ store_dir, n });
        defer a.free(to);
        try cwd.writeFile(io, .{ .sub_path = to, .data = data });
        files[i] = .{ .name = n, .bytes = data.len, .sha256 = try a.dupe(u8, &std.fmt.bytesToHex(d, .lower)) };
        done = i + 1;
    }
    var full = m;
    full.files = files;
    const text = try manifestText(a, full);
    defer a.free(text);
    const mpath = try std.fs.path.join(a, &.{ part, manifest_name });
    defer a.free(mpath);
    try cwd.writeFile(io, .{ .sub_path = mpath, .data = text });
    try cwd.rename(part, cwd, final, io);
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

/// A checked bundle: its manifest, parsed (free with `deinit`).
pub const Checked = std.json.Parsed(Manifest);

/// The bundle at `dir` checked for import by a server whose identity is `identity`, with `token_sha256` the presented
/// token's digest (hex) and `now_ms` the clock. Every listed file must be there with its size and sha256, and the store
/// directory must hold nothing else. `detail` names the file a corrupt bundle failed on.
pub fn verify(io: Io, a: Allocator, dir: []const u8, identity: u64, token_sha256: []const u8, now_ms: i64, detail: *[128]u8) Error!Checked {
    @memset(detail, 0);
    const cwd = Io.Dir.cwd();
    const mpath = std.fs.path.join(a, &.{ dir, manifest_name }) catch return error.HandoverCorrupt;
    defer a.free(mpath);
    const text = cwd.readFileAlloc(io, mpath, a, .limited(1 << 20)) catch |e| return switch (e) {
        error.FileNotFound => error.HandoverNotFound,
        else => error.HandoverCorrupt,
    };
    defer a.free(text);
    const parsed = std.json.parseFromSlice(Manifest, a, text, .{ .allocate = .alloc_always }) catch return error.HandoverCorrupt;
    errdefer parsed.deinit();
    const m = parsed.value;
    if (m.format != format or !safeName(m.store) or !safeName(m.id)) return error.HandoverCorrupt;
    if (m.token_sha256.len != 64 or token_sha256.len != 64) return error.HandoverDenied;
    var want: [32]u8 = undefined;
    var got: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&want, m.token_sha256) catch return error.HandoverCorrupt;
    _ = std.fmt.hexToBytes(&got, token_sha256) catch return error.HandoverDenied;
    if (!std.crypto.timing_safe.eql([32]u8, want, got)) return error.HandoverDenied;
    if (now_ms >= m.expires_ms) return error.HandoverDenied;
    if (m.identity != identity) return error.HandoverForeignBuild;
    const store_dir = std.fs.path.join(a, &.{ dir, m.store }) catch return error.HandoverCorrupt;
    defer a.free(store_dir);
    for (m.files) |f| {
        if (!safeName(f.name)) return named(detail, f.name);
        const p = std.fs.path.join(a, &.{ store_dir, f.name }) catch return error.HandoverCorrupt;
        defer a.free(p);
        const data = cwd.readFileAlloc(io, p, a, .limited(64 << 30)) catch return named(detail, f.name);
        defer a.free(data);
        if (data.len != f.bytes) return named(detail, f.name);
        var d: [32]u8 = undefined;
        Sha256.hash(data, &d, .{});
        if (!std.mem.eql(u8, &std.fmt.bytesToHex(d, .lower), f.sha256)) return named(detail, f.name);
    }
    var sd = cwd.openDir(io, store_dir, .{ .iterate = true }) catch return error.HandoverCorrupt;
    defer sd.close(io);
    var it = sd.iterate();
    while (it.next(io) catch return error.HandoverCorrupt) |e| {
        var listed = false;
        for (m.files) |f| listed = listed or std.mem.eql(u8, f.name, e.name);
        if (!listed) return named(detail, e.name);
    }
    return parsed;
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
    try testing.expect(safeName("v3-0a1b.blk"));
    try testing.expect(!safeName("../etc"));
    try testing.expect(!safeName("a/b"));
    try testing.expect(!safeName(".hidden"));
    try testing.expect(!safeName(""));
}
