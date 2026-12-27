//! `zig_cache_restat CACHE_DIR ZIG_LIB_DIR [--prune]`: a record whose file still matches its digest gets today's id.
const std = @import("std");
const Io = std.Io;
const Cache = std.Build.Cache;
const File = Cache.Manifest.File;

/// A file's stat, and its digest once read: a cache output whose stat matches its record isn't read at all.
const Seen = struct { size: u64, inode: Io.File.INode, mtime: i64, digest: ?Cache.BinDigest = null };
const Totals = struct {
    manifests: usize = 0,
    rewritten: usize = 0,
    updated: usize = 0,
    changed: usize = 0,
    unreadable: usize = 0,
    hashed: usize = 0,
    pruned: usize = 0,
    outputs: usize = 0,
    orphans: usize = 0,
};
/// A manifest, the output folder Zig names after it, and the output folders its files are in.
const Entry = struct { name: []const u8, out: Cache.HexDigest, dead: bool, uses: []const Cache.HexDigest };

/// The digest a cache name spells, when it is exactly 32 lowercase hex digits as Zig writes them; null otherwise.
fn parseDigest(name: []const u8) ?Cache.BinDigest {
    var bin: Cache.BinDigest = undefined;
    if (name.len != Cache.hex_digest_len) return null;
    _ = std.fmt.hexToBytes(&bin, name) catch return null;
    const hex = std.fmt.bytesToHex(bin, .lower);
    return if (std.mem.eql(u8, &hex, name)) bin else null;
}

const Restat = struct {
    gpa: std.mem.Allocator,
    io: Io,
    /// Zig's path prefixes in order: cwd, zig lib, local cache, global cache, build root.
    roots: [5]Io.Dir,
    seen: std.StringHashMapUnmanaged(?Seen) = .empty,
    key: std.ArrayList(u8) = .empty,
    buffer: []u8,
    totals: Totals = .{},
    entries: std.ArrayList(Entry) = .empty,
    /// An `h/` entry that isn't a hex-named manifest file: what it names in `o/` is unknown, so no orphan is swept.
    unnamed: bool = false,
    pruning: bool,
    /// Zero-byte hex-named manifests, which a failed or cancelled step leaves: they record nothing, so can't hit.
    empty: std.ArrayList([]const u8) = .empty,

    /// What `path` under prefix `prefix` holds today, looked at once per run; null when it can't be opened or read.
    fn look(r: *Restat, prefix: usize, path: []const u8, hash: bool) !?*Seen {
        r.key.clearRetainingCapacity();
        try r.key.append(r.gpa, @intCast(prefix));
        try r.key.appendSlice(r.gpa, path);
        const entry = try r.seen.getOrPut(r.gpa, r.key.items);
        if (!entry.found_existing) {
            entry.key_ptr.* = try r.gpa.dupe(u8, r.key.items);
            entry.value_ptr.* = r.read(r.roots[prefix], path, hash);
        }
        if (entry.value_ptr.*) |*seen| return seen;
        return null;
    }

    /// Reads a looked-at output once, and only if the file still has the stat `look` saw; null when it can't.
    fn hashOnce(r: *Restat, prefix: usize, path: []const u8, seen: *Seen) ?Cache.BinDigest {
        if (seen.digest) |known| return known;
        const now = r.read(r.roots[prefix], path, true) orelse return null;
        if (now.size != seen.size or now.inode != seen.inode or now.mtime != seen.mtime) return null;
        r.totals.hashed += 1;
        seen.digest = now.digest;
        return now.digest;
    }

    fn read(r: *Restat, root: Io.Dir, path: []const u8, hash: bool) ?Seen {
        const file = root.openFile(r.io, path, .{}) catch return null;
        defer file.close(r.io);
        const stat = file.stat(r.io) catch return null;
        if (stat.kind != .file) return null;
        const mtime: i64 = @intCast(stat.mtime.toNanoseconds());
        var seen: Seen = .{ .size = stat.size, .inode = stat.inode, .mtime = mtime };
        if (!hash) return seen;
        var hasher = Cache.hasher_init;
        var offset: u64 = 0;
        while (true) {
            const n = file.readPositional(r.io, &.{r.buffer}, offset) catch return null;
            if (n == 0) break;
            hasher.update(r.buffer[0..n]);
            offset += n;
        }
        var digest: Cache.BinDigest = undefined;
        hasher.final(&digest);
        seen.digest = digest;
        return seen;
    }

    /// Returns how many records now carry today's id, or null when `contents` isn't a complete manifest.
    fn update(r: *Restat, name: []const u8, contents: []u8) !?usize {
        var updated: usize = 0;
        var off: usize = 0;
        const parsed = parseDigest(name);
        const named = parsed != null;
        const input: Cache.BinDigest = parsed orelse @splat(0);
        if (!named) r.unnamed = true;
        // Zig names an entry's output folder by hashing its manifest's name, then each record's digest in order.
        var out = Cache.hasher_init;
        out.update(&input);
        var dead = false;
        var uses: std.ArrayList(Cache.HexDigest) = .empty;
        while (off + 1 < contents.len) {
            const file_off: File.Offset = @fromBackingInt(@as(u32, @intCast(off)));
            const file = file_off.getFallible(contents) catch return null;
            const path = file_off.pathFallible(contents) catch return null;
            if (file.flags.prefix >= r.roots.len or path.len == 0) return null;
            off += File.sizeOf(path.len);
            out.update(&file.digest);
            const output = (file.flags.prefix == 2 or file.flags.prefix == 3) and
                path.len > 2 + Cache.hex_digest_len and path[0] == 'o' and (path[1] == '/' or path[1] == '\\');
            if (output) try uses.append(r.gpa, path[2..][0..Cache.hex_digest_len].*);
            if (file.flags.is_directory or file.flags.metadata_only) continue;
            // Sources are always read, as a same-size edit can keep its mtime; outputs only once their id moved.
            const seen = try r.look(file.flags.prefix, path, !output) orelse {
                dead = true;
                continue;
            };
            if (seen.size != file.size) {
                r.totals.changed += 1;
                dead = true;
                continue;
            }
            if (output and seen.inode == file.inode and seen.mtime == file.mtime) continue;
            const now = r.hashOnce(file.flags.prefix, path, seen) orelse {
                dead = true;
                continue;
            };
            if (!std.mem.eql(u8, &now, &file.digest)) {
                r.totals.changed += 1;
                dead = true;
                continue;
            }
            if (seen.inode == file.inode and seen.mtime == file.mtime) continue;
            file.inode = seen.inode;
            file.mtime = seen.mtime;
            updated += 1;
        }
        if (off + 1 != contents.len or contents[off] != 0) return null;
        if (named) {
            var digest: Cache.BinDigest = undefined;
            out.final(&digest);
            try r.entries.append(r.gpa, .{
                .name = try r.gpa.dupe(u8, name),
                .out = std.fmt.bytesToHex(digest, .lower),
                .dead = dead,
                .uses = uses.items,
            });
        }
        return updated;
    }

    fn manifest(r: *Restat, dir: Io.Dir, name: []const u8) !void {
        const file = dir.openFile(r.io, name, .{ .mode = .read_write }) catch {
            r.totals.unreadable += 1;
            return;
        };
        defer file.close(r.io);
        const size = (file.stat(r.io) catch {
            r.totals.unreadable += 1;
            return;
        }).size;
        const contents = try r.gpa.alloc(u8, size);
        defer r.gpa.free(contents);
        const got = file.readPositionalAll(r.io, contents, 0) catch {
            r.totals.unreadable += 1;
            return;
        };
        r.totals.manifests += 1;
        // Deleted in `prune`, once this handle is closed: Windows can't delete a file that is still open.
        if (size == 0 and r.pruning and parseDigest(name) != null) {
            try r.empty.append(r.gpa, try r.gpa.dupe(u8, name));
            return;
        }
        const updated = (if (got == size) try r.update(name, contents) else null) orelse {
            r.totals.unreadable += 1;
            return;
        };
        if (updated == 0) return;
        file.writePositionalAll(r.io, contents, 0) catch {
            r.totals.unreadable += 1;
            return;
        };
        r.totals.rewritten += 1;
        r.totals.updated += updated;
    }

    /// `--prune`: an entry whose files changed can't hit again, and nor can one that reads its outputs, so both go.
    fn prune(r: *Restat, manifests: Io.Dir, outputs: Io.Dir) !void {
        for (r.empty.items) |name| {
            manifests.deleteFile(r.io, name) catch {
                r.totals.unreadable += 1;
                continue;
            };
            r.totals.pruned += 1;
        }
        var gone: std.AutoHashMapUnmanaged(Cache.HexDigest, void) = .empty;
        for (r.entries.items) |e| if (e.dead) try gone.put(r.gpa, e.out, {});
        var more = true;
        while (more) {
            more = false;
            for (r.entries.items) |*e| if (!e.dead) for (e.uses) |used| if (gone.contains(used)) {
                e.dead = true;
                try gone.put(r.gpa, e.out, {});
                more = true;
                break;
            };
        }
        for (r.entries.items) |e| if (e.dead) {
            manifests.deleteFile(r.io, e.name) catch continue;
            r.totals.pruned += 1;
            outputs.access(r.io, &e.out, .{}) catch continue;
            outputs.deleteTree(r.io, &e.out) catch continue;
            r.totals.outputs += 1;
        };
        // A rebuild rewrites its manifest in place, orphaning the old folder; sweep only once every manifest was read.
        if (r.totals.unreadable != 0 or r.unnamed) return;
        var live: std.AutoHashMapUnmanaged(Cache.HexDigest, void) = .empty;
        for (r.entries.items) |e| if (!e.dead) {
            try live.put(r.gpa, e.out, {});
            for (e.uses) |used| try live.put(r.gpa, used, {});
        };
        var orphans: std.ArrayList(Cache.HexDigest) = .empty;
        var it = outputs.iterate();
        while (try it.next(r.io)) |entry| {
            if (entry.kind != .directory) continue;
            const hex = std.fmt.bytesToHex(parseDigest(entry.name) orelse continue, .lower);
            if (!live.contains(hex)) try orphans.append(r.gpa, hex);
        }
        for (orphans.items) |hex| {
            outputs.deleteTree(r.io, &hex) catch continue;
            r.totals.orphans += 1;
        }
    }
};

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const pruning = args.len == 4 and std.mem.eql(u8, args[3], "--prune");
    if (args.len != 3 and !pruning) {
        std.debug.print("usage: zig_cache_restat CACHE_DIR ZIG_LIB_DIR [--prune]\n", .{});
        std.process.exit(2);
    }
    const cwd = Io.Dir.cwd();
    const cache = try cwd.createDirPathOpen(io, args[1], .{});
    const global = if (init.environ_map.get("ZIG_GLOBAL_CACHE_DIR")) |gdir|
        (if (gdir.len > 0) cwd.openDir(io, gdir, .{}) catch cache else cache)
    else
        cache;
    const lib = try cwd.openDir(io, args[2], .{});
    const manifests = cache.openDir(io, "h", .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("zig_cache_restat: no manifests\n", .{});
            return;
        },
        else => return err,
    };
    const arena = init.arena.allocator();
    const buffer = try arena.alloc(u8, 1 << 20);
    const roots: [5]Io.Dir = .{ cwd, lib, cache, global, cwd };
    var r: Restat = .{ .gpa = arena, .io = io, .roots = roots, .buffer = buffer, .pruning = pruning };
    var it = manifests.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.eql(u8, entry.name, "timestamp")) continue;
        if (entry.kind != .file) {
            r.unnamed = true;
            continue;
        }
        try r.manifest(manifests, entry.name);
    }
    if (pruning) {
        const outputs = try cache.createDirPathOpen(io, "o", .{ .open_options = .{ .iterate = true } });
        try r.prune(manifests, outputs);
    }
    const t = r.totals;
    std.debug.print("zig_cache_restat: {d} manifests, {d} rewritten, {d} records updated, {d} changed, {d} unreadable", .{
        t.manifests, t.rewritten, t.updated, t.changed, t.unreadable,
    });
    std.debug.print(", {d} outputs read", .{t.hashed});
    if (pruning) std.debug.print(", {d} pruned with {d} output folders", .{ t.pruned, t.outputs });
    if (t.orphans > 0) std.debug.print(", {d} orphaned output folders", .{t.orphans});
    std.debug.print("\n", .{});
}
