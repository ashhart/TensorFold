//! Self-describing prepared folders and checkpoint-free rank boot.
const std = @import("std");
const prepared = @import("prepared.zig");
const pk = @import("pack.zig");
const Config = @import("config.zig").Config;
const Io = std.Io;
const Allocator = std.mem.Allocator;
const quiet = @import("builtin").is_test;
const json = @import("prepared_json.zig");
const geometry = @import("prepared_geometry.zig");

pub const Tensor = struct { name: []const u8, info: pk.Info, marker: ?u32 = null };
pub const Manifest = struct {
    version: u32 = 2,
    image_version: u32 = prepared.version,
    sources: [32]u8,
    pack_digest: [32]u8,
    key: prepared.Key,
    config_json: []const u8,
    files: []const geometry.File,
    tensors: []const Tensor,
};

pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_PREPARED_ONLY", false);
}

pub fn entryFailure(tag: []const u8) error{PreparedEntryVerificationFailed} {
    if (!quiet) std.log.err("prepared-only: entry {s} failed verification; restore the checkpoint to rebuild", .{tag});
    return error.PreparedEntryVerificationFailed;
}

fn validHex(hex: []const u8) bool {
    if (hex.len != 64) return false;
    for (hex) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

pub fn select(a: Allocator, io: Io, dir: []const u8, rank: u32, explicit: ?[]const u8) ![]u8 {
    if (explicit) |hex| {
        if (!validHex(hex)) return error.InvalidPreparedKey;
        const lower = try a.dupe(u8, hex);
        defer a.free(lower);
        for (lower) |*c| c.* = std.ascii.toLower(c.*);
        return std.fmt.allocPrint(a, "{s}/{s}/rank{d}", .{ dir, lower, rank });
    }
    var parent = Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return error.NoPreparedKey;
    defer parent.close(io);
    var found: ?[]u8 = null;
    errdefer if (found) |s| a.free(s);
    var it = parent.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .directory or !validHex(e.name)) continue;
        var buf: [96]u8 = undefined;
        const child = try std.fmt.bufPrint(&buf, "{s}/rank{d}", .{ e.name, rank });
        var d = parent.openDir(io, child, .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        d.close(io);
        if (found != null) return error.AmbiguousPreparedKeys;
        found = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, child });
    }
    return found orelse error.NoPreparedKey;
}

pub const Boot = struct {
    manifest: std.json.Parsed(Manifest),
    cfg: Config,
    pack: pk.Pack,
    cache: prepared.Cache,
    owns_pack: bool = true,
    owns_cache: bool = true,

    pub fn deinit(b: *Boot) void {
        if (b.owns_cache) b.cache.deinit();
        if (b.owns_pack) b.pack.deinit();
        b.manifest.deinit();
    }

    pub fn takePack(b: *Boot) pk.Pack {
        std.debug.assert(b.owns_pack);
        b.owns_pack = false;
        return b.pack;
    }

    pub fn takeCache(b: *Boot) prepared.Cache {
        std.debug.assert(b.owns_cache);
        b.owns_cache = false;
        return b.cache;
    }

    pub fn check(b: *const Boot, key: prepared.Key) !void {
        const stored = b.manifest.value.key;
        if (stored.rank != key.rank or stored.world != key.world or stored.o_groups != key.o_groups or
            stored.dspark != key.dspark or stored.format != key.format or !std.meta.eql(stored.cuts, key.cuts) or
            !std.mem.eql(u32, stored.blocks, key.blocks)) return error.PreparedSettingsMismatch;
    }
};

pub fn fromEnv(a: Allocator, io: Io, rank: u32, world: u32, staged: bool) !?Boot {
    if (!try enabled()) return null;
    if (staged) return error.PreparedStageUnsupported;
    const env = @import("sys").environment;
    const dir = (try env.path("TF_DSV41_PREPARED", env.Process.get(.{}, "TF_DSV41_PREPARED"))) orelse
        return error.PreparedDirectoryRequired;
    return open(a, io, dir, rank, world, env.rawText("TF_DSV41_PREPARED_KEY")) catch |err| {
        if (!quiet) std.log.err("prepared-only: {t}; set TF_DSV41_PREPARED_KEY to one complete key or restore the checkpoint to rebuild", .{err});
        return err;
    };
}

pub fn open(a: Allocator, io: Io, dir: []const u8, rank: u32, world: u32, explicit: ?[]const u8) !Boot {
    const root = try select(a, io, dir, rank, explicit);
    errdefer a.free(root);
    const path = try std.fs.path.join(a, &.{ root, "manifest.json" });
    defer a.free(path);
    const bytes = try Io.Dir.cwd().readFileAlloc(io, path, a, .limited(json.manifest_limit));
    defer a.free(bytes);
    try json.check(bytes, json.manifest_limit);
    const parsed = try std.json.parseFromSlice(Manifest, a, bytes, .{ .allocate = .alloc_always });
    errdefer parsed.deinit();
    const m = &parsed.value;
    if (!std.mem.eql(u8, &m.sources, &prepared.sourcesDigest())) {
        if (!quiet) std.log.err("prepared folder was built by a different engine; restore the checkpoint to rebuild", .{});
        return error.PreparedSourcesMismatch;
    }
    if (m.version != 2 or m.image_version != prepared.version or m.files.len == 0 or
        m.files.len > 4096 or m.tensors.len > 1 << 20 or m.key.blocks.len > 128) return error.BadPreparedManifest;
    if (m.key.rank != rank or m.key.world != world) return error.PreparedSettingsMismatch;
    try json.check(m.config_json, json.config_limit);
    const cfg = try Config.parse(a, m.config_json);
    if (m.key.o_groups != cfg.o_groups or m.key.format != cfg.format) return error.BadPreparedManifest;
    if (m.key.blocks.len > cfg.allLayers()) return error.BadPreparedManifest;
    var seen: [128]bool = @splat(false);
    for (m.key.blocks) |block| {
        if (block >= cfg.allLayers() or seen[block]) return error.BadPreparedManifest;
        seen[block] = true;
    }
    const wanted = try prepared.keyFor(&cfg, rank, world, m.key.blocks, m.key.dspark);
    if (!std.meta.eql(wanted.cuts, m.key.cuts)) return error.BadPreparedManifest;
    var expected = try prepared.Cache.open(a, io, dir, m.pack_digest, m.key, false, true);
    defer expected.deinit();
    if (!std.mem.eql(u8, root, expected.root)) return error.PreparedKeyMismatch;
    var pack = pk.Pack.init(a);
    errdefer pack.deinit();
    const pa = pack.arena.allocator();
    var file_names: std.StringHashMapUnmanaged(void) = .empty;
    defer file_names.deinit(a);
    const markers = try markerBytes(a, m.tensors);
    defer a.free(markers);
    try snapshotMarkers(&pack, io, markers);
    for (m.files) |f| {
        try geometry.file(f);
        const entry = try file_names.getOrPut(a, f.name);
        if (entry.found_existing) return error.BadPreparedManifest;
        try pack.files.append(pa, try pa.dupe(u8, f.name));
    }
    var marker_offset: u64 = 0;
    for (m.tensors) |t| {
        try geometry.tensor(&cfg, t.name, t.info, m.files);
        if (pack.has(t.name)) return error.BadPreparedManifest;
        const name = try pa.dupe(u8, t.name);
        try pack.names.put(pa, name, t.info);
    }
    try geometry.ranges(a, pack.names.values());
    for (m.tensors, pack.names.values()) |t, *info| {
        info.file += 1;
        if (t.marker != null) {
            info.file = 0;
            info.start = marker_offset;
            marker_offset += 4;
        }
    }
    return .{ .manifest = parsed, .cfg = cfg, .pack = pack, .cache = .{
        .gpa = a,
        .io = io,
        .root = root,
        .write = false,
        .verify = true,
        .only = true,
        .pack_digest = m.pack_digest,
    } };
}

pub fn write(c: *const prepared.Cache, p: *const pk.Pack, key: prepared.Key) !void {
    if (!c.write) return;
    if (p.missing != 0) return error.CheckpointIndexMismatch;
    const a = c.gpa;
    const config_json = if (p.bound) |b| try b.readConfig(a) else blk: {
        const path = try std.fs.path.join(a, &.{ p.dir, "config.json" });
        defer a.free(path);
        break :blk try Io.Dir.cwd().readFileAlloc(c.io, path, a, .limited(64 << 20));
    };
    defer a.free(config_json);
    try json.check(config_json, json.config_limit);
    _ = try Config.parse(a, config_json);
    const files = try a.alloc(geometry.File, p.files.items.len);
    defer a.free(files);
    for (p.files.items, files, 0..) |name, *f, idx| {
        if (idx >= p.handles.items.len) return error.HeaderOnlyPack;
        const handle = p.handles.items[idx];
        var header: [8]u8 = undefined;
        if (try handle.readPositionalAll(c.io, &header, 0) != 8) return error.BadPreparedManifest;
        const size = try handle.length(c.io);
        const len = try @import("core").safetensors.headerSize(std.mem.readInt(u64, &header, .little), size);
        f.* = .{ .name = name, .size = size, .data_start = 8 + len };
    }
    const tensors = try a.alloc(Tensor, p.names.count());
    defer a.free(tensors);
    for (p.names.keys(), p.names.values(), tensors) |name, info, *t| {
        t.* = .{ .name = name, .info = info };
        if (std.mem.endsWith(u8, name, ".mul1") or std.mem.endsWith(u8, name, ".mcg")) {
            if (!info.is(.i32, &.{}) or info.nbytes != 4) return error.BadMarker;
            var value: [4]u8 = undefined;
            try p.read(c.io, info, .{ .offset = 0, .len = 4 }, &value);
            t.marker = std.mem.readInt(u32, &value, .little);
        }
    }
    const m: Manifest = .{ .sources = prepared.sourcesDigest(), .pack_digest = c.pack_digest, .key = key, .config_json = config_json, .files = files, .tensors = tensors };
    const bytes = try std.json.Stringify.valueAlloc(a, m, .{});
    defer a.free(bytes);
    try json.check(bytes, json.manifest_limit);
    const markers = try markerBytes(a, tensors);
    defer a.free(markers);
    try publish(c, "manifest.json", bytes);
}

fn publish(c: *const prepared.Cache, name: []const u8, bytes: []const u8) !void {
    const a = c.gpa;
    const path = try std.fs.path.join(a, &.{ c.root, name });
    defer a.free(path);
    const tmp = try std.fmt.allocPrint(a, "{s}.tmp", .{path});
    defer a.free(tmp);
    errdefer Io.Dir.cwd().deleteFile(c.io, tmp) catch {};
    try Io.Dir.cwd().writeFile(c.io, .{ .sub_path = tmp, .data = bytes });
    try Io.Dir.cwd().rename(tmp, Io.Dir.cwd(), path, c.io);
}

fn markerBytes(a: Allocator, tensors: []const Tensor) ![]u8 {
    var bytes: std.ArrayList(u8) = .empty;
    errdefer bytes.deinit(a);
    for (tensors) |t| {
        const marker = std.mem.endsWith(u8, t.name, ".mul1") or std.mem.endsWith(u8, t.name, ".mcg");
        if (marker != (t.marker != null)) return error.BadPreparedManifest;
        if (t.marker) |value| {
            if (t.info.rank != 0 or t.info.dtype != .i32 or t.info.nbytes != 4) return error.BadPreparedManifest;
            _ = @import("core").exl3_layout.fromMarker(value) catch return error.BadPreparedManifest;
            var buf: [4]u8 = undefined;
            std.mem.writeInt(u32, &buf, value, .little);
            try bytes.appendSlice(a, &buf);
        }
    }
    return bytes.toOwnedSlice(a);
}

fn snapshotMarkers(pack: *pk.Pack, io: Io, bytes: []const u8) !void {
    if (@import("builtin").os.tag != .linux) return error.PreparedPlatformUnsupported;
    const linux = std.os.linux;
    const rc = linux.memfd_create("dsv41-markers", linux.MFD.CLOEXEC | linux.MFD.ALLOW_SEALING);
    if (linux.errno(rc) != .SUCCESS) return error.PreparedMarkerSnapshotFailed;
    const f: Io.File = .{ .handle = @intCast(rc), .flags = .{ .nonblocking = false } };
    errdefer f.close(io);
    try f.writePositionalAll(io, bytes, 0);
    const seals = linux.F.SEAL_SEAL | linux.F.SEAL_SHRINK | linux.F.SEAL_GROW | linux.F.SEAL_WRITE;
    if (linux.errno(linux.fcntl(f.handle, linux.F.ADD_SEALS, seals)) != .SUCCESS)
        return error.PreparedMarkerSnapshotFailed;
    const pa = pack.arena.allocator();
    const name = try std.fmt.allocPrint(pa, "{d}", .{f.handle});
    try pack.handles.ensureUnusedCapacity(pa, 1);
    try pack.files.append(pa, name);
    pack.handles.appendAssumeCapacity(f);
    pack.io = io;
    pack.dir = "/proc/self/fd";
}
