//! A recipe's identity: backend, GPU, driver, engine build and checkpoint, hashed canonically with SHA-256.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const digest_cache = @import("digest_cache.zig");

pub const max_field_len: usize = 256;

/// Every field takes part in the id; a recipe applies only where each one is byte-equal.
pub const Fingerprint = struct {
    /// "cuda", "metal" or "hip".
    backend: []const u8,
    /// The serving GPU's name as the OS or driver lists it ("NVIDIA GeForce RTX 5090", "Apple M4 Max").
    device: []const u8,
    /// The GPU architecture: "sm_120", "gfx942", or an Apple chip's generation and tier ("apple_m4_max").
    arch: []const u8,
    /// The device's memory tier: a power-of-two floor of its GiB (unified memory counts the system's); 0 unknown.
    memory_tier_gib: u32,
    /// The GPU driver's version, or the OS version where the driver ships with it (macOS); never "unknown".
    driver: []const u8,
    /// This binary: its release version, with the executable's size and modification time on a development build.
    engine: []const u8,
    /// The checkpoint's config.json model_type.
    model_type: []const u8,
    /// The checkpoint's stored format: its quantization method, else its dtype.
    model_format: []const u8,
    /// SHA-256 over every checkpoint file's path and content: weights, config, tokenizer and chat template.
    model_id: []const u8,
};

/// Which part of a fingerprint differs: the place a rejected recipe was made for.
pub const Part = enum {
    device,
    engine,
    model,

    pub fn label(p: Part) []const u8 {
        return @tagName(p);
    }
};

const Field = struct { name: []const u8, part: Part };
const fields = [_]Field{
    .{ .name = "backend", .part = .device },
    .{ .name = "device", .part = .device },
    .{ .name = "arch", .part = .device },
    .{ .name = "memory_tier_gib", .part = .device },
    .{ .name = "driver", .part = .device },
    .{ .name = "engine", .part = .engine },
    .{ .name = "model_type", .part = .model },
    .{ .name = "model_format", .part = .model },
    .{ .name = "model_id", .part = .model },
};

comptime {
    const info = @typeInfo(Fingerprint).@"struct";
    if (info.field_names.len != fields.len) @compileError("tune_fingerprint: every Fingerprint field needs a part");
    for (info.field_names, fields) |n, g| if (!std.mem.eql(u8, n, g.name)) @compileError("tune_fingerprint: field order");
}

/// Every text field is non-empty printable ASCII within `max_field_len`; an unknown driver or arch is no identity.
pub fn validate(fp: Fingerprint) error{InvalidFingerprint}!void {
    const unknown = std.mem.eql(u8, fp.driver, "unknown") or std.mem.endsWith(u8, fp.arch, "unknown");
    if (unknown) return error.InvalidFingerprint;
    inline for (fields) |f| {
        const v = @field(fp, f.name);
        if (@TypeOf(v) == []const u8) {
            if (v.len == 0 or v.len > max_field_len) return error.InvalidFingerprint;
            for (v) |ch| if (ch < 0x20 or ch > 0x7e) return error.InvalidFingerprint;
        }
    }
}

/// SHA-256 over each field's name, length and bytes in declaration order; integers as little-endian u64.
pub fn digest(fp: Fingerprint) [32]u8 {
    var h = Sha256.init(.{});
    h.update("tensorfold-tune-fingerprint-v1\n");
    inline for (fields) |f| {
        const v = @field(fp, f.name);
        h.update(f.name);
        h.update("=");
        if (@TypeOf(v) == []const u8) {
            var len: [8]u8 = undefined;
            std.mem.writeInt(u64, &len, v.len, .little);
            h.update(&len);
            h.update(v);
        } else {
            var n: [8]u8 = undefined;
            std.mem.writeInt(u64, &n, v, .little);
            h.update(&n);
        }
        h.update("\n");
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// The lowercase hex id a recipe's file is named by.
pub fn id(fp: Fingerprint) [64]u8 {
    return std.fmt.bytesToHex(digest(fp), .lower);
}

/// The first part in which `a` and `b` differ, or null when every field is equal.
pub fn mismatch(a: Fingerprint, b: Fingerprint) ?Part {
    inline for (fields) |f| {
        const x = @field(a, f.name);
        const y = @field(b, f.name);
        const same = if (@TypeOf(x) == []const u8) std.mem.eql(u8, x, y) else x == y;
        if (!same) return f.part;
    }
    return null;
}

/// The power-of-two floor of `bytes` in GiB (rounded to the nearest GiB first); 0 for less than half a GiB.
pub fn memoryTier(bytes: u64) u32 {
    const gib: u64 = (bytes + (1 << 29)) >> 30;
    if (gib == 0) return 0;
    const tier = @as(u64, 1) << @intCast(63 - @clz(gib));
    return @intCast(@min(tier, std.math.maxInt(u32)));
}

pub fn dupe(a: Allocator, fp: Fingerprint) !Fingerprint {
    var out: Fingerprint = fp;
    // blank first: a partial copy frees only what it allocated, an empty slice being no allocation
    inline for (fields) |f| if (@TypeOf(@field(out, f.name)) == []const u8) {
        @field(out, f.name) = "";
    };
    errdefer free(a, out);
    inline for (fields) |f| if (@TypeOf(@field(out, f.name)) == []const u8) {
        @field(out, f.name) = try a.dupe(u8, @field(fp, f.name));
    };
    return out;
}

pub fn free(a: Allocator, fp: Fingerprint) void {
    inline for (fields) |f| if (@TypeOf(@field(fp, f.name)) == []const u8) a.free(@field(fp, f.name));
}

pub const ModelIdentity = struct {
    format: []const u8,
    id: [64]u8,
};

const max_config_bytes: usize = 4 << 20;
pub const max_model_depth: usize = 8;
pub const max_model_files: usize = 4096;

fn lessName(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.lessThan(u8, x, y);
}

/// Each file under `dir`/`rel` the engine could open, relative to `dir`: hidden top-level files too; symlinks followed.
const Paths = std.ArrayList([]const u8);

fn collect(a: Allocator, io: std.Io, dir: []const u8, rel: []const u8, depth: usize, out: *Paths) !void {
    if (depth > max_model_depth) return error.CheckpointTooDeep;
    const here = if (rel.len == 0) dir else try std.fs.path.join(a, &.{ dir, rel });
    var folder = try std.Io.Dir.cwd().openDir(io, here, .{ .iterate = true });
    defer folder.close(io);
    var it = folder.iterate();
    while (try it.next(io)) |entry| {
        if (entry.name.len == 0 or std.mem.eql(u8, entry.name, ".") or std.mem.eql(u8, entry.name, "..")) continue;
        const hidden = entry.name[0] == '.';
        // an index may name a top-level shard starting with '.' (checkpoint_names.shardName), never a nested one
        if (hidden and rel.len != 0) continue;
        if (hidden and entry.kind == .directory) continue;
        const kind = switch (entry.kind) {
            .file, .directory => entry.kind,
            // a symlink counts as what it points at; a dangling one leaves the checkpoint unidentified
            else => (try folder.statFile(io, entry.name, .{})).kind,
        };
        // hidden folders are a hub client's or VCS's bookkeeping (.cache, .git), never loaded weights
        if (hidden and kind != .file) continue;
        const path = if (rel.len == 0) try a.dupe(u8, entry.name) else try std.fs.path.join(a, &.{ rel, entry.name });
        switch (kind) {
            .file => {
                if (out.items.len == max_model_files) return error.CheckpointTooLarge;
                try out.append(a, path);
            },
            .directory => try collect(a, io, dir, path, depth + 1, out),
            else => {},
        }
    }
}

/// Streams a file through SHA-256 for the digest cache.
const FileSha = struct {
    io: std.Io,
    buffer: []u8,

    pub fn read(r: FileSha, f: std.Io.File, size: u64) !digest_cache.Value {
        var h = Sha256.init(.{});
        var at: u64 = 0;
        while (at < size) {
            const want: usize = @intCast(@min(r.buffer.len, size - at));
            if (try f.readPositionalAll(r.io, r.buffer[0..want], at) != want) return error.CheckpointFileShrank;
            h.update(r.buffer[0..want]);
            at += want;
        }
        return .{ .sha256 = h.finalResult() };
    }
};

/// The checkpoint at `dir`: its format, and an id over each file's relative path and every byte of its content.
pub fn modelIdentity(a: Allocator, io: std.Io, dir: []const u8) !ModelIdentity {
    const root = try digest_cache.environmentRoot(a);
    defer if (root) |path| a.free(path);
    return modelIdentityCached(a, io, dir, root);
}

/// `modelIdentity` with each file's digest reused from, or recorded in, the verified cache at `root`; null: none.
pub fn modelIdentityCached(a: Allocator, io: std.Io, dir: []const u8, root: ?[]const u8) !ModelIdentity {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const config_path = try std.fs.path.join(aa, &.{ dir, "config.json" });
    const config = try std.Io.Dir.cwd().readFileAlloc(io, config_path, aa, .limited(max_config_bytes));
    var files: Paths = .empty;
    try collect(aa, io, dir, "", 0, &files);
    std.mem.sort([]const u8, files.items, {}, lessName);
    const buffer = try a.alloc(u8, 8 << 20);
    defer a.free(buffer);
    var h = Sha256.init(.{});
    h.update("tensorfold-tune-model-v2\n");
    var n: [8]u8 = undefined;
    std.mem.writeInt(u64, &n, files.items.len, .little);
    h.update(&n);
    const cache: digest_cache.Cache = .{ .root = root };
    const reader: FileSha = .{ .io = io, .buffer = buffer };
    for (files.items) |rel| {
        const got = try cache.get(aa, io, try std.fs.path.join(aa, &.{ dir, rel }), false, reader);
        std.mem.writeInt(u64, &n, rel.len, .little);
        h.update(&n);
        h.update(rel);
        h.update(&got.value.sha256);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return .{ .format = try formatOf(a, config), .id = std.fmt.bytesToHex(out, .lower) };
}

/// config.json's quantization_config.quant_method, else torch_dtype or dtype, else "unknown"; owned by `a`.
pub fn formatOf(a: Allocator, config: []const u8) ![]const u8 {
    const parsed = std.json.parseFromSlice(std.json.Value, a, config, .{}) catch return a.dupe(u8, "unknown");
    defer parsed.deinit();
    if (parsed.value != .object) return a.dupe(u8, "unknown");
    const obj = parsed.value.object;
    if (obj.get("quantization_config")) |q| if (q == .object) if (q.object.get("quant_method")) |m| if (m == .string) if (printable(m.string))
        return a.dupe(u8, m.string);
    for ([_][]const u8{ "torch_dtype", "dtype" }) |key| if (obj.get(key)) |d| if (d == .string) if (printable(d.string))
        return a.dupe(u8, d.string);
    return a.dupe(u8, "unknown");
}

fn printable(text: []const u8) bool {
    if (text.len == 0 or text.len > max_field_len) return false;
    for (text) |ch| if (ch < 0x20 or ch > 0x7e) return false;
    return true;
}
