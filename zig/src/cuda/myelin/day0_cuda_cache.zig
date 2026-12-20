//! Hardware-keyed atomic persistent CUDA Day-0 schedule cache and cross-model nearest-shape transfer.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const cg = @import("day0_cuda_codegen.zig");
const Allocator = std.mem.Allocator;

pub const max_cache_entries = 256;

pub const CacheEntry = struct {
    kind: cg.OpenKind,
    k: u32,
    n: u32,
    bits: u8 = 0,
    group: u16 = 0,
    genome: cg.CudaGenome,
    base_us: f64 = 0,
    best_us: f64 = 0,
    gain_pct: f64 = 0,
    bit_exact: bool = true,
};

/// Canonicalizes quant `(bits, group)` on an `OpenKey` for cache lookups and cross-model matching.
pub fn canonicalKey(key: cg.OpenKey) cg.OpenKey {
    var out = key;
    switch (key.kind) {
        .day0_qmv, .day0_qmm => {
            out.bits = if (key.bits > 0) key.bits else 4;
            out.group = if (key.group > 0) key.group else 64;
        },
        else => {
            out.bits = 0;
            out.group = 0;
        },
    }
    return out;
}

/// Converts a GPU name like `"NVIDIA GB10"` into a filesystem-safe slug `"nvidia-gb10"`.
pub fn chipSlug(chip_name: []const u8, buf: []u8) []const u8 {
    var len: usize = 0;
    var prev_dash = true;
    for (chip_name) |ch| {
        if (len >= buf.len) break;
        if (std.ascii.isAlphanumeric(ch)) {
            buf[len] = std.ascii.toLower(ch);
            len += 1;
            prev_dash = false;
        } else if (!prev_dash) {
            buf[len] = '-';
            len += 1;
            prev_dash = true;
        }
    }
    while (len > 0 and buf[len - 1] == '-') len -= 1;
    if (len == 0) {
        const fb = "unknown";
        const n = @min(fb.len, buf.len);
        @memcpy(buf[0..n], fb[0..n]);
        return buf[0..n];
    }
    return buf[0..len];
}

/// Resolves `<dir>/day0-cuda-sm<sm>-<chip_slug>.myelin` only when an explicit cache directory is given.
pub fn defaultCachePath(gpa: Allocator, override_dir: ?[]const u8, sm: u32, chip_name: []const u8) !?[]u8 {
    const d = override_dir orelse return null;
    if (d.len == 0) return null;
    var slug_buf: [64]u8 = undefined;
    const slug = chipSlug(chip_name, &slug_buf);
    const clean = std.mem.trimEnd(u8, d, "/\\");
    return try std.fmt.allocPrint(gpa, "{s}/day0-cuda-sm{d}-{s}.myelin", .{ clean, sm, slug });
}

/// Serializes one CUDA Day-0 winner in the `dc1` human-readable text format.
pub fn writeCacheLine(writer: anytype, e: CacheEntry) !void {
    try writer.print(
        "dc1 {d} {d} {d} {d} {d} | {d} {d} {d} {d} {d} {d} {d} {d} {d} {d} | {d:.3} {d:.3} {d:.2} {d}\n",
        .{
            @backingInt(e.kind),
            e.k,
            e.n,
            e.bits,
            e.group,
            e.genome.block_x,
            e.genome.warps,
            e.genome.cols_per_warp,
            e.genome.unroll,
            e.genome.vec_width,
            e.genome.tile_m,
            e.genome.tile_n,
            e.genome.tile_k,
            e.genome.smem_stages,
            e.genome.sm_arch,
            e.base_us,
            e.best_us,
            e.gain_pct,
            @intFromBool(e.bit_exact),
        },
    );
}

/// Parses one `dc1` line from a hardware-keyed CUDA Day-0 cache file; returns null on malformed lines.
pub fn parseCacheLine(line: []const u8) ?CacheEntry {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, "dc1 ")) return null;
    var it = std.mem.tokenizeAny(u8, trimmed[4..], " |");
    const kind_u8 = parseInt(u8, it.next()) orelse return null;
    const kind = cg.OpenKind.fromInt(kind_u8) orelse return null;
    const k = parseInt(u32, it.next()) orelse return null;
    const n = parseInt(u32, it.next()) orelse return null;
    const bits = parseInt(u8, it.next()) orelse return null;
    const group = parseInt(u16, it.next()) orelse return null;
    const bx = parseInt(u16, it.next()) orelse return null;
    const warps = parseInt(u8, it.next()) orelse return null;
    const cols = parseInt(u8, it.next()) orelse return null;
    const unroll = parseInt(u8, it.next()) orelse return null;
    const vec_w = parseInt(u8, it.next()) orelse return null;
    const tm = parseInt(u8, it.next()) orelse return null;
    const tn = parseInt(u8, it.next()) orelse return null;
    const tk = parseInt(u8, it.next()) orelse return null;
    const smem_st = parseInt(u8, it.next()) orelse return null;
    const sm_arch = parseInt(u16, it.next()) orelse return null;
    const base_us = parseFloat(it.next()) orelse return null;
    const best_us = parseFloat(it.next()) orelse return null;
    const gain_pct = parseFloat(it.next()) orelse return null;
    const bit_exact = (parseInt(u8, it.next()) orelse return null) != 0;
    if (k == 0 or n == 0 or bx == 0 or warps == 0 or cols == 0) return null;
    if (!std.math.isFinite(base_us) or !std.math.isFinite(best_us) or !std.math.isFinite(gain_pct)) return null;
    if (base_us <= 0 or best_us <= 0 or gain_pct < 0) return null;
    return .{
        .kind = kind,
        .k = k,
        .n = n,
        .bits = bits,
        .group = group,
        .genome = .{
            .block_x = bx,
            .warps = warps,
            .cols_per_warp = cols,
            .unroll = unroll,
            .vec_width = vec_w,
            .tile_m = tm,
            .tile_n = tn,
            .tile_k = tk,
            .smem_stages = smem_st,
            .sm_arch = sm_arch,
        },
        .base_us = base_us,
        .best_us = best_us,
        .gain_pct = gain_pct,
        .bit_exact = bit_exact,
    };
}

/// Hardware-keyed monotonic schedule cache with nearest-shape cross-model transfer.
pub const ScheduleCache = struct {
    path: ?[]u8 = null,
    entries: [max_cache_entries]CacheEntry = undefined,
    count: usize = 0,

    pub fn deinit(self: *ScheduleCache, gpa: Allocator) void {
        if (self.path) |p| gpa.free(p);
        self.path = null;
        self.count = 0;
    }

    /// Loads existing entries from disk, refusing symlinks, non-regular files, and >2 MiB files.
    pub fn load(self: *ScheduleCache, gpa: Allocator, io: std.Io, path: ?[]const u8) void {
        self.count = 0;
        const p = path orelse return;
        const data = readRegularNoFollow(gpa, io, p, 2 * 1024 * 1024) catch return;
        defer gpa.free(data);
        var lines = std.mem.splitScalar(u8, data, '\n');
        while (lines.next()) |line| {
            if (parseCacheLine(line)) |entry| _ = self.upsert(entry);
        }
    }

    /// Atomically persists the cache via temp-file + fsync + rename; refuses symlink targets.
    pub fn saveAtomic(self: *const ScheduleCache, gpa: Allocator, io: std.Io) bool {
        const p = self.path orelse return false;
        if (std.fs.path.dirname(p)) |dir| {
            std.Io.Dir.cwd().createDirPath(io, dir) catch return false;
        }
        if (std.Io.Dir.cwd().statFile(io, p, .{ .follow_symlinks = false })) |st| {
            if (st.kind == .sym_link or st.kind != .file) return false;
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return false,
        }
        var w: std.Io.Writer.Allocating = .init(gpa);
        defer w.deinit();
        w.writer.writeAll("# TensorFold Day-0 CUDA schedule cache v1\n") catch return false;
        for (self.entries[0..self.count]) |e| writeCacheLine(&w.writer, e) catch return false;
        platform.atomic_file.replace(gpa, p, &.{w.written()}) catch return false;
        return true;
    }

    /// Monotonically inserts or replaces an entry only if it strictly improves gain (or lowers best_us on tie).
    pub fn upsert(self: *ScheduleCache, incoming: CacheEntry) bool {
        if (!incoming.bit_exact) return false;
        const ck = canonicalKey(.{ .kind = incoming.kind, .k = incoming.k, .n = incoming.n, .bits = incoming.bits, .group = incoming.group });
        var e = incoming;
        e.bits = ck.bits;
        e.group = ck.group;
        e.genome = cg.normalizeGenome(ck, e.genome);
        for (self.entries[0..self.count]) |*cur| {
            if (cur.kind == e.kind and cur.k == e.k and cur.n == e.n and cur.bits == e.bits and cur.group == e.group) {
                const better = e.gain_pct > cur.gain_pct + 0.01 or
                    (@abs(e.gain_pct - cur.gain_pct) <= 0.01 and e.best_us > 0 and (cur.best_us == 0 or e.best_us < cur.best_us));
                if (!better) return false;
                cur.* = e;
                return true;
            }
        }
        if (self.count >= max_cache_entries) return false;
        self.entries[self.count] = e;
        self.count += 1;
        return true;
    }

    pub fn findExact(self: *const ScheduleCache, key: cg.OpenKey) ?CacheEntry {
        const ck = canonicalKey(key);
        for (self.entries[0..self.count]) |e| {
            if (e.bit_exact and e.kind == ck.kind and e.k == ck.k and e.n == ck.n and e.bits == ck.bits and e.group == ck.group) return e;
        }
        return null;
    }

    /// Returns up to `out.len` nearest-shape donor genomes (same kind/bits/group, log-space distance).
    pub fn findNearestTransfers(self: *const ScheduleCache, key: cg.OpenKey, out: []cg.CudaGenome) usize {
        const ck = canonicalKey(key);
        const Cand = struct { dist: f64, gain: f64, genome: cg.CudaGenome };
        var ranked: [max_cache_entries]Cand = undefined;
        var rc: usize = 0;
        const lk = @log(@as(f64, @floatFromInt(@max(ck.k, 1))));
        const ln = @log(@as(f64, @floatFromInt(@max(ck.n, 1))));
        for (self.entries[0..self.count]) |e| {
            if (!e.bit_exact or e.kind != ck.kind or e.bits != ck.bits or e.group != ck.group) continue;
            if (e.k == ck.k and e.n == ck.n) continue;
            if (e.gain_pct <= 0.0) continue;
            const dk = @abs(lk - @log(@as(f64, @floatFromInt(@max(e.k, 1)))));
            const dn = @abs(ln - @log(@as(f64, @floatFromInt(@max(e.n, 1)))));
            ranked[rc] = .{ .dist = dk + dn, .gain = e.gain_pct, .genome = cg.normalizeGenome(ck, e.genome) };
            rc += 1;
        }
        std.mem.sort(Cand, ranked[0..rc], {}, struct {
            fn less(_: void, a: Cand, b: Cand) bool {
                if (@abs(a.dist - b.dist) > 1e-6) return a.dist < b.dist;
                return a.gain > b.gain;
            }
        }.less);
        var n_out: usize = 0;
        for (ranked[0..rc]) |c| {
            if (n_out >= out.len) break;
            var dup = false;
            for (out[0..n_out]) |prev| if (prev.eql(c.genome)) {
                dup = true;
                break;
            };
            if (dup) continue;
            out[n_out] = c.genome;
            n_out += 1;
        }
        return n_out;
    }
};

fn parseInt(comptime T: type, tok: ?[]const u8) ?T {
    return std.fmt.parseInt(T, tok orelse return null, 10) catch null;
}

fn parseFloat(tok: ?[]const u8) ?f64 {
    return std.fmt.parseFloat(f64, tok orelse return null) catch null;
}

fn readRegularNoFollow(gpa: Allocator, io: std.Io, path: []const u8, max_bytes: usize) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    const parent_path = std.fs.path.dirname(path) orelse ".";
    const leaf = std.fs.path.basename(path);
    if (leaf.len == 0) return error.InvalidPath;
    var parent_dir = try cwd.openDir(io, parent_path, .{ .follow_symlinks = false });
    defer parent_dir.close(io);
    const st = try parent_dir.statFile(io, leaf, .{ .follow_symlinks = false });
    if (st.kind != .file or st.size == 0 or st.size > max_bytes) return error.InvalidCacheFile;
    var f = if (comptime builtin.os.tag == .windows)
        try parent_dir.openFile(io, leaf, .{ .allow_directory = false, .follow_symlinks = false })
    else blk: {
        var flags: std.posix.O = .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true };
        if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;
        const fd = try std.posix.openat(parent_dir.handle, leaf, flags, 0);
        break :blk std.Io.File{ .handle = fd, .flags = .{ .nonblocking = false } };
    };
    defer f.close(io);
    const fst = try f.stat(io);
    if (fst.kind != .file or fst.size == 0 or fst.size > max_bytes) return error.InvalidCacheFile;
    const buf = try gpa.alloc(u8, @intCast(fst.size + 1));
    defer gpa.free(buf);
    const got = try f.readPositionalAll(io, buf, 0);
    if (got > max_bytes) return error.InvalidCacheFile;
    return gpa.dupe(u8, buf[0..got]);
}
