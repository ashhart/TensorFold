//! Persistent hardware-keyed Day-0 Vulkan kernel cache and nearest-shape cross-model schedule transfer.
const std = @import("std");
const admit = @import("day0_admit.zig");
const cg = @import("day0_codegen.zig");
const os = @import("os.zig");
const cache_io = @import("pack_cache_io.zig");
const Allocator = std.mem.Allocator;

pub const max_cache_entries: usize = 256;

pub const CacheEntry = struct {
    key: cg.KernelKey,
    genome: cg.Day0Genome,
    base_us: f64 = 0.0,
    best_us: f64 = 0.0,
    gain_pct: f64 = 0.0,
    bit_exact: bool = true,
};

var save_seq: std.atomic.Value(u64) = .init(0);

/// Builds `<dir>/day0-vulkan-<vendor_id>-<device_id>.myelin` hardware-keyed cache path.
pub fn hardwareCachePath(a: Allocator, dir: []const u8, vendor_id: u32, device_id: u32) ![]u8 {
    const trimmed = std.mem.trimEnd(u8, dir, "/\\");
    return std.fmt.allocPrint(a, "{s}/day0-vulkan-{x:0>4}-{x:0>4}.myelin", .{ trimmed, vendor_id, device_id });
}

/// Serializes one verified Vulkan Day-0 schedule entry into the `v1` text line format.
pub fn formatCacheLine(a: Allocator, raw_e: CacheEntry) ![]u8 {
    const k = raw_e.key.canonical();
    const g = raw_e.genome;
    return std.fmt.allocPrint(
        a,
        "v1 {d} {d} {d} {d} {d} {d} {d} | {d} {d} {d} {d} {d} {d} {d} {d} | {d:.3} {d:.3} {d:.2} {d}\n",
        .{
            @backingInt(k.kind),
            k.k,
            k.n,
            @backingInt(k.dtype),
            @backingInt(k.quant_fmt),
            k.bits,
            k.group,
            g.subgroup_size,
            g.local_size_x,
            g.rows_per_wg,
            g.k_unroll,
            @intFromBool(g.vec4_loads),
            g.lds_tile,
            g.tile_m,
            g.tile_n,
            raw_e.base_us,
            raw_e.best_us,
            raw_e.gain_pct,
            @intFromBool(raw_e.bit_exact),
        },
    );
}

/// Parses one `v1` cache line; returns null on malformed lines, unknown enums, or non-finite timings.
pub fn parseCacheLine(line: []const u8) ?CacheEntry {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, "v1 ")) return null;
    var it = std.mem.tokenizeAny(u8, trimmed[3..], " |");

    const kind_u8 = parseInt(u8, it.next()) orelse return null;
    const kind = std.enums.fromInt(cg.KernelKind, kind_u8) orelse return null;
    if (!kind.isTunable()) return null;
    const k = parseInt(u32, it.next()) orelse return null;
    const n = parseInt(u32, it.next()) orelse return null;
    const dtype_u8 = parseInt(u8, it.next()) orelse return null;
    const dtype = std.enums.fromInt(cg.FloatDType, dtype_u8) orelse return null;
    const qfmt_u8 = parseInt(u8, it.next()) orelse return null;
    const quant_fmt = std.enums.fromInt(admit.QuantFormat, qfmt_u8) orelse return null;
    const bits = parseInt(u8, it.next()) orelse return null;
    const group = parseInt(u16, it.next()) orelse return null;

    const sg = parseInt(u8, it.next()) orelse return null;
    const lx = parseInt(u16, it.next()) orelse return null;
    const rwg = parseInt(u8, it.next()) orelse return null;
    const ku = parseInt(u8, it.next()) orelse return null;
    const v4 = (parseInt(u8, it.next()) orelse return null) != 0;
    const lds = parseInt(u16, it.next()) orelse return null;
    const tm = parseInt(u8, it.next()) orelse return null;
    const tn = parseInt(u8, it.next()) orelse return null;

    const base_us = parseFloat(it.next()) orelse return null;
    const best_us = parseFloat(it.next()) orelse return null;
    const gain_pct = parseFloat(it.next()) orelse return null;
    const bit_exact = (parseInt(u8, it.next()) orelse return null) != 0;
    if (!std.math.isFinite(base_us) or !std.math.isFinite(best_us) or !std.math.isFinite(gain_pct)) return null;

    const key = (cg.KernelKey{
        .kind = kind,
        .k = k,
        .n = n,
        .dtype = dtype,
        .quant_fmt = quant_fmt,
        .bits = bits,
        .group = group,
    }).canonical();
    return .{
        .key = key,
        .genome = .{
            .subgroup_size = sg,
            .local_size_x = lx,
            .rows_per_wg = rwg,
            .k_unroll = ku,
            .vec4_loads = v4,
            .lds_tile = lds,
            .tile_m = tm,
            .tile_n = tn,
        },
        .base_us = base_us,
        .best_us = best_us,
        .gain_pct = gain_pct,
        .bit_exact = bit_exact,
    };
}

fn parseInt(comptime T: type, tok: ?[]const u8) ?T {
    return std.fmt.parseInt(T, tok orelse return null, 10) catch null;
}

fn parseFloat(tok: ?[]const u8) ?f64 {
    return std.fmt.parseFloat(f64, tok orelse return null) catch null;
}

/// In-memory + atomic on-disk hardware cache supporting exact lookup and cross-model shape transfer.
pub const Day0Cache = struct {
    path: ?[]u8 = null,
    entries: [max_cache_entries]CacheEntry = undefined,
    count: usize = 0,

    pub fn init(a: Allocator, path_opt: ?[]const u8) Day0Cache {
        var self: Day0Cache = .{};
        self.path = if (path_opt) |p| a.dupe(u8, p) catch null else null;
        if (self.path != null) _ = self.load(a);
        return self;
    }

    pub fn deinit(self: *Day0Cache, a: Allocator) void {
        if (self.path) |p| a.free(p);
        self.path = null;
        self.count = 0;
    }

    pub fn load(self: *Day0Cache, a: Allocator) usize {
        const path = self.path orelse return 0;
        const data = os.readFileAlloc(a, path) catch return 0;
        defer a.free(data);
        var loaded: usize = 0;
        var it = std.mem.splitScalar(u8, data, '\n');
        while (it.next()) |line| {
            const e = parseCacheLine(line) orelse continue;
            if (!e.bit_exact) continue;
            self.upsert(e);
            loaded += 1;
        }
        return loaded;
    }

    /// Atomically persists all verified 0-ULP cache entries via exclusive temp file + rename.
    pub fn saveAtomic(self: *const Day0Cache, a: Allocator) !void {
        const path = self.path orelse return;
        if (std.mem.lastIndexOfAny(u8, path, "/\\")) |sep| {
            if (sep > 0) try os.makeDirs(a, path[0..sep]);
        }
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        for (self.entries[0..self.count]) |e| {
            if (!e.bit_exact) continue;
            const line = try formatCacheLine(a, e);
            defer a.free(line);
            try buf.appendSlice(a, line);
        }
        const seq = save_seq.fetchAdd(1, .monotonic);
        const tmp = try std.fmt.allocPrint(a, "{s}.tmp.{d}.{d}", .{ path, cache_io.currentPid(), seq });
        defer a.free(tmp);
        var sf = try cache_io.StreamFile.create(a, tmp);
        var renamed = false;
        defer if (!renamed) {
            sf.close();
            cache_io.removeFile(a, tmp);
        };
        try sf.writeAll(buf.items);
        sf.close();
        try cache_io.atomicRename(a, tmp, path);
        renamed = true;
    }

    pub fn upsert(self: *Day0Cache, raw_e: CacheEntry) void {
        if (!raw_e.bit_exact) return;
        var e = raw_e;
        e.key = raw_e.key.canonical();
        for (self.entries[0..self.count]) |*ex| {
            if (sameShapeKey(ex.key, e.key)) {
                if (e.gain_pct >= ex.gain_pct) ex.* = e;
                return;
            }
        }
        if (self.count < max_cache_entries) {
            self.entries[self.count] = e;
            self.count += 1;
            return;
        }
        var worst: usize = 0;
        for (1..self.count) |i| {
            if (self.entries[i].gain_pct < self.entries[worst].gain_pct) worst = i;
        }
        if (e.gain_pct >= self.entries[worst].gain_pct) self.entries[worst] = e;
    }

    pub fn findExact(self: *const Day0Cache, raw_key: cg.KernelKey) ?CacheEntry {
        const key = raw_key.canonical();
        for (self.entries[0..self.count]) |e| {
            if (e.bit_exact and sameShapeKey(e.key, key)) return e;
        }
        return null;
    }

    /// Finds up to `out.len` nearest-shape winners on this GPU via `|log(k/k')| + |log(n/n')|`.
    pub fn findNearestTransfers(
        self: *const Day0Cache,
        raw_key: cg.KernelKey,
        caps: cg.SubgroupCaps,
        out: []cg.Day0Genome,
    ) usize {
        const key = raw_key.canonical();
        const Match = struct { dist: f64, gain: f64, genome: cg.Day0Genome };
        var matches: [max_cache_entries]Match = undefined;
        var mcount: usize = 0;
        const kf: f64 = @floatFromInt(@max(key.k, 1));
        const nf: f64 = @floatFromInt(@max(key.n, 1));

        for (self.entries[0..self.count]) |e| {
            if (!e.bit_exact or e.gain_pct <= 0.0) continue;
            if (e.key.kind != key.kind or e.key.dtype != key.dtype) continue;
            if (e.key.quant_fmt != key.quant_fmt or e.key.bits != key.bits or e.key.group != key.group) continue;
            if (e.key.k == key.k and e.key.n == key.n) continue;
            if (!cg.isValidGenome(e.genome, key, caps)) continue;
            const ekf: f64 = @floatFromInt(@max(e.key.k, 1));
            const enf: f64 = @floatFromInt(@max(e.key.n, 1));
            const dist = @abs(@log(kf / ekf)) + @abs(@log(nf / enf));
            matches[mcount] = .{ .dist = dist, .gain = e.gain_pct, .genome = e.genome };
            mcount += 1;
        }
        if (mcount > 1) {
            std.mem.sort(Match, matches[0..mcount], {}, struct {
                fn lessThan(_: void, a: Match, b: Match) bool {
                    if (@abs(a.dist - b.dist) > 1e-9) return a.dist < b.dist;
                    return a.gain > b.gain;
                }
            }.lessThan);
        }
        var added: usize = 0;
        for (matches[0..mcount]) |m| {
            if (added >= out.len) break;
            var dup = false;
            for (out[0..added]) |ex| if (ex.eql(m.genome)) {
                dup = true;
                break;
            };
            if (!dup) {
                out[added] = m.genome;
                added += 1;
            }
        }
        return added;
    }
};

fn sameShapeKey(a: cg.KernelKey, b: cg.KernelKey) bool {
    return a.kind == b.kind and a.k == b.k and a.n == b.n and
        a.dtype == b.dtype and a.quant_fmt == b.quant_fmt and
        a.bits == b.bits and a.group == b.group;
}
