const std = @import("std");
const pk = @import("pack.zig");
const names = @import("names.zig");
const Config = @import("config.zig").Config;
const exl3 = @import("core").exl3_layout;

pub const File = struct { name: []const u8, size: u64, data_start: u64 };

pub fn file(f: File) !void {
    if (f.name.len == 0 or f.name.len > 255 or std.mem.indexOfAny(u8, f.name, "/\\\x00") != null or
        std.mem.eql(u8, f.name, ".") or std.mem.eql(u8, f.name, "..") or
        f.data_start < 8 or f.data_start > f.size) return error.BadPreparedManifest;
}

pub fn tensor(c: *const Config, name: []const u8, i: pk.Info, files: []const File) !void {
    if (name.len == 0 or name.len > 255 or i.file >= files.len or i.rank > 4)
        return error.BadPreparedManifest;
    var size: u64 = i.dtype.size();
    for (i.shape[0..i.rank]) |d| {
        if (d == 0 or d > std.math.maxInt(u32)) return error.BadPreparedManifest;
        size = std.math.mul(u64, size, d) catch return error.BadPreparedManifest;
    }
    for (i.shape[i.rank..]) |d| if (d != 1) return error.BadPreparedManifest;
    const f = files[i.file];
    const end = std.math.add(u64, i.start, i.nbytes) catch return error.BadPreparedManifest;
    if (size != i.nbytes or end > f.size or i.start < f.data_start or
        size > std.math.maxInt(usize) or size > std.math.maxInt(i64)) return error.BadPreparedManifest;
    try model(c, name, i);
}

fn native(i: pk.Info, s: names.NativeSpec) !void {
    if (!s.store.accepts(i.dtype) or i.rank != s.rank) return error.BadPreparedManifest;
    for (s.dims(), i.dims()) |want, have| if (want != have) return error.BadPreparedManifest;
}

fn projection(c: *const Config, i: pk.Info, suffix: []const u8, k: u32, n: u32) !void {
    const ok = if (std.mem.eql(u8, suffix, "weight")) blk: {
        if (c.format == .release_fp8 and i.dtype == .i8) break :blk i.is(.i8, &.{ n, k / 2 });
        break :blk i.rank == 2 and i.shape[0] == n and i.shape[1] == k and
            (i.dtype == .bf16 or (c.format == .release_fp8 and i.dtype == .f8_e4m3));
    } else if (std.mem.eql(u8, suffix, "trellis")) blk: {
        if (i.dtype != .i16) break :blk false;
        const g = exl3.Group.fromShape(i.dims()) catch return error.BadPreparedManifest;
        break :blk g.k() == k and g.n() == n;
    } else if (std.mem.eql(u8, suffix, "suh")) i.is(.f16, &.{k}) else if (std.mem.eql(u8, suffix, "svh"))
        i.is(.f16, &.{n})
    else if (std.mem.eql(u8, suffix, "su")) i.is(.i16, &.{k / 16}) else if (std.mem.eql(u8, suffix, "sv"))
        i.is(.i16, &.{n / 16})
    else if (std.mem.eql(u8, suffix, "scale"))
        i.is(.f8_e8m0, &.{ (n + 31) / 32, (k + 31) / 32 }) or i.is(.f8_e8m0, &.{ n, k / 32 })
    else
        true;
    if (!ok) return error.BadPreparedManifest;
}

fn projected(c: *const Config, name: []const u8, i: pk.Info, prefix: []const u8, k: u32, n: u32) !bool {
    if (!std.mem.startsWith(u8, name, prefix) or name.len <= prefix.len or name[prefix.len] != '.') return false;
    try projection(c, i, name[prefix.len + 1 ..], k, n);
    return true;
}

fn model(c: *const Config, name: []const u8, i: pk.Info) !void {
    if (std.mem.startsWith(u8, name, "layers.")) {
        const rest = name["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.BadPreparedManifest;
        const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return error.BadPreparedManifest;
        if (layer >= c.layers) return error.BadPreparedManifest;
        const suffix = rest[dot + 1 ..];
        if (std.mem.eql(u8, suffix, "engram.embed.weight") or std.mem.eql(u8, suffix, "engram.embed.scale")) {
            const idx = std.mem.indexOfScalar(u32, c.engram_layers.items(), layer) orelse return error.BadPreparedManifest;
            const weight = std.mem.endsWith(u8, suffix, "weight");
            if (!i.is(if (weight) .f8_e4m3 else .f8_e8m0, &.{ @intCast(c.engram_rows.items()[idx]), if (weight) 256 else 8 }))
                return error.BadPreparedManifest;
            return;
        }
    }
    const bound = @max(c.vocab, c.heads * c.head_dim);
    for (i.dims()) |d| if (d > bound) return error.BadPreparedManifest;
    for ((try names.topNatives(c)).items()) |s| if (std.mem.eql(u8, name, s.suffix)) return native(i, s);
    if (try projected(c, name, i, "head", c.hidden, c.vocab)) return;
    const mtp = std.mem.startsWith(u8, name, "mtp.");
    if (!mtp and !std.mem.startsWith(u8, name, "layers.")) return;
    const rest = name[if (mtp) @as(usize, 4) else 7..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.BadPreparedManifest;
    const index = std.fmt.parseInt(u32, rest[0..dot], 10) catch return error.BadPreparedManifest;
    if (index >= (if (mtp) c.mtp_layers else c.layers)) return error.BadPreparedManifest;
    const layer = if (mtp) c.layers + index else index;
    const suffix = rest[dot + 1 ..];
    for ((try names.blockNatives(c, layer)).items()) |s| if (std.mem.eql(u8, suffix, s.suffix)) return native(i, s);
    if (mtp) for ((try names.dsparkNatives(c)).items()) |s| {
        if (std.mem.eql(u8, suffix, s.suffix)) return native(i, s);
    };
    if (mtp and std.mem.eql(u8, suffix, "confidence_head.proj.weight")) {
        if (!names.Store.param.accepts(i.dtype) or
            i.nbytes / i.dtype.size() != @as(u64, c.hidden) + c.dspark_markov_rank)
            return error.BadPreparedManifest;
        return;
    }
    if (std.mem.startsWith(u8, suffix, "ffn.experts.")) {
        const tail = suffix["ffn.experts.".len..];
        const sep = std.mem.indexOfScalar(u8, tail, '.') orelse return error.BadPreparedManifest;
        const expert = std.fmt.parseInt(u32, tail[0..sep], 10) catch return error.BadPreparedManifest;
        if (expert >= c.expertsOf(layer).count) return error.BadPreparedManifest;
        inline for (std.meta.tags(names.ExpertProj)) |p| {
            const kn = p.kn(c);
            if (try projected(c, tail[sep + 1 ..], i, @tagName(p), kn[0], kn[1])) return;
        }
        return error.BadPreparedManifest;
    }
    if (c.format == .exl3) {
        for ((try names.blockGroups(c, layer, 0, 1, true)).items()) |s| {
            if (c.isBackbone(layer)) if (names.plainOf(s)) |plain| {
                if (std.mem.eql(u8, suffix, plain.suffix)) return native(i, plain);
            };
            var buf: [128]u8 = undefined;
            const prefix = if (s.proj == .wo_a) try std.fmt.bufPrint(&buf, "{s}.{d}", .{ s.suffix, s.slice }) else s.suffix;
            if (try projected(c, suffix, i, prefix, s.k, s.n)) return;
        }
    } else {
        for ((try names.releaseBlocks(c, layer, true)).items()) |s| {
            const k = if (s.proj == .engram_wkv) c.hashCols() * c.engram_head_dim else s.k;
            const n = if (s.proj == .engram_wkv) (c.hc_mult + 1) * c.hidden else if (s.proj == .wo_a) c.o_groups * s.n else s.n;
            if (try projected(c, suffix, i, s.suffix, k, n)) return;
        }
    }
}

pub fn ranges(a: std.mem.Allocator, infos: []const pk.Info) !void {
    const sorted = try a.dupe(pk.Info, infos);
    defer a.free(sorted);
    std.mem.sort(pk.Info, sorted, {}, struct {
        fn less(_: void, l: pk.Info, r: pk.Info) bool {
            return if (l.file == r.file) l.start < r.start else l.file < r.file;
        }
    }.less);
    var previous: ?pk.Info = null;
    for (sorted) |i| {
        if (previous) |p| if (p.file == i.file and i.start -| p.start < p.nbytes) return error.BadPreparedManifest;
        previous = i;
    }
}
