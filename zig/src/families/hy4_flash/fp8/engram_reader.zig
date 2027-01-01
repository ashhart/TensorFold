//! Hy4-flash Engram row reader: NVMe O_DIRECT (`engram_rows`, LRU) and resident RAM slice (`15.37 GiB` @ TP=4).
const std = @import("std");
const builtin = @import("builtin");
const er = @import("engram_nvme.zig");
const config = @import("config.zig");
const engram_hash = @import("engram_hash.zig");
const partition = @import("partition.zig");
const ep = @import("../engram_fp8.zig");
const pack = @import("engram_pack.zig");

const Config = config.Config;
const Io = std.Io;

pub const Mode = enum { nvme, resident };
pub const default_cache_rows: u32 = 262144;

pub const Rank = struct { rank: usize = 0, world: usize = 1 };

/// Hashes `tokens` at `positions` into this rank's `part.heads` global row ids and active mask.
pub fn hashRank(c: Config, slot: usize, part: partition.Engram, map: []const u8, tokens: []const u32, positions: []const u32, out_idx: []i64, out_mask: []u8) !void {
    if (tokens.len != positions.len or out_mask.len != tokens.len or out_idx.len != tokens.len * part.heads.len) return error.BadEngramArgs;
    const l = &engram_hash.layers[slot];
    for (tokens, 0..) |tok, i| {
        out_mask[i] = @intFromBool(!c.isEngramMasked(tok));
        const all = engram_hash.rows(l, map, tokens, positions, i, c.engram_pad);
        const dst = out_idx[i * part.heads.len ..][0..part.heads.len];
        for (dst, all[part.heads.lo..][0..part.heads.len]) |*o, id| o.* = id;
    }
}

fn loadResidentSlice(gpa: std.mem.Allocator, io: Io, path: []const u8, base_offset: u64, row_bytes: usize, share: partition.Share) ![]u8 {
    const total_bytes = try std.math.mul(usize, share.len, row_bytes);
    const buf = try gpa.alloc(u8, total_bytes);
    errdefer gpa.free(buf);
    const file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const start_off = base_offset + @as(u64, share.lo) * row_bytes;
    const step: usize = 64 << 20;
    var done: usize = 0;
    while (done < total_bytes) {
        const k = @min(step, total_bytes - done);
        const off = start_off + done;
        if (try file.readPositionalAll(io, buf[done..][0..k], off) != k) return error.ShortRead;
        if (comptime builtin.os.tag == .linux) {
            _ = std.os.linux.fadvise(file.handle, @intCast(off & ~@as(u64, 4095)), @intCast(k), std.os.linux.POSIX_FADV.DONTNEED);
        }
        done += k;
    }
    return buf;
}

pub const ResidentAffine = struct {
    words: []u8,
    scales: []u8,
    biases: []u8,
    bits: u8,
};

pub const Reader = struct {
    gpa: std.mem.Allocator,
    c: Config,
    at: Rank,
    part: partition.Engram,
    mode: Mode,
    row_bytes: usize = ep.row_bytes,
    slots: []usize,
    shares: []partition.Share,
    nvme: ?*er.Rows = null,
    resident: [][]u8 = &.{},
    resident_affine: []?ResidentAffine = &.{},

    /// Opens `slots` (`0..4` for layers `1, 11, 21, 31`) from `.hy4e` (FP8) or safetensors shards (BF16/affine).
    pub fn open(gpa: std.mem.Allocator, io: Io, dir: []const u8, c: Config, at: Rank, slots_in: []const usize, mode: Mode, cache_rows: u32) !Reader {
        if (slots_in.len == 0) return error.NoEngramLayers;
        var why: config.Why = .{};
        try engram_hash.check(c, &why);
        const part = try partition.Engram.of(c, at.rank, at.world);
        const slots = try gpa.dupe(usize, slots_in);
        errdefer gpa.free(slots);
        const shares = try gpa.alloc(partition.Share, slots.len);
        errdefer gpa.free(shares);
        const rb: usize = if (c.engram_fp8_embedding) ep.row_bytes else c.engram_dim * 2;

        var paths = try gpa.alloc([]u8, slots.len);
        var paths_made: usize = 0;
        defer {
            for (paths[0..paths_made]) |p| gpa.free(p);
            gpa.free(paths);
        }
        var bases = try gpa.alloc(u64, slots.len);
        defer gpa.free(bases);
        var affines = try gpa.alloc(?er.AffineSpec, slots.len);
        defer gpa.free(affines);
        @memset(affines, null);
        var specs = try gpa.alloc(er.OpenSpec, slots.len);
        defer gpa.free(specs);

        for (slots, 0..) |slot, i| {
            if (slot >= config.engram_layers) return error.BadEngramSlot;
            const layer: usize = c.engram_ids[slot] - 1;
            var total_rows: u64 = 0;
            for (c.engram_sizes[slot]) |sz| total_rows += sz;
            if (c.engram_fp8_embedding) {
                var nbuf: [64]u8 = undefined;
                const p = try std.fs.path.join(gpa, &.{ dir, try ep.fileName(&nbuf, layer) });
                paths[i] = p;
                paths_made += 1;
                bases[i] = ep.header_bytes;

                const file = try Io.Dir.cwd().openFile(io, p, .{});
                defer file.close(io);
                var hb: [ep.header_bytes]u8 = undefined;
                if (try file.readPositionalAll(io, &hb, 0) != ep.header_bytes) return error.BadHy4EngramPack;
                const h = try ep.Header.parse(&hb, try file.length(io));
                if (h.layer != layer or ep.dim != c.engram_dim or h.rows != total_rows) return error.BadHy4EngramPack;
            } else {
                const bf: ?pack.TableLoc = pack.locateBf16Table(gpa, io, dir, layer) catch |e| switch (e) {
                    error.UnexpectedTensor => null,
                    else => return e,
                };
                if (bf) |loc| {
                    paths[i] = loc.shard_path;
                    paths_made += 1;
                    bases[i] = loc.data_offset;
                    if (loc.rows != total_rows) return error.UnexpectedTensor;
                } else {
                    const aloc = try pack.locateAffineTable(gpa, io, dir, layer);
                    paths[i] = aloc.shard_path;
                    paths_made += 1;
                    bases[i] = aloc.weights_offset;
                    affines[i] = .{ .scales_offset = aloc.scales_offset, .biases_offset = aloc.biases_offset, .bits = aloc.bits };
                    if (aloc.rows != total_rows) return error.UnexpectedTensor;
                }
            }
            const share = part.rows(c, slot);
            shares[i] = share;
            specs[i] = .{
                .path = paths[i],
                .base_offset = bases[i],
                .lo = share.lo,
                .len = share.len,
                .row_bytes = @intCast(rb),
                .affine = affines[i],
            };
        }

        var r: Reader = .{ .gpa = gpa, .c = c, .at = at, .part = part, .mode = mode, .row_bytes = rb, .slots = slots, .shares = shares };
        switch (mode) {
            .nvme => {
                const cap = @max(cache_rows, 4096);
                r.nvme = if (@hasDecl(er.Rows, "openSpecsWithIo") and builtin.os.tag != .linux and builtin.os.tag != .macos)
                    try er.Rows.openSpecsWithIo(gpa, io, specs, cap)
                else
                    try er.Rows.open(gpa, io, specs, cap);
            },
            .resident => {
                const res = try gpa.alloc([]u8, slots.len);
                @memset(res, &.{});
                const res_aff = try gpa.alloc(?ResidentAffine, slots.len);
                @memset(res_aff, null);
                errdefer {
                    for (res) |s| if (s.len > 0) gpa.free(s);
                    gpa.free(res);
                    for (res_aff) |ra| if (ra) |a| {
                        gpa.free(a.words);
                        gpa.free(a.scales);
                        gpa.free(a.biases);
                    };
                    gpa.free(res_aff);
                }
                for (paths, bases, affines, shares, res, res_aff) |p, base_off, aff_opt, share, *dst, *dst_aff| {
                    if (aff_opt) |aff| {
                        const wb: usize = ep.dim * @as(usize, aff.bits) / 8;
                        const wbuf = try loadResidentSlice(gpa, io, p, base_off, wb, share);
                        errdefer gpa.free(wbuf);
                        const sbuf = try loadResidentSlice(gpa, io, p, aff.scales_offset, 6, share);
                        errdefer gpa.free(sbuf);
                        const bbuf = try loadResidentSlice(gpa, io, p, aff.biases_offset, 6, share);
                        dst_aff.* = .{ .words = wbuf, .scales = sbuf, .biases = bbuf, .bits = aff.bits };
                    } else {
                        dst.* = try loadResidentSlice(gpa, io, p, base_off, rb, share);
                    }
                }
                r.resident = res;
                r.resident_affine = res_aff;
            },
        }
        return r;
    }

    pub fn close(r: *Reader) void {
        if (r.nvme) |n| n.close();
        for (r.resident) |s| if (s.len > 0) r.gpa.free(s);
        if (r.resident.len > 0) r.gpa.free(r.resident);
        for (r.resident_affine) |ra| if (ra) |a| {
            r.gpa.free(a.words);
            r.gpa.free(a.scales);
            r.gpa.free(a.biases);
        };
        if (r.resident_affine.len > 0) r.gpa.free(r.resident_affine);
        r.gpa.free(r.shares);
        r.gpa.free(r.slots);
        r.* = undefined;
    }

    pub fn indexOfSlot(r: *const Reader, slot: usize) ?usize {
        return std.mem.indexOfScalar(usize, r.slots, slot);
    }

    /// Starts async NVMe prefetch of `idx` for `slot_idx` (no-op in resident mode after range check).
    pub fn issue(r: *Reader, slot_idx: usize, idx: []const i64) !void {
        if (slot_idx >= r.slots.len) return error.BadEngramSlot;
        switch (r.mode) {
            .nvme => try r.nvme.?.issue(slot_idx, idx),
            .resident => {
                const sh = r.shares[slot_idx];
                for (idx) |id| if (id < 0 or @as(usize, @intCast(id)) < sh.lo or @as(usize, @intCast(id)) >= sh.lo + sh.len)
                    return error.EngramRowOutsideShard;
            },
        }
    }

    /// Fetches `idx` (`[idx.len]` global row ids in this rank's share) as contiguous `r.row_bytes` records into `out`.
    pub fn fetch(r: *Reader, slot_idx: usize, idx: []const i64, out: []u8) !void {
        if (slot_idx >= r.slots.len) return error.BadEngramSlot;
        const rb = r.row_bytes;
        if (out.len != try std.math.mul(usize, idx.len, rb)) return error.BadEngramRows;
        switch (r.mode) {
            .nvme => try r.nvme.?.rawRows(slot_idx, idx, out),
            .resident => {
                const sh = r.shares[slot_idx];
                if (slot_idx < r.resident_affine.len and r.resident_affine[slot_idx] != null) {
                    const aff = r.resident_affine[slot_idx].?;
                    const wb: usize = ep.dim * @as(usize, aff.bits) / 8;
                    for (idx, 0..) |id, k| {
                        if (id < 0) return error.EngramRowOutsideShard;
                        const u: usize = @intCast(id);
                        if (u < sh.lo or u >= sh.lo + sh.len) return error.EngramRowOutsideShard;
                        const rel = u - sh.lo;
                        er.decodeAffineRow(aff.words[rel * wb ..][0..wb], aff.scales[rel * 6 ..][0..6], aff.biases[rel * 6 ..][0..6], aff.bits, out[k * rb ..][0..rb]);
                    }
                    return;
                }
                const src = r.resident[slot_idx];
                for (idx, 0..) |id, k| {
                    if (id < 0) return error.EngramRowOutsideShard;
                    const u: usize = @intCast(id);
                    if (u < sh.lo or u >= sh.lo + sh.len) return error.EngramRowOutsideShard;
                    const off = (u - sh.lo) * rb;
                    @memcpy(out[k * rb ..][0..rb], src[off..][0..rb]);
                }
            },
        }
    }
};
