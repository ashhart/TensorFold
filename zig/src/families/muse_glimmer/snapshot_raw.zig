//! Fast uncompressed flat KV snapshot transfer and adaptive storage-mode policy for Muse Glimmer 1.5.
const std = @import("std");
const config = @import("config.zig");
const ep = @import("snapshot_exppack.zig");

/// Per-snapshot storage format: ExpPack Huffman compression (tight RAM) or flat raw BF16 (headroom).
pub const StorageMode = enum(u8) {
    exppack = 0,
    raw = 1,
};

/// Select `.raw` while kept + raw bytes stay within half the unpromised budget and worst-case pooled slack fits.
pub fn chooseStorageMode(budget: u64, held: u64, promised: u64, raw_bytes: u64) StorageMode {
    const limit = budget -| promised;
    if (limit == 0 or raw_bytes == 0) return .exppack;
    const max_pooled = raw_bytes +| (raw_bytes / 4) +| (128 * 1024);
    return if (held +| raw_bytes <= limit / 2 and held +| max_pooled <= limit) .raw else .exppack;
}

pub fn kvRawBytes(c: *const config.Config, at: u32, slide_kept: u32) u64 {
    const kv_row: u64 = @as(u64, c.n_kv) * c.head_dim * 2;
    return (@as(u64, c.full_count) * at + @as(u64, c.sliding_count) * slide_kept) * kv_row * 2;
}

pub fn dfRawBytes(layers: u32, df_kept: u32, df_row_elems: usize) u64 {
    return @as(u64, layers) * df_kept * 2 * df_row_elems * 2;
}

/// Exact uncompressed byte size for target KV, optional DFlash-2 drafter KV, and saved logits.
pub fn rawBytesAny(c: *const config.Config, dr: anytype, at: u32) u64 {
    const slide_kept: u32 = @min(at, c.sliding_window);
    var total: u64 = kvRawBytes(c, at, slide_kept) + @as(u64, c.vocab) * @sizeOf(f32);
    if (@TypeOf(dr) != @TypeOf(null)) {
        if (dr) |d| {
            const df_kept: u32 = @min(at, d.c.sliding_window);
            if (df_kept > 0 and d.c.layers > 0) {
                total += dfRawBytes(d.c.layers, df_kept, @as(usize, d.c.n_kv) * d.c.head_dim);
            }
        }
    }
    return total;
}

pub fn validateRaw(expected_bytes: u64, bytes: []const u8, offs: []const u64) !void {
    if (offs.len != 0 or @as(u64, bytes.len) != expected_bytes) return error.CorruptSnapshot;
}

pub fn WithKvCopy(comptime kv_copy: type) type {
    return struct {
        pub const PackedRaw = struct {
            bytes: []u8 = &.{},
            cap: usize = 0,
        };

        const batch_cap: usize = 512;

        const SaveBatch = struct {
            runs: [batch_cap]kv_copy.ConstRun = undefined,
            n: usize = 0,
            start: usize = 0,
            off: usize = 0,

            fn flush(b: *SaveBatch, dst: []u8) void {
                if (b.n == 0) return;
                kv_copy.saveConstRuns(b.runs[0..b.n], dst[b.start..b.off]);
                b.n = 0;
                b.start = b.off;
            }

            fn pushU16(b: *SaveBatch, src: []const u16, dst: []u8) void {
                if (src.len == 0) return;
                if (b.n == batch_cap) b.flush(dst);
                const bytes = std.mem.sliceAsBytes(src);
                b.runs[b.n] = kv_copy.ConstRun.fromSlice(bytes);
                b.n += 1;
                b.off += bytes.len;
            }
        };

        const RestoreBatch = struct {
            runs: [batch_cap]kv_copy.Run = undefined,
            n: usize = 0,
            start: usize = 0,
            off: usize = 0,

            fn flush(b: *RestoreBatch, src: []const u8) void {
                if (b.n == 0) return;
                kv_copy.restoreRuns(b.runs[0..b.n], &.{}, src[b.start..b.off]);
                b.n = 0;
                b.start = b.off;
            }

            fn pushU16(b: *RestoreBatch, dst_u16: []u16, src: []const u8) void {
                if (dst_u16.len == 0) return;
                if (b.n == batch_cap) b.flush(src);
                const bytes = std.mem.sliceAsBytes(dst_u16);
                b.runs[b.n] = kv_copy.Run.fromSlice(bytes);
                b.n += 1;
                b.off += bytes.len;
            }
        };

        pub fn saveTarget(a: std.mem.Allocator, pool: ?*kv_copy.BufferPool, st: anytype, lay: anytype, slot: u32) !PackedRaw {
            const total: usize = @intCast(kvRawBytes(&st.c, lay.at, lay.slide_kept));
            if (total == 0) return .{};
            const backing = if (pool) |p| try p.takeReuse(a, total) else try a.alloc(u8, total);
            const dst = backing[0..total];
            var batch: SaveBatch = .{};
            const full_off = @as(usize, slot) * lay.full_slot_elems;
            const full_all = @as(usize, st.allocated_slots) * lay.full_slot_elems;
            for (0..lay.full_count) |fi| {
                batch.pushU16(st.full_k[fi].slice(u16, full_all)[full_off..][0..lay.full_elems], dst);
                batch.pushU16(st.full_v[fi].slice(u16, full_all)[full_off..][0..lay.full_elems], dst);
            }
            const slide_off = @as(usize, slot) * lay.slide_slot_elems;
            const slide_all = @as(usize, st.allocated_slots) * lay.slide_slot_elems;
            for (0..lay.sliding_count) |si| {
                inline for (.{ st.slide_k[si], st.slide_v[si] }) |buf| {
                    const base = buf.slice(u16, slide_all)[slide_off..][0..lay.slide_slot_elems];
                    const rp = ep.ringPairConst(base, lay.ring_size, lay.kv_row_elems, lay.at, lay.slide_kept);
                    batch.pushU16(rp.a, dst);
                    batch.pushU16(rp.b, dst);
                }
            }
            batch.flush(dst);
            std.debug.assert(batch.off == total);
            return .{ .bytes = dst, .cap = backing.len };
        }

        pub fn restoreTarget(st: anytype, lay: anytype, slot: u32, src: []const u8) void {
            if (src.len == 0) return;
            var batch: RestoreBatch = .{};
            const full_off = @as(usize, slot) * lay.full_slot_elems;
            const full_all = @as(usize, st.allocated_slots) * lay.full_slot_elems;
            for (0..lay.full_count) |fi| {
                batch.pushU16(st.full_k[fi].slice(u16, full_all)[full_off..][0..lay.full_elems], src);
                batch.pushU16(st.full_v[fi].slice(u16, full_all)[full_off..][0..lay.full_elems], src);
            }
            const slide_off = @as(usize, slot) * lay.slide_slot_elems;
            const slide_all = @as(usize, st.allocated_slots) * lay.slide_slot_elems;
            for (0..lay.sliding_count) |si| {
                inline for (.{ st.slide_k[si], st.slide_v[si] }) |buf| {
                    const base = buf.slice(u16, slide_all)[slide_off..][0..lay.slide_slot_elems];
                    const rp = ep.ringPairMut(base, lay.ring_size, lay.kv_row_elems, lay.at, lay.slide_kept);
                    batch.pushU16(rp.a, src);
                    batch.pushU16(rp.b, src);
                }
            }
            batch.flush(src);
            std.debug.assert(batch.off == src.len);
        }

        pub fn saveDf(a: std.mem.Allocator, pool: ?*kv_copy.BufferPool, dr: anytype, lay: anytype, slot: u32) !PackedRaw {
            const total: usize = @intCast(dfRawBytes(dr.c.layers, lay.kept, lay.row_elems));
            if (total == 0) return .{};
            const backing = if (pool) |p| try p.takeReuse(a, total) else try a.alloc(u8, total);
            const dst = backing[0..total];
            var batch: SaveBatch = .{};
            const slot_off = @as(usize, slot) * lay.slot_elems;
            const all_elems = @as(usize, dr.allocated_slots) * lay.slot_elems;
            for (0..dr.c.layers) |li| {
                inline for (.{ dr.kc[li], dr.vc[li] }) |buf| {
                    const base = buf.slice(u16, all_elems)[slot_off..][0..lay.slot_elems];
                    const rp = ep.ringPairConst(base, lay.ring_size, lay.row_elems, lay.at, lay.kept);
                    batch.pushU16(rp.a, dst);
                    batch.pushU16(rp.b, dst);
                }
            }
            batch.flush(dst);
            std.debug.assert(batch.off == total);
            return .{ .bytes = dst, .cap = backing.len };
        }

        pub fn restoreDf(dr: anytype, lay: anytype, slot: u32, src: []const u8) void {
            if (src.len == 0) return;
            var batch: RestoreBatch = .{};
            const slot_off = @as(usize, slot) * lay.slot_elems;
            const all_elems = @as(usize, dr.allocated_slots) * lay.slot_elems;
            for (0..dr.c.layers) |li| {
                inline for (.{ dr.kc[li], dr.vc[li] }) |buf| {
                    const base = buf.slice(u16, all_elems)[slot_off..][0..lay.slot_elems];
                    const rp = ep.ringPairMut(base, lay.ring_size, lay.row_elems, lay.at, lay.kept);
                    batch.pushU16(rp.a, src);
                    batch.pushU16(rp.b, src);
                }
            }
            batch.flush(src);
            std.debug.assert(batch.off == src.len);
        }
    };
}
