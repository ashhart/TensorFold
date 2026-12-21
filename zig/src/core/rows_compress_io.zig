//! Lossless compression I/O helpers for rows_store disk files (.blk and .st) with fail-closed verification.
const std = @import("std");
const Allocator = std.mem.Allocator;
const file = @import("rows_file.zig");
const comp = @import("prompt_cache_compress.zig");

/// Tracks observed lossless disk compression ratio so cap admission accounts for compressed footprint.
pub const Ratio = struct {
    raw: u64 = 0,
    disk: u64 = 0,

    pub fn note(self: *Ratio, raw_bytes: u64, disk_bytes: u64) void {
        self.raw +|= raw_bytes;
        self.disk +|= disk_bytes;
    }

    pub fn estimate(self: Ratio, raw_bytes: u64) u64 {
        if (self.raw == 0 or self.disk >= self.raw) return raw_bytes;
        const scaled = (@as(u128, raw_bytes) * self.disk + self.raw - 1) / self.raw;
        return @min(raw_bytes, @as(u64, @intCast(scaled)));
    }
};

/// Records exact raw vs compressed on-disk bytes for files published by a completed async job.
pub fn noteJob(ratio: *Ratio, j: anytype) void {
    var raw_sum: u64 = 0;
    var disk_sum: u64 = 0;
    for (j.files) |*f| {
        if (f.bytes == 0) continue;
        var meta_len: u64 = 0;
        for (f.meta) |m| meta_len += m.len;
        const raw_payload = if ((f.trailer.flags & file.flag_compressed) != 0) f.trailer.reserved else f.payload_len;
        raw_sum +|= raw_payload + meta_len + @sizeOf(file.Trailer);
        disk_sum +|= f.bytes;
    }
    if (raw_sum > 0) ratio.note(raw_sum, disk_sum);
}

/// Appends compressed `TFKC` bytes when strictly smaller than `raw`, else raw literal bytes unchanged.
pub fn writePayload(gpa: Allocator, wr: *file.Writer, raw: []const u8, compress: bool, trailer: *file.Trailer) !void {
    if (compress and raw.len >= comp.min_compress_bytes) {
        if (comp.encodeCompressed(gpa, raw, .auto) catch null) |encoded| {
            defer gpa.free(encoded);
            trailer.flags |= file.flag_compressed;
            trailer.reserved = raw.len;
            try wr.append(encoded);
            return;
        }
    }
    try wr.append(raw);
}

/// Compresses a staged worker payload off the engine thread; returns null when disabled, small, or incompressible.
pub fn encodeWorker(gpa: Allocator, raw: []const u8, compress: bool) ?[]u8 {
    if (!compress or raw.len < comp.min_compress_bytes) return null;
    return comp.encodeCompressed(gpa, raw, .auto) catch null;
}

/// Bounded streaming decoder for compressed `.blk`/`.st` files: zero whole-file heap allocation.
pub const StreamDecoder = struct {
    hdr: comp.Header = undefined,
    wyhash: std.hash.Wyhash = .init(0),
    frame_crc: std.hash.Crc32 = .init(),
    raw_crc: std.hash.Crc32 = .init(),
    file_off: u64 = 0,
    chunk_index: u32 = 0,
    decoded_total: u64 = 0,
    enc_buf: [comp.max_encoded_chunk_bytes]u8 = undefined,
    dec_buf: [comp.max_chunk_bytes]u8 = undefined,
    hi_buf: [comp.max_chunk_bytes / 2]u8 = undefined,
    lo_buf: [comp.max_chunk_bytes / 2]u8 = undefined,

    pub fn begin(self: *StreamDecoder, o: *const file.Opened, expected_raw_len: ?u64) !void {
        if ((o.trailer.flags & file.flag_compressed) == 0) return error.RowsRead;
        if (o.trailer.reserved == 0 or o.trailer.payload < comp.header_bytes or o.trailer.payload >= o.trailer.reserved) return error.RowsRead;
        if (expected_raw_len) |want| if (o.trailer.reserved != want) return error.RowsRead;
        var hdr_buf: [comp.header_bytes]u8 = undefined;
        const got = try file.payloadBytes(o, &hdr_buf, &self.file_off, &self.wyhash);
        if (got.len != comp.header_bytes) return error.RowsHash;
        self.hdr = comp.parseHeaderUnverified(&hdr_buf) catch return error.RowsHash;
        if (self.hdr.raw_len != o.trailer.reserved) return error.RowsHash;
        self.frame_crc.update(hdr_buf[0..24]);
    }

    pub fn nextChunk(self: *StreamDecoder, o: *const file.Opened) !?[]const u8 {
        if (self.chunk_index >= self.hdr.chunk_count) return null;
        var ch: [comp.chunk_header_bytes]u8 = undefined;
        const ch_got = try file.payloadBytes(o, &ch, &self.file_off, &self.wyhash);
        if (ch_got.len != comp.chunk_header_bytes) return error.RowsHash;
        self.frame_crc.update(&ch);
        const kind = std.enums.fromInt(comp.ChunkKind, ch[0]) orelse return error.RowsHash;
        if (ch[1] != 0) return error.RowsHash;
        const stored_len = std.mem.readInt(u32, ch[2..6], .little);
        if (stored_len == 0 or stored_len > self.enc_buf.len or self.file_off + stored_len > o.trailer.payload) return error.RowsHash;
        const enc_got = try file.payloadBytes(o, self.enc_buf[0..stored_len], &self.file_off, &self.wyhash);
        if (enc_got.len != stored_len) return error.RowsHash;
        self.frame_crc.update(enc_got);
        const tag = comp.chunkTagFor(self.chunk_index, self.hdr.raw_len);
        const n = comp.decodeChunkSlice(kind, enc_got, tag, &self.dec_buf, &self.hi_buf, &self.lo_buf) catch return error.RowsHash;
        self.raw_crc.update(self.dec_buf[0..n]);
        self.decoded_total += n;
        self.chunk_index += 1;
        if (self.decoded_total > self.hdr.raw_len) return error.RowsHash;
        return self.dec_buf[0..n];
    }

    pub fn finish(self: *StreamDecoder, o: *const file.Opened) !u64 {
        if (self.chunk_index != self.hdr.chunk_count or self.file_off != o.trailer.payload or self.decoded_total != self.hdr.raw_len) return error.RowsHash;
        if (self.wyhash.final() != o.trailer.payload_hash) return error.RowsHash;
        if (self.frame_crc.final() != self.hdr.frame_crc32) return error.RowsHash;
        if (self.raw_crc.final() != self.hdr.raw_crc32) return error.RowsHash;
        return o.trailer.payload + o.trailer.meta + @sizeOf(file.Trailer);
    }
};

/// Reads a compressed `.blk`/`.st` file via bounded chunks into `out`, verifying Wyhash, CRC-32, and SHA-256.
pub fn readPayload(_: Allocator, o: *const file.Opened, expected_raw_len: u64, out: []u8) !u64 {
    if (out.len != expected_raw_len) return error.RowsRead;
    errdefer @memset(out, 0);
    var dec: StreamDecoder = .{};
    try dec.begin(o, expected_raw_len);
    var written: usize = 0;
    while (try dec.nextChunk(o)) |chunk| {
        if (written + chunk.len > out.len) return error.RowsHash;
        @memcpy(out[written .. written + chunk.len], chunk);
        written += chunk.len;
    }
    if (written != expected_raw_len) return error.RowsHash;
    return try dec.finish(o);
}

/// Verifies a compressed `.st` file in bounded chunks and populates its leading `out.len` raw bytes for header checks.
pub fn readPrefix(o: *const file.Opened, out: []u8) !void {
    errdefer @memset(out, 0);
    var dec: StreamDecoder = .{};
    try dec.begin(o, null);
    if (o.trailer.reserved < out.len) return error.RowsRead;
    var filled: usize = 0;
    while (try dec.nextChunk(o)) |chunk| {
        if (filled < out.len) {
            const take = @min(chunk.len, out.len - filled);
            @memcpy(out[filled .. filled + take], chunk[0..take]);
            filled += take;
        }
    }
    if (filled != out.len) return error.RowsHash;
    _ = try dec.finish(o);
}

fn metaLen(f: anytype) u64 {
    var n: u64 = 0;
    for (f.meta) |m| n +|= m.len;
    return n;
}

fn minRemainingBytes(rest: anytype) u64 {
    var n: u64 = 0;
    for (rest) |*g| n +|= metaLen(g) +| @sizeOf(file.Trailer);
    return n;
}

fn checkJobLimits(j: anytype, exact_file: u64, min_tail: u64) !void {
    const need = j.physical_written +| exact_file +| min_tail;
    if (need > j.cap_budget) return error.OverCap;
    if (need > j.daily_budget) return error.DailyBudgetSpent;
}

/// Encodes, enforces cap/daily limits before any disk write, then opens, writes, seals, and verifies one worker file.
pub fn writeAndSealWorkerFile(w: anytype, j: anytype, f: anytype, index: usize, ext: []const u8, chunk_bytes: u64, verify: anytype) !void {
    const work_alloc = std.heap.page_allocator;
    const meta_len = metaLen(f);
    const min_tail = minRemainingBytes(j.files[index + 1 ..]);
    const raw_total = f.payload_len +| meta_len +| @sizeOf(file.Trailer);
    const base_phys = j.physical_written;

    if (!j.streamed) {
        const encoded = encodeWorker(work_alloc, f.payload, j.compress);
        defer if (encoded) |enc| work_alloc.free(enc);
        const src = encoded orelse f.payload;
        const exact_total = @as(u64, src.len) +| meta_len +| @sizeOf(file.Trailer);
        j.observed_raw +|= raw_total;
        j.observed_disk +|= exact_total;
        try checkJobLimits(j, exact_total, min_tail);
        if (encoded != null) {
            f.trailer.flags |= file.flag_compressed;
            f.trailer.reserved = f.payload.len;
        }
        f.writer = file.Writer.openUnique(w.dir, &@import("rows_chain.zig").hex(f.trailer.name), ext, j.id) catch |err| return w.ioFail(j, err);
        const out = &f.writer.?;
        out.io = w.io;
        defer j.physical_written = base_phys +| out.written;
        var off: u64 = 0;
        while (off < src.len) {
            if (!w.valid(j)) return error.Cancelled;
            if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
            const end = @min(src.len, off + chunk_bytes);
            const payload = src[@intCast(off)..@intCast(end)];
            out.append(payload) catch |err| return w.ioFail(j, err);
            if (j.verify) verify.chunk(f, payload, off) catch |err| return w.ioFail(j, err);
            off = end;
        }
        if (!w.valid(j)) return error.Cancelled;
        if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
        f.bytes = out.seal(f.trailer, f.meta, true) catch |err| return w.ioFail(j, err);
        if (j.verify) verify.sealed(f, src.len) catch |err| return w.ioFail(j, err);
        return;
    }

    if (f.payload_len == 0) {
        const exact_total = meta_len +| @sizeOf(file.Trailer);
        j.observed_raw +|= exact_total;
        j.observed_disk +|= exact_total;
        try checkJobLimits(j, exact_total, min_tail);
        f.writer = file.Writer.openUnique(w.dir, &@import("rows_chain.zig").hex(f.trailer.name), ext, j.id) catch |err| return w.ioFail(j, err);
        const out = &f.writer.?;
        out.io = w.io;
        defer j.physical_written = base_phys +| out.written;
        f.bytes = out.seal(f.trailer, f.meta, true) catch |err| return w.ioFail(j, err);
        if (j.verify) verify.sealed(f, 0) catch |err| return w.ioFail(j, err);
        return;
    }

    const first = try w.takeChunk(j, index, 0);
    if (first.len == f.payload_len) {
        defer {
            first.state.store(0, .release);
            j.get += 1;
        }
        const payload = first.bytes[0..first.len];
        const encoded = encodeWorker(work_alloc, payload, j.compress);
        defer if (encoded) |enc| work_alloc.free(enc);
        const src = encoded orelse payload;
        const exact_total = @as(u64, src.len) +| meta_len +| @sizeOf(file.Trailer);
        j.observed_raw +|= raw_total;
        j.observed_disk +|= exact_total;
        try checkJobLimits(j, exact_total, min_tail);
        if (encoded != null) {
            f.trailer.flags |= file.flag_compressed;
            f.trailer.reserved = f.payload_len;
        }
        f.writer = file.Writer.openUnique(w.dir, &@import("rows_chain.zig").hex(f.trailer.name), ext, j.id) catch |err| return w.ioFail(j, err);
        const out = &f.writer.?;
        out.io = w.io;
        defer j.physical_written = base_phys +| out.written;
        out.append(src) catch |err| return w.ioFail(j, err);
        if (j.verify) verify.chunk(f, src, 0) catch |err| return w.ioFail(j, err);
        if (!w.valid(j)) return error.Cancelled;
        if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
        f.bytes = out.seal(f.trailer, f.meta, true) catch |err| return w.ioFail(j, err);
        if (j.verify) verify.sealed(f, src.len) catch |err| return w.ioFail(j, err);
        return;
    }

    j.observed_raw +|= raw_total;
    j.observed_disk +|= raw_total;
    checkJobLimits(j, raw_total, min_tail) catch |err| {
        first.state.store(0, .release);
        j.get += 1;
        return err;
    };
    f.writer = file.Writer.openUnique(w.dir, &@import("rows_chain.zig").hex(f.trailer.name), ext, j.id) catch |err| {
        first.state.store(0, .release);
        j.get += 1;
        return w.ioFail(j, err);
    };
    const out = &f.writer.?;
    out.io = w.io;
    defer j.physical_written = base_phys +| out.written;
    var off: u64 = 0;
    var cur = first;
    while (true) {
        const payload = cur.bytes[0..cur.len];
        out.append(payload) catch |err| {
            cur.state.store(0, .release);
            j.get += 1;
            return w.ioFail(j, err);
        };
        if (j.verify) verify.chunk(f, payload, off) catch |err| {
            cur.state.store(0, .release);
            j.get += 1;
            return w.ioFail(j, err);
        };
        off += cur.len;
        cur.state.store(0, .release);
        j.get += 1;
        if (off >= f.payload_len) break;
        if (!w.valid(j)) return error.Cancelled;
        if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
        cur = try w.takeChunk(j, index, off);
    }
    if (!w.valid(j)) return error.Cancelled;
    if (j.abandoned.load(.acquire)) return j.abandon_err orelse error.Cancelled;
    f.bytes = out.seal(f.trailer, f.meta, true) catch |err| return w.ioFail(j, err);
    if (j.verify) verify.sealed(f, f.payload_len) catch |err| return w.ioFail(j, err);
}

/// Reads a single prefetch file piece (compressed or raw), verifying integrity and publishing chunks.
pub fn readPrefetchPiece(f: anytype, rd: anytype, o: *const file.Opened, p: anytype, piece: usize) !u64 {
    if (o.trailer.block != f.block or o.trailer.at != p.at) return error.RowsRead;
    if ((o.trailer.flags & file.flag_compressed) != 0) return publishPrefetch(f, rd, o, p, piece);
    if (o.trailer.payload != p.len) return error.RowsRead;
    var hash: std.hash.Wyhash = .init(0);
    var off: u64 = 0;
    while (off < p.len) {
        const index = try f.claim(rd);
        const logical = p.off + off;
        const got = file.payloadChunk(o, rd.slots[index].buf, &off, &hash) catch |err| {
            f.abandon(rd, index);
            return err;
        };
        if (got.len == 0) {
            f.abandon(rd, index);
            return error.RowsRead;
        }
        f.publish(rd, index, piece, logical, got.len);
        f.announce(rd);
    }
    if (hash.final() != o.trailer.payload_hash) return error.RowsHash;
    return o.trailer.payload + o.trailer.meta + @sizeOf(file.Trailer);
}

/// Streams a verified compressed file through bounded 64 KiB chunks directly into the read's accounted ring slots.
pub fn publishPrefetch(f: anytype, rd: anytype, o: *const file.Opened, p: anytype, piece: usize) !u64 {
    var dec: StreamDecoder = .{};
    try dec.begin(o, p.len);
    var out_off: u64 = 0;
    var slot_idx: ?u1 = null;
    var slot_used: usize = 0;
    errdefer if (slot_idx) |idx| f.abandon(rd, idx);
    while (try dec.nextChunk(o)) |chunk| {
        var c_off: usize = 0;
        while (c_off < chunk.len) {
            if (slot_idx == null) {
                slot_idx = try f.claim(rd);
                slot_used = 0;
            }
            const idx = slot_idx.?;
            const cap = rd.slots[idx].buf.len;
            const take = @min(chunk.len - c_off, cap - slot_used);
            @memcpy(rd.slots[idx].buf[slot_used .. slot_used + take], chunk[c_off .. c_off + take]);
            slot_used += take;
            c_off += take;
            if (slot_used == cap) {
                f.publish(rd, idx, piece, p.off + out_off, slot_used);
                f.announce(rd);
                out_off += slot_used;
                slot_idx = null;
                slot_used = 0;
            }
        }
    }
    const disk_bytes = try dec.finish(o);
    if (slot_idx) |idx| {
        f.publish(rd, idx, piece, p.off + out_off, slot_used);
        f.announce(rd);
        out_off += slot_used;
        slot_idx = null;
    }
    if (out_off != p.len) return error.RowsHash;
    return disk_bytes;
}
