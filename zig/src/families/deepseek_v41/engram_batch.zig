//! Physical reads for packed records and separate release weight and scale arrays.
const std = @import("std");
const engram_rows = @import("engram_rows.zig");
const Table = @import("engram_io.zig").Table;
const File = @import("engram_io.zig").File;
const Job = @import("engram_pool.zig").Job;
const header_bytes = engram_rows.header_bytes;
const sector = engram_rows.sector;
const row_bytes = engram_rows.row_bytes;
const page = engram_rows.page;

/// One extent of a batch: file bytes [off, off + len) into the batch buffer at `at`, its rows `first .. + count`.
pub const Extent = struct { off: u64, len: u64, at: usize, first: u32, count: u32 };
pub const Read = struct { off: u64, len: u64, at: usize };

pub const Batch = struct {
    table: u32,
    /// sorted unique global rows
    rows: []u64,
    ext: []Extent,
    buf: []align(page) u8,
    split_reads: []const [2]Read = &.{},
    assembled: bool = false,
    left: u32,
    failed: bool = false,
    in_use: bool = true,
    /// a `rows` call took at least half its rows (a bulk batch is read through once read); `taken`: this call's count
    read: bool = false,
    taken: u32 = 0,
    unread: u8 = 0, // `rows` calls that settled it unread: a TF_DSV41_PREFETCH_AHEAD batch waits through one

    /// The record of `rows[k]` (k found by the caller).
    pub fn record(b: *const Batch, k: usize, lo: u64) []const u8 {
        var a: usize = 0;
        var z: usize = b.ext.len;
        while (z - a > 1) {
            const m = (a + z) / 2;
            if (b.ext[m].first <= k) a = m else z = m;
        }
        const e = b.ext[a];
        const at = e.at + @as(usize, @intCast(header_bytes + (b.rows[k] - lo) * row_bytes - e.off));
        return b.buf[at..][0..row_bytes];
    }

    pub fn readCount(b: *const Batch) usize {
        return if (b.split_reads.len == 0) b.ext.len else 2 * b.split_reads.len;
    }

    pub fn job(b: *const Batch, t: *const Table, bi: u32, k: usize) Job {
        var file: File = .{ .fd = t.fd, .size = t.size, .direct = t.direct };
        const read = if (b.split_reads.len > 0) blk: {
            if (k % 2 == 1) file = t.split.?.scale;
            break :blk b.split_reads[k / 2][k % 2];
        } else toRead(b.ext[k]);
        return .{ .bi = bi, .fd = file.fd, .size = file.size, .direct = file.direct, .buf = b.buf[read.at..][0..@intCast(read.len)], .off = read.off };
    }

    /// Turn only the requested rows into packed records after both reads have landed.
    pub fn assemble(b: *Batch, t: *const Table) void {
        if (b.split_reads.len == 0 or b.assembled) return;
        std.debug.assert(b.left == 0 and !b.failed);
        const src = t.split.?;
        for (b.ext, b.split_reads) |e, reads| {
            const w, const s = .{ reads[0], reads[1] };
            for (b.rows[e.first..][0..e.count]) |row| {
                const at = e.at + @as(usize, @intCast(header_bytes + (row - t.h.lo) * row_bytes - e.off));
                const wc = w.at + @as(usize, @intCast(src.weight_start + row * engram_rows.values - w.off));
                const sc = s.at + @as(usize, @intCast(src.scale_start + row * 8 - s.off));
                @memcpy(b.buf[at..][0..engram_rows.values], b.buf[wc..][0..engram_rows.values]);
                @memcpy(b.buf[at + engram_rows.values ..][0..8], b.buf[sc..][0..8]);
            }
        }
        b.assembled = true;
    }

    pub fn release(b: *Batch, gpa: std.mem.Allocator) void {
        gpa.free(b.rows);
        gpa.free(b.ext);
        gpa.free(b.buf);
        gpa.free(b.split_reads);
        b.in_use = false;
    }
};

fn toRead(e: Extent) Read {
    return .{ .off = e.off, .len = e.len, .at = e.at };
}

pub fn splitRead(data_start: u64, width: u64, first: u64, last: u64, total: *usize) Read {
    const off = std.mem.alignBackward(u64, data_start + first * width, sector);
    const len = std.mem.alignForward(u64, data_start + (last + 1) * width, sector) - off;
    const at = std.mem.alignForward(usize, total.*, page);
    total.* = at + @as(usize, @intCast(len));
    return .{ .off = off, .len = len, .at = at };
}
