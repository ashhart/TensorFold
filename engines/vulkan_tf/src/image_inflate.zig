//! Zlib inflate for PNG image data, bounded by the caller's output limit.
const owner = @import("image.zig");
const std = @import("std");
const Error = owner.Error;
const decode = owner.decode;

pub const BitReader = struct {
    data: []const u8,
    byte_pos: usize = 0,
    bit_buf: u64 = 0,
    bit_cnt: u6 = 0,

    pub fn ensure(self: *BitReader, n: u6) Error!void {
        while (self.bit_cnt < n) {
            if (self.byte_pos >= self.data.len) return error.InvalidDeflate;
            self.bit_buf |= @as(u64, self.data[self.byte_pos]) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    pub fn readBits(self: *BitReader, n: u5) Error!u32 {
        if (n == 0) return 0;
        try self.ensure(n);
        const mask: u64 = (@as(u64, 1) << n) - 1;
        const val: u32 = @intCast(self.bit_buf & mask);
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        return val;
    }

    pub fn alignByte(self: *BitReader) void {
        const drop: u6 = @intCast(self.bit_cnt & 7);
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    pub fn readAlignedBytes(self: *BitReader, n: usize) Error![]const u8 {
        self.alignByte();
        const buffered: usize = self.bit_cnt / 8;
        self.byte_pos -= buffered;
        self.bit_buf = 0;
        self.bit_cnt = 0;
        if (self.byte_pos + n > self.data.len) return error.InvalidDeflate;
        const slice = self.data[self.byte_pos .. self.byte_pos + n];
        self.byte_pos += n;
        return slice;
    }
};

pub const HuffTable = struct {
    const max_bits = 15;
    counts: [max_bits + 1]u16 = @splat(0),
    symbols: [320]u16 = @splat(0),

    pub fn build(lengths: []const u8) Error!HuffTable {
        var t = HuffTable{};
        for (lengths) |l| {
            if (l > max_bits) return error.InvalidDeflate;
            t.counts[l] += 1;
        }
        t.counts[0] = 0;
        var offs: [max_bits + 1]u16 = @splat(0);
        var total: u16 = 0;
        for (1..max_bits + 1) |bits| {
            offs[bits] = total;
            total += t.counts[bits];
        }
        if (total > t.symbols.len) return error.InvalidDeflate;
        var left: i32 = 1;
        for (1..max_bits + 1) |bits| {
            left = left * 2 - @as(i32, t.counts[bits]);
            if (left < 0) return error.InvalidDeflate;
        }
        for (lengths, 0..) |l, sym| {
            if (l != 0) {
                t.symbols[offs[l]] = @intCast(sym);
                offs[l] += 1;
            }
        }
        return t;
    }

    pub fn decode(self: *const HuffTable, br: *BitReader) Error!u16 {
        var code: i32 = 0;
        var first: i32 = 0;
        var idx: i32 = 0;
        for (1..max_bits + 1) |bits| {
            const bit: i32 = @intCast(try br.readBits(1));
            code |= bit;
            const count: i32 = self.counts[bits];
            if (code - count < first) {
                return self.symbols[@intCast(idx + (code - first))];
            }
            idx += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        return error.InvalidDeflate;
    }
};

pub const len_base = [29]u16{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
pub const len_extra = [29]u5{ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
pub const dist_base = [30]u16{ 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577 };
pub const dist_extra = [30]u5{ 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13 };
pub const cl_order = [19]u8{ 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };

/// Capacity reserved up front; a stream that really holds more grows the buffer as it goes, up to its limit.
const max_reserve_bytes: usize = 16 * 1024 * 1024;

/// The first `limit` bytes `zdata` inflates to (fewer if it ends first); decoding stops once `limit` are out.
pub fn inflateZlib(a: std.mem.Allocator, zdata: []const u8, limit: usize) ![]u8 {
    if (zdata.len < 6) return error.InvalidDeflate;
    const cmf = zdata[0];
    const flg = zdata[1];
    if ((cmf & 0x0F) != 8) return error.InvalidDeflate;
    if (((@as(u16, cmf) << 8) | flg) % 31 != 0) return error.InvalidDeflate;
    var start: usize = 2;
    if ((flg & 0x20) != 0) start += 4;
    if (start >= zdata.len) return error.InvalidDeflate;

    var br = BitReader{ .data = zdata[start..] };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, @min(limit, max_reserve_bytes));

    var is_final = false;
    while (!is_final and out.items.len < limit) {
        is_final = (try br.readBits(1)) != 0;
        const btype = try br.readBits(2);
        if (btype == 0) {
            const hdr = try br.readAlignedBytes(4);
            const len = std.mem.readInt(u16, hdr[0..2], .little);
            const nlen = std.mem.readInt(u16, hdr[2..4], .little);
            if ((len ^ nlen) != 0xFFFF) return error.InvalidDeflate;
            const raw = try br.readAlignedBytes(len);
            try out.appendSlice(a, raw[0..@min(raw.len, limit - out.items.len)]);
        } else if (btype == 1 or btype == 2) {
            var lit_tab: HuffTable = undefined;
            var dist_tab: HuffTable = undefined;
            if (btype == 1) {
                var ll: [288]u8 = undefined;
                for (0..144) |i| ll[i] = 8;
                for (144..256) |i| ll[i] = 9;
                for (256..280) |i| ll[i] = 7;
                for (280..288) |i| ll[i] = 8;
                var dl: [32]u8 = @splat(5);
                lit_tab = try HuffTable.build(&ll);
                dist_tab = try HuffTable.build(&dl);
            } else {
                const hlit: usize = (try br.readBits(5)) + 257;
                const hdist: usize = (try br.readBits(5)) + 1;
                const hclen: usize = (try br.readBits(4)) + 4;
                if (hlit > 286 or hdist > 30) return error.InvalidDeflate;

                var cl_lens: [19]u8 = @splat(0);
                for (0..hclen) |i| cl_lens[cl_order[i]] = @intCast(try br.readBits(3));
                const cl_tab = try HuffTable.build(&cl_lens);

                var all_lens: [320]u8 = @splat(0);
                var idx: usize = 0;
                const total = hlit + hdist;
                while (idx < total) {
                    const sym = try cl_tab.decode(&br);
                    if (sym < 16) {
                        all_lens[idx] = @intCast(sym);
                        idx += 1;
                    } else if (sym == 16) {
                        if (idx == 0) return error.InvalidDeflate;
                        const rep: usize = (try br.readBits(2)) + 3;
                        const prev = all_lens[idx - 1];
                        if (idx + rep > total) return error.InvalidDeflate;
                        for (0..rep) |_| {
                            all_lens[idx] = prev;
                            idx += 1;
                        }
                    } else if (sym == 17) {
                        const rep: usize = (try br.readBits(3)) + 3;
                        if (idx + rep > total) return error.InvalidDeflate;
                        for (0..rep) |_| {
                            all_lens[idx] = 0;
                            idx += 1;
                        }
                    } else if (sym == 18) {
                        const rep: usize = (try br.readBits(7)) + 11;
                        if (idx + rep > total) return error.InvalidDeflate;
                        for (0..rep) |_| {
                            all_lens[idx] = 0;
                            idx += 1;
                        }
                    } else {
                        return error.InvalidDeflate;
                    }
                }
                lit_tab = try HuffTable.build(all_lens[0..hlit]);
                dist_tab = try HuffTable.build(all_lens[hlit .. hlit + hdist]);
            }

            while (out.items.len < limit) {
                const sym = try lit_tab.decode(&br);
                if (sym < 256) {
                    try out.append(a, @intCast(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    const li: usize = sym - 257;
                    if (li >= len_base.len) return error.InvalidDeflate;
                    const copy_len: usize = @as(usize, len_base[li]) + (try br.readBits(len_extra[li]));
                    const dsym = try dist_tab.decode(&br);
                    if (dsym >= dist_base.len) return error.InvalidDeflate;
                    const dist: usize = @as(usize, dist_base[dsym]) + (try br.readBits(dist_extra[dsym]));
                    if (dist == 0 or dist > out.items.len) return error.InvalidDeflate;
                    const take = @min(copy_len, limit - out.items.len);
                    try out.ensureUnusedCapacity(a, take);
                    for (0..take) |_| {
                        const b = out.items[out.items.len - dist];
                        out.appendAssumeCapacity(b);
                    }
                }
            }
        } else {
            return error.InvalidDeflate;
        }
    }

    return out.toOwnedSlice(a);
}

pub inline fn paethPredictor(a_b: u8, b_b: u8, c_b: u8) u8 {
    const ia: i32 = a_b;
    const ib: i32 = b_b;
    const ic: i32 = c_b;
    const p = ia + ib - ic;
    const pa = @abs(p - ia);
    const pb = @abs(p - ib);
    const pc = @abs(p - ic);
    if (pa <= pb and pa <= pc) return a_b;
    if (pb <= pc) return b_b;
    return c_b;
}

test "Huffman tables refuse oversubscription before decoding" {
    const t = std.testing;
    try t.expectError(error.InvalidDeflate, HuffTable.build(&.{ 1, 1, 1 }));
    try t.expectError(error.InvalidDeflate, HuffTable.build(&.{ 1, 2, 2, 2 }));
    const complete = try HuffTable.build(&.{ 1, 1 });
    var br = BitReader{ .data = &.{0x02} };
    try t.expectEqual(@as(u16, 0), try complete.decode(&br));
    try t.expectEqual(@as(u16, 1), try complete.decode(&br));
    _ = try HuffTable.build(&.{ 1, 2, 2 });
    _ = try HuffTable.build(&.{ 2, 2, 2, 2 });
    const single = try HuffTable.build(&.{1});
    var one = BitReader{ .data = &.{0x00} };
    try t.expectEqual(@as(u16, 0), try single.decode(&one));
}
