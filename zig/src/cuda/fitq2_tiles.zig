//! FITQ 2.0 tiles and expert width tables as the EXL3 kernels read them (fitq2_lane.cuh), from the stored bytes.
const std = @import("std");
const exl3 = @import("exl3.zig");

const block = 128; // the rotation the kernels undo, and the unit of an expert's share

/// A stored tile's words where `paired` finds them: the ring's two halves word by word, then the fine bits' two halves.
pub fn pairWords(halves: u32, out: []align(1) u32, in: []align(1) const u32) void {
    const ring: usize = if (halves == exl3.fitq + 5) 20 else 16; // 2.5 bits; 2, 4 and 6
    for ([_][2]usize{ .{ 0, ring }, .{ ring, in.len } }) |p| {
        const half = (p[1] - p[0]) / 2;
        for (in[p[0]..][0..half], in[p[0] + half ..][0..half], 0..) |a, b, i| {
            out[p[0] + 2 * i] = a;
            out[p[0] + 2 * i + 1] = b;
        }
    }
}

/// A width's unit (exl3_decode.cuh's fitq_unit): the FP32 its format fixes, and 1 for plain8. Null: no kernel has it.
pub fn unit(halves: u32) ?f32 {
    return switch (halves -% exl3.fitq) {
        4 => 0x1.00806p-3,
        5 => 0x1.0ac2f4p-3,
        8 => 0x1.ec559ep-4,
        12 => 0x1.22cc3p-5,
        16 => 1,
        else => null,
    };
}

/// The kernels' width of a record core reads; refused unless it has that width's unit and the rotations they undo.
pub fn admit(r: anytype) !u32 {
    const plain = r.kind == .plain8;
    if (!plain and r.kind != .@"packed") return error.UnsupportedExl3Width;
    const halves: u32 = exl3.fitq + @as(u32, if (plain) 16 else switch (r.code2 orelse return error.UnsupportedExl3Width) {
        .fq2 => 4,
        .fq2p5 => 5,
        .fq4 => 8,
        .fq6 => 12,
        else => return error.UnsupportedExl3Width,
    });
    if (r.rank != 2 or r.shape[0] % block != 0 or r.shape[1] % block != 0) return error.Exl3Shape;
    if (r.rot_in != block or r.rot_out != @as(usize, if (plain) 1 else block)) return error.UnsupportedFitqRotation;
    if (!plain and r.unit != unit(halves).?) return error.UnsupportedFitqUnit;
    return halves;
}

/// Device memory a loader filled.
pub const Buffer = struct {
    ptr: u64 = 0,
    bytes: u64 = 0,

    /// Whether it holds `count` values of `size` bytes at an address aligned to `by`.
    pub fn holds(b: Buffer, count: u64, size: u64, by: u64) bool {
        const need = std.math.mul(u64, count, size) catch return false;
        _ = std.math.add(u64, b.ptr, need) catch return false;
        return b.ptr != 0 and b.ptr % by == 0 and need <= b.bytes;
    }
};

/// What a dense FITQ weight was built from: its record's own terms, and the whole buffers a rank holds of it.
pub const Source = struct {
    halves: u32,
    unit: f64,
    rot_in: usize,
    rot_out: usize,
    k: usize,
    n: usize,
    trellis: Buffer, // K-major tiles, words paired
    suh: Buffer, // fp16 [k]
    svh: Buffer, // fp32 [n], each s_row with its output's sign
    bias: Buffer = .{}, // fp16 [n]; empty: none

    fn kernels(s: Source) !void {
        const plain = s.halves == exl3.fitq + 16;
        if (exl3.variantIndex(s.halves, .mul1, 4) == null) return error.UnsupportedExl3Width;
        if (s.rot_in != block or s.rot_out != @as(usize, if (plain) 1 else block)) return error.UnsupportedFitqRotation;
        if (!plain and s.unit != unit(s.halves).?) return error.UnsupportedFitqUnit;
        const most = std.math.maxInt(i32); // the launch's own integers
        if (s.k == 0 or s.n == 0 or s.k % block != 0 or s.n % block != 0 or s.k > most or s.n > most) return error.Exl3Shape;
        if (!s.trellis.holds(@as(u64, s.k / 16) * (s.n / 16), exl3.tileWords(s.halves) * 4, 16)) return error.BadTrellis;
        if (!s.suh.holds(s.k, 2, 2) or !s.svh.holds(s.n, 4, 4)) return error.BadScales;
        if (s.bias.ptr != 0 and !s.bias.holds(s.n, 2, 2)) return error.BadScales;
    }
};

/// A dense weight's buffers and shape on this rank: all of its record, or whole 128-blocks of either axis.
pub const Parts = struct { trellis: Buffer, suh: Buffer, svh: Buffer, bias: Buffer = .{}, k: usize, n: usize };

/// The dense weight of record `r`.
pub fn weight(r: anytype, p: Parts) !exl3.Weight {
    const halves = try admit(r);
    if (p.k > r.shape[1] or p.n > r.shape[0]) return error.Exl3Shape;
    const s: Source = .{ .halves = halves, .unit = r.unit, .rot_in = r.rot_in, .rot_out = r.rot_out, .k = p.k, .n = p.n, .trellis = p.trellis, .suh = p.suh, .svh = p.svh, .bias = p.bias };
    try s.kernels();
    const st = exl3.strides(p.k, p.n, halves, false);
    return .{ .trellis = p.trellis.ptr, .suh = p.suh.ptr, .svh = p.svh.ptr, .bias = p.bias.ptr, .k = @intCast(p.k), .n = @intCast(p.n), .halves = halves, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb, .fitq = s };
}

/// Whether the kernels may launch `w`: whole 128-blocks of columns of a source they take, each address in its buffers.
pub fn launches(w: exl3.Weight) bool {
    const s = w.fitq orelse return false;
    s.kernels() catch return false;
    if (w.halves != s.halves or w.codebook != .mul1 or w.k != s.k or w.suh != s.suh.ptr or w.svh < s.svh.ptr) return false;
    const past = w.svh - s.svh.ptr;
    if (w.n == 0 or w.n % block != 0 or past % (block * 4) != 0 or past / 4 > s.n or w.n > s.n - past / 4) return false;
    const st = exl3.strides(s.k, s.n, s.halves, false);
    return w.stride_k == st.k and w.stride_nb == st.nb and w.trellis == s.trellis.ptr + past / (block * 4) * st.nb * 4 and
        w.bias == if (s.bias.ptr == 0) 0 else s.bias.ptr + past / 2;
}

/// One expert's own tiles on the device, and the 128-blocks it holds of the split axis.
pub const Share = struct { ptr: u64, bytes: u64, held: usize };

/// One side of a layer's experts (gate, up or down), as its kernel launches it for all of them.
pub const Side = struct {
    halves: u32,
    blocks: usize, // 128-blocks of the split axis at the layer's width: the stride of its inputs or sums
    across: usize, // 128-blocks of the other axis, which every expert holds whole

    /// An expert's width table entry (blocks_held); refused where its `held` blocks run past its tiles or its inputs.
    pub fn entry(s: Side, ptr: u64, bytes: u64, held: usize) !i32 {
        switch (s.halves -% exl3.fitq) {
            4, 5, 8 => {},
            else => return error.UnsupportedExl3Width, // the grouped kernels' widths (exl3_experts.fitq_halves)
        }
        if (held == 0 or held > s.blocks or s.blocks > std.math.maxInt(i32) >> 8) return error.BadExperts;
        if (ptr == 0 or ptr % 16 != 0) return error.BadExperts; // tiles are read 16 bytes at a time
        const block_bytes = try std.math.mul(u64, s.across, 8 * 8 * 4 * exl3.tileWords(s.halves));
        if (try std.math.mul(u64, held, block_bytes) > bytes) return error.BadExperts;
        return @intCast(s.halves | held << 8);
    }

    /// This side's tables, each expert's record admitted at its width; `sink.put` uploads them and gives the address.
    pub fn table(s: Side, gpa: std.mem.Allocator, records: anytype, shares: []const Share, sink: anytype) !Table {
        if (shares.len == 0 or records.len != shares.len) return error.BadExperts;
        const ptrs = try gpa.alloc(u64, shares.len);
        defer gpa.free(ptrs);
        const entries = try gpa.alloc(i32, shares.len);
        defer gpa.free(entries);
        for (records, shares, ptrs, entries) |r, x, *p, *v| {
            if (try admit(r) != s.halves) return error.UnsupportedExl3Width;
            v.* = try s.entry(x.ptr, x.bytes, x.held);
            p.* = x.ptr;
        }
        const t: Table = .{ .side = s, .experts = shares.len, .ptrs = try sink.put(.ptrs, std.mem.sliceAsBytes(ptrs)), .entries = try sink.put(.entries, std.mem.sliceAsBytes(entries)) };
        return if (t.ptrs == 0 or t.ptrs % 8 != 0 or t.entries == 0 or t.entries % 4 != 0) error.BadExperts else t;
    }
};

/// A side's checked tables on the device, whose addresses its launches take.
pub const Table = struct {
    side: Side,
    experts: usize,
    ptrs: u64, // u64 [experts], the shares' addresses
    entries: u64, // i32 [experts], the width table

    fn fits(t: Table, l: anytype, halves: u32) bool {
        return t.side.halves == halves and t.side.blocks * block == l.width and t.side.across * block == l.dims and
            t.experts == l.experts and t.ptrs != 0 and t.entries != 0;
    }
};

/// A layer's checked tables: a FITQ layer is launched from these, not from Layer's own addresses.
pub const Tables = struct {
    gate: Table,
    up: Table,
    down: Table,

    /// Whether `l` is these tables' layer: its shape and widths, its scales in place, no stride of its own.
    pub fn fits(t: Tables, l: anytype, gu: u32, d: u32) bool {
        for ([_]u64{ l.suh_g, l.suh_u, l.suh_d }) |p| if (p == 0 or p % 2 != 0) return false;
        for ([_]u64{ l.svh_g, l.svh_u, l.svh_d }) |p| if (p == 0 or p % 4 != 0) return false;
        return l.gu_stride == 0 and t.gate.fits(l, gu) and t.up.fits(l, gu) and t.down.fits(l, d);
    }
};

test "FITQ 2.0 tiles: a ring's halves and the fine bits' halves lie word by word side by side" {
    var in: [48]u32 = undefined;
    for (&in, 0..) |*v, i| v.* = @intCast(i);
    var out: [48]u32 = undefined;
    for ([_]struct { h: u32, ring: u32 }{ .{ .h = 4, .ring = 16 }, .{ .h = 5, .ring = 20 }, .{ .h = 8, .ring = 16 }, .{ .h = 12, .ring = 16 } }) |t| {
        const words = exl3.tileWords(exl3.fitq + t.h);
        pairWords(exl3.fitq + t.h, out[0..words], in[0..words]);
        try std.testing.expectEqualSlices(u32, &.{ 0, t.ring / 2, 1, t.ring / 2 + 1 }, out[0..4]);
        if (words > t.ring) try std.testing.expectEqualSlices(u32, &.{ t.ring, (t.ring + @as(u32, @intCast(words))) / 2 }, out[t.ring..][0..2]);
        var seen: u64 = 0;
        for (out[0..words]) |v| seen |= @as(u64, 1) << @intCast(v);
        try std.testing.expectEqual(@as(u64, std.math.maxInt(u64)) >> @intCast(64 - words), seen);
    }
}
