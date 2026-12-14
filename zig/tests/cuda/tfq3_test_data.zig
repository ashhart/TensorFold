//! Finite nonzero synthetic TFQ3 records for the runtime's width-invariance contract.
const std = @import("std");
const cuda = @import("cuda");
const fmt = cuda.tfq3_format;

pub const widths = blk: {
    var out: [516]usize = undefined;
    for (0..512) |i| out[i] = i + 1;
    @memcpy(out[512..], &[_]usize{ 513, 1024, 1536, 4218 });
    break :blk out;
};
pub const max_rows = 4218;

pub fn tables() [fmt.tables_file_bytes]u8 {
    var b: [fmt.tables_file_bytes]u8 = @splat(0);
    std.mem.writeInt(u32, b[0..4], fmt.magic_tables, .little);
    std.mem.writeInt(u32, b[4..8], 3, .little);
    for (0..6) |i| std.mem.writeInt(u32, b[8 + i * 4 ..][0..4], @bitCast(@as(f32, 0.125)), .little);
    var off: usize = 64;
    while (off < fmt.tables_min_bytes) : (off += 2) {
        const v: f16 = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((off * 13) % 31)) - 15)) / 32);
        std.mem.writeInt(u16, b[off..][0..2], @bitCast(v), .little);
    }
    return b;
}

pub fn words(gpa: std.mem.Allocator, len: usize) ![]u32 {
    const out = try gpa.alloc(u32, len);
    var rng = std.Random.DefaultPrng.init(0x74667133);
    for (out) |*w| w.* = rng.random().int(u32);
    return out;
}

pub fn inputs(gpa: std.mem.Allocator, k: usize) ![]u16 {
    const out = try gpa.alloc(u16, max_rows * k);
    for (out, 0..) |*x, i| {
        const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + i / k) % 37)) - 18)) / 64;
        x.* = @intCast(@as(u32, @bitCast(f)) >> 16);
    }
    return out;
}

pub fn scales(gpa: std.mem.Allocator, len: usize) ![]u16 {
    const out = try gpa.alloc(u16, len);
    @memset(out, @as(u16, @bitCast(@as(f16, 0.125))));
    return out;
}

/// Routed experts the mixed MoE fixture has, and the distinct weight sets they cycle through.
pub const mixed_experts: u32 = 512;
pub const mixed_unique: usize = 6;

/// Six 3/4/5-bit gate/up/down weight sets for 512 experts (expert e takes set e % 6) at dims by inter.
pub const Mixed = struct {
    metas: [mixed_experts]fmt.TfpwExpertMeta,
    words: []u32,
    scales: []u16,

    pub fn init(gpa: std.mem.Allocator, dims: u32, inter: u32) !Mixed {
        var w_off: [mixed_unique][3]u64 = undefined;
        var s_off: [mixed_unique][3]u32 = undefined;
        var wc: u64 = 0;
        var sc: u32 = 0;
        for (0..mixed_unique) |u| {
            const bits = bitsOf(u);
            const gu_w = fmt.tensorWords(inter, dims, bits);
            const gu_s: u32 = @intCast(fmt.tensorScales(inter, dims));
            w_off[u] = .{ wc, wc + gu_w, wc + 2 * gu_w };
            s_off[u] = .{ sc, sc + gu_s, sc + 2 * gu_s };
            wc += 2 * gu_w + fmt.tensorWords(dims, inter, bits);
            sc += 2 * gu_s + @as(u32, @intCast(fmt.tensorScales(dims, inter)));
        }
        var m: Mixed = .{ .metas = undefined, .words = try words(gpa, @intCast(wc)), .scales = undefined };
        errdefer gpa.free(m.words);
        m.scales = try scales(gpa, sc);
        for (&m.metas, 0..) |*e, eid| {
            const u = eid % mixed_unique;
            e.* = std.mem.zeroes(fmt.TfpwExpertMeta);
            e.b_bits = bitsOf(u);
            e.gate_word_off = w_off[u][0];
            e.up_word_off = w_off[u][1];
            e.down_word_off = w_off[u][2];
            e.gate_sc_off = s_off[u][0];
            e.up_sc_off = s_off[u][1];
            e.down_sc_off = s_off[u][2];
        }
        return m;
    }

    pub fn deinit(m: Mixed, gpa: std.mem.Allocator) void {
        gpa.free(m.words);
        gpa.free(m.scales);
    }

    pub fn bitsOf(u: usize) u32 {
        return @intCast(u % 3 + 3);
    }
};
