//! Standalone benchmark driver for `dfloat11.decode`: times realistic and edge BF16 weight groups with SHA-256 parity.

const std = @import("std");
const dfloat11 = @import("dfloat11.zig");

const pointer: u8 = 240;

const Code = struct { sym: u8, bits: u32, len: u6 };

const Workload = struct {
    name: []const u8,
    elements: usize,
    threads_per_block: u32,
    iters: usize,
    kind: enum { bf16_gaussian, bf16_wide_2tbl, bf16_deep_4tbl, bf16_skewed_1bit, bf16_medium_32k, bf16_small_4k, bf16_tiny_1500 },
};

const workloads = [_]Workload{
    .{ .name = "bf16_gaussian_4m", .elements = 4_194_304, .threads_per_block = 512, .iters = 16, .kind = .bf16_gaussian },
    .{ .name = "bf16_wide_2tbl_4m", .elements = 4_194_304, .threads_per_block = 512, .iters = 16, .kind = .bf16_wide_2tbl },
    .{ .name = "bf16_deep_4tbl_2m", .elements = 2_097_152, .threads_per_block = 512, .iters = 16, .kind = .bf16_deep_4tbl },
    .{ .name = "bf16_skewed_1bit_4m", .elements = 4_194_304, .threads_per_block = 512, .iters = 16, .kind = .bf16_skewed_1bit },
    .{ .name = "bf16_medium_32k", .elements = 32_768, .threads_per_block = 512, .iters = 512, .kind = .bf16_medium_32k },
    .{ .name = "bf16_small_4k", .elements = 4096, .threads_per_block = 64, .iters = 4000, .kind = .bf16_small_4k },
    .{ .name = "bf16_tiny_1500", .elements = 1500, .threads_per_block = 4, .iters = 8000, .kind = .bf16_tiny_1500 },
};

/// Typical neural BF16 weight exponent distribution (~2.65 bits/exponent, 1-2 tables).
const gaussian_codes = [_]Code{
    .{ .sym = 0x79, .bits = 0b00, .len = 2 },
    .{ .sym = 0x78, .bits = 0b01, .len = 2 },
    .{ .sym = 0x7a, .bits = 0b100, .len = 3 },
    .{ .sym = 0x77, .bits = 0b101, .len = 3 },
    .{ .sym = 0x7b, .bits = 0b1100, .len = 4 },
    .{ .sym = 0x76, .bits = 0b1101, .len = 4 },
    .{ .sym = 0x75, .bits = 0b11100, .len = 5 },
    .{ .sym = 0x7c, .bits = 0b11101, .len = 5 },
    .{ .sym = 0x74, .bits = 0b111100, .len = 6 },
    .{ .sym = 0x73, .bits = 0b1111010, .len = 7 },
    .{ .sym = 0x7d, .bits = 0b1111011, .len = 7 },
    .{ .sym = 0x72, .bits = 0b11111000, .len = 8 },
    .{ .sym = 0x71, .bits = 0b11111001, .len = 8 },
    .{ .sym = 0x70, .bits = 0b11111010, .len = 8 },
    .{ .sym = 0x7e, .bits = 0b11111011, .len = 8 },
    .{ .sym = 0x6f, .bits = 0b11111100, .len = 8 },
    .{ .sym = 0x6e, .bits = 0b11111101, .len = 8 },
    .{ .sym = 0x6d, .bits = 0b11111110, .len = 8 },
    .{ .sym = 0x6c, .bits = 0b11111111_0, .len = 9 },
    .{ .sym = 0x6b, .bits = 0b11111111_10, .len = 10 },
    .{ .sym = 0x6a, .bits = 0b11111111_110, .len = 11 },
    .{ .sym = 0x69, .bits = 0b11111111_1110, .len = 12 },
    .{ .sym = 0x68, .bits = 0b11111111_11110, .len = 13 },
    .{ .sym = 0x67, .bits = 0b11111111_111110, .len = 14 },
    .{ .sym = 0x66, .bits = 0b11111111_1111110, .len = 15 },
    .{ .sym = 0x65, .bits = 0b11111111_11111110, .len = 16 },
};

const deep_codes = [_]Code{
    .{ .sym = 0x78, .bits = 0b00, .len = 2 },
    .{ .sym = 0x79, .bits = 0b01, .len = 2 },
    .{ .sym = 0x7a, .bits = 0b100, .len = 3 },
    .{ .sym = 0x77, .bits = 0b101, .len = 3 },
    .{ .sym = 0x7b, .bits = 0b1100, .len = 4 },
    .{ .sym = 0x76, .bits = 0b1101, .len = 4 },
    .{ .sym = 0x7c, .bits = 0b11100, .len = 5 },
    .{ .sym = 0x75, .bits = 0b111010, .len = 6 },
    .{ .sym = 0x7d, .bits = 0b1110110, .len = 7 },
    .{ .sym = 0x74, .bits = 0b11101110, .len = 8 },
    .{ .sym = 0x7e, .bits = 0b11101111, .len = 8 },
    .{ .sym = 0x73, .bits = 0b1111_1111_0, .len = 9 },
    .{ .sym = 0x72, .bits = 0b1111_1111_10, .len = 10 },
    .{ .sym = 0x71, .bits = 0b1111_1111_110, .len = 11 },
    .{ .sym = 0x70, .bits = 0b1111_1111_1110, .len = 12 },
    .{ .sym = 0x6f, .bits = 0b1111_1111_1111_0, .len = 13 },
    .{ .sym = 0x6e, .bits = 0b1111_1111_1111_1111_0, .len = 17 },
    .{ .sym = 0x6d, .bits = 0b1111_1111_1111_1111_1111_0, .len = 21 },
    .{ .sym = 0x6c, .bits = 0b1111_1111_1111_1111_1111_1111_0, .len = 25 },
    .{ .sym = 0x6b, .bits = 0b1111_1111_1111_1111_1111_1111_1111_10, .len = 30 },
};

const skewed_codes = [_]Code{
    .{ .sym = 0x78, .bits = 0b0, .len = 1 },
    .{ .sym = 0x79, .bits = 0b10, .len = 2 },
    .{ .sym = 0x7a, .bits = 0b110, .len = 3 },
    .{ .sym = 0x77, .bits = 0b111, .len = 3 },
};

fn buildLuts(gpa: std.mem.Allocator, codes: []const Code) ![]u8 {
    var tables: std.ArrayList([256]u8) = .empty;
    defer tables.deinit(gpa);
    try tables.append(gpa, @splat(0));
    var lengths: [256]u8 = @splat(0);
    for (codes) |c| {
        lengths[c.sym] = @intCast(c.len);
        const depth = (c.len + 7) / 8;
        var tbl: usize = 0;
        for (0..depth - 1) |lvl| {
            const shift: u5 = @intCast(c.len - 8 * (lvl + 1));
            const byte: usize = (c.bits >> shift) & 0xff;
            if (tables.items[tbl][byte] == 0) {
                const child = tables.items.len;
                try tables.append(gpa, @splat(0));
                tables.items[tbl][byte] = @intCast(256 - child);
            }
            tbl = 256 - @as(usize, tables.items[tbl][byte]);
        }
        const rem_bits: u6 = c.len - @as(u6, @intCast((depth - 1) * 8));
        const prefix: usize = (c.bits & ((@as(u32, 1) << @intCast(rem_bits)) - 1)) << @intCast(8 - rem_bits);
        const span: usize = @as(usize, 1) << @intCast(8 - rem_bits);
        @memset(tables.items[tbl][prefix .. prefix + span], c.sym);
    }
    const out = try gpa.alloc(u8, (tables.items.len + 1) * 256);
    for (tables.items, 0..) |tbl, idx| @memcpy(out[256 * idx ..][0..256], &tbl);
    @memcpy(out[256 * tables.items.len ..][0..256], &lengths);
    return out;
}

fn setGap(gaps: []u8, j: u64, v: u5) void {
    for (0..5) |k| {
        const bit = 5 * j + k;
        const mask = @as(u8, 0x80) >> @intCast(bit % 8);
        if (((v >> @intCast(4 - k)) & 1) != 0) gaps[@intCast(bit / 8)] |= mask else gaps[@intCast(bit / 8)] &= ~mask;
    }
}

const BuiltGroup = struct {
    luts: []u8,
    enc: []u8,
    sm: []u8,
    pos: []u8,
    gaps: []u8,
    threads_per_block: u32,

    fn deinit(self: *BuiltGroup, gpa: std.mem.Allocator) void {
        gpa.free(self.luts);
        gpa.free(self.enc);
        gpa.free(self.sm);
        gpa.free(self.pos);
        gpa.free(self.gaps);
    }

    fn group(self: *const BuiltGroup) dfloat11.Group {
        return .{
            .luts = self.luts,
            .encoded_exponent = self.enc,
            .sign_mantissa = self.sm,
            .output_positions = self.pos,
            .gaps = self.gaps,
            .threads_per_block = self.threads_per_block,
        };
    }
};

fn buildWorkload(gpa: std.mem.Allocator, w: Workload) !BuiltGroup {
    const codes: []const Code = switch (w.kind) {
        .bf16_gaussian, .bf16_wide_2tbl, .bf16_medium_32k, .bf16_small_4k, .bf16_tiny_1500 => &gaussian_codes,
        .bf16_deep_4tbl => &deep_codes,
        .bf16_skewed_1bit => &skewed_codes,
    };
    var code_map: [256]Code = @splat(.{ .sym = 0, .bits = 0, .len = 0 });
    for (codes) |c| code_map[c.sym] = c;
    const luts = try buildLuts(gpa, codes);
    errdefer gpa.free(luts);

    const exps = try gpa.alloc(u8, w.elements);
    defer gpa.free(exps);
    const sm = try gpa.alloc(u8, w.elements);
    errdefer gpa.free(sm);

    var prng = std.Random.DefaultPrng.init(0xdf11_b34c + @as(u64, @backingInt(w.kind)));
    const r = prng.random();
    for (0..w.elements) |i| {
        sm[i] = r.int(u8);
        const u = r.uintLessThan(u32, 10000);
        exps[i] = switch (w.kind) {
            .bf16_gaussian, .bf16_medium_32k, .bf16_small_4k, .bf16_tiny_1500 => if (u < 2900) 0x79 else if (u < 5500) 0x78 else if (u < 7000) 0x7a else if (u < 8200) 0x77 else if (u < 8900) 0x7b else if (u < 9400) 0x76 else if (u < 9650) 0x75 else if (u < 9820) 0x7c else if (u < 9910) 0x74 else if (u < 9955) 0x73 else if (u < 9980) 0x7d else if (u < 9992) 0x72 else 0x6c,
            .bf16_wide_2tbl => if (u < 1800) 0x79 else if (u < 3500) 0x78 else if (u < 5000) 0x7a else if (u < 6300) 0x77 else if (u < 7300) 0x7b else if (u < 8100) 0x76 else if (u < 8600) 0x75 else if (u < 9000) 0x7c else if (u < 9300) 0x74 else if (u < 9500) 0x73 else if (u < 9650) 0x7d else if (u < 9780) 0x72 else if (u < 9860) 0x6c else if (u < 9920) 0x6b else if (u < 9960) 0x6a else 0x69,
            .bf16_deep_4tbl => if (u < 2400) 0x78 else if (u < 4700) 0x79 else if (u < 6200) 0x7a else if (u < 7400) 0x77 else if (u < 8200) 0x7b else if (u < 8800) 0x76 else if (u < 9200) 0x7c else if (u < 9450) 0x75 else if (u < 9650) 0x7d else if (u < 9750) 0x74 else if (u < 9830) 0x7e else if (u < 9880) 0x73 else if (u < 9920) 0x72 else if (u < 9950) 0x71 else if (u < 9970) 0x70 else if (u < 9982) 0x6f else if (u < 9990) 0x6e else if (u < 9995) 0x6d else if (u < 9998) 0x6c else 0x6b,
            .bf16_skewed_1bit => if (u < 7200) 0x78 else if (u < 8800) 0x79 else if (u < 9400) 0x7a else 0x77,
        };
    }

    var total_bits: u64 = 0;
    for (exps) |e| total_bits += code_map[e].len;
    const enc_len: usize = @intCast((total_bits + 7) / 8);
    const enc = try gpa.alloc(u8, enc_len);
    errdefer gpa.free(enc);
    @memset(enc, 0);

    const threads: u64 = (@as(u64, enc_len) + 7) / 8;
    const blocks: usize = @intCast((threads + w.threads_per_block - 1) / w.threads_per_block);
    const total_threads: u64 = @as(u64, blocks) * w.threads_per_block;
    const gaps = try gpa.alloc(u8, @intCast((5 * total_threads + 7) / 8));
    errdefer gpa.free(gaps);
    @memset(gaps, 0);

    const pos_bytes = try gpa.alloc(u8, (blocks + 1) * 4);
    errdefer gpa.free(pos_bytes);
    @memset(pos_bytes, 0);

    var bit_pos: u64 = 0;
    var cur_thread: u64 = 0;
    var cur_block: usize = 0;
    std.mem.writeInt(u32, pos_bytes[0..4], 0, .little);
    for (exps, 0..) |e, i| {
        const th = bit_pos / 64;
        if (th != cur_thread) {
            setGap(gaps, th, @intCast(bit_pos - th * 64));
            cur_thread = th;
            const blk: usize = @intCast(th / w.threads_per_block);
            while (cur_block < blk) {
                cur_block += 1;
                std.mem.writeInt(u32, pos_bytes[4 * cur_block ..][0..4], @intCast(i), .little);
            }
        }
        const c = code_map[e];
        var b: u6 = 0;
        while (b < c.len) : (b += 1) {
            if (((c.bits >> @intCast(c.len - 1 - b)) & 1) != 0) {
                const p = bit_pos + b;
                enc[@intCast(p / 8)] |= @as(u8, 0x80) >> @intCast(p % 8);
            }
        }
        bit_pos += c.len;
    }
    while (cur_block < blocks) {
        cur_block += 1;
        std.mem.writeInt(u32, pos_bytes[4 * cur_block ..][0..4], @intCast(w.elements), .little);
    }

    return .{ .luts = luts, .enc = enc, .sm = sm, .pos = pos_bytes, .gaps = gaps, .threads_per_block = w.threads_per_block };
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    for (workloads) |w| {
        var bg = try buildWorkload(gpa, w);
        defer bg.deinit(gpa);
        const g = bg.group();
        const out = try gpa.alignedAlloc(u8, .@"64", 2 * w.elements);
        defer gpa.free(out);
        // Warm-up run + SHA-256 parity digest over full decoded BF16 output.
        try dfloat11.decode(g, out);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(out, &digest, .{});
        const start = std.Io.Clock.awake.now(io);
        for (0..w.iters) |_| {
            try dfloat11.decode(g, out);
            std.mem.doNotOptimizeAway(out.ptr);
        }
        const elapsed_ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
        const us_per_call = @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(w.iters)) / 1000.0;
        const hex = std.fmt.bytesToHex(digest, .lower);
        const compressed_bytes = bg.luts.len + bg.enc.len + bg.sm.len + bg.pos.len + bg.gaps.len;
        std.debug.print("{s}\t{d}\t{d}\t{d}\t{d:.3}\t{s}\n", .{
            w.name,
            w.elements,
            2 * w.elements,
            compressed_bytes,
            us_per_call,
            hex[0..16],
        });
    }
}
