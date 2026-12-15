//! Qwen4 NVFP4 mma experts on the CPU: the switch, admission, mma4::chunk and each fragment against a W4A4 sum.
const std = @import("std");
const t = std.testing;
const mma = @import("cuda_nvfp4_mma.zig");

extern fn q4mma_chunk(mode: c_int, r: c_int, c: c_int) c_int;
extern fn q4mma_slot(r: c_int, c: c_int) c_int;
extern fn q4mma_ld_row(lane: c_int) c_int;
extern fn q4mma_ld_chunk(lane: c_int) c_int;
extern fn q4mma_tile_of(m: c_int, experts: c_int, e: c_int, n: c_int, n0: c_int, kg: c_int) usize;
extern fn q4mma_word_at(tile: usize, n0: c_int, lane: c_int, j: c_int, kg: c_int) usize;
extern fn q4mma_scale_at(tile: usize, n0: c_int, g: c_int, j: c_int, kg: c_int) usize;
extern fn q4mma_pack(src: [*]const u8, n: c_int, ks: c_int, k0: c_int, k: c_int, count: c_int, dst: [*]u32) void;
extern fn q4mma_pack_scales(src: [*]const u8, n: c_int, ks: c_int, k0: c_int, k: c_int, dst: [*]u8, total: i64) void;

const kernel = @embedFile("../../../kernels/cuda/nvfp4_experts_mma.cu");
const wiring = @embedFile("cuda_safetensors_experts.zig");

fn int(v: usize) c_int {
    return @intCast(v);
}

test "Qwen4 NVFP4 mma: TF_QWEN4_CUDA_NVFP4_MMA is exact 0/1, off when unset, and refuses blank" {
    const e = @import("sys").environment;
    try t.expect(!e.rule(mma.env_name).blank_default);
    try t.expectEqual(false, try e.value(bool, mma.env_name, null, false));
    try t.expectEqual(false, try e.value(bool, mma.env_name, "0", false));
    try t.expectEqual(true, try e.value(bool, mma.env_name, "1", false));
    for ([_][]const u8{ "", " ", "2", "true", "on", " 1", "1 ", "01" }) |raw|
        try t.expectError(error.InvalidEnvironment, e.value(bool, mma.env_name, raw, false));
}

test "Qwen4 NVFP4 mma: default off keeps the CUDA-core NVFP4 load and both decode launches" {
    try t.expect(!mma.selected(true, false) and !mma.selected(false, true) and !mma.selected(false, false));
    try t.expect(mma.selected(true, true));
    for ([_][]const u8{
        "const use_mma = nvfp4_mma.selected(fmt == .nvfp4, try nvfp4_mma.requested());",
        "const layers = try a.alloc(LayerBuffers, if (use_mma) 0 else c.layers);",
        ".nvfp4 => if (!use_mma) try loadNvfp4Layers(a, driver, stream, r, c, layers, &loaded, p),",
        "var mma = if (use_mma) try MmaExperts(C).load(",
        "if (self.mma) |*m| try m.run(stream, layer, in.addr, rows, scratch.addr, out_experts.addr, self.plan, items, pairs) else {",
        "try self.grouped().decode(stream, .up, up_in, view, self.plan, scratch.addr, items, pairs, tile, -1);",
        "try self.grouped().decode(stream, .down_bf16, dn_in, view, self.plan, out_experts.addr, items, pairs, tile, -1);",
    }) |line| try t.expectEqual(@as(usize, 1), std.mem.count(u8, wiring, line));
    // the switch is read in exactly the two places that select the path: device bytes and the load
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, wiring, "nvfp4_mma.requested()"));
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, wiring, mma.env_name));
}

test "Qwen4 NVFP4 mma: admission takes sm_120 and sm_121 with both images and whole 128-column shapes" {
    const qwen: mma.Shape = .{ .hidden = 2048, .intermediate = 512, .experts = 256, .tile = 16 };
    const b = try mma.admit(121, 1, 1, qwen);
    try t.expectEqual(@as(usize, 256 * 512 * 2048), b.up);
    try t.expectEqual(@as(usize, 2 * 256 * 512 * 2048 / 16), b.up_scales);
    try t.expectEqual(@as(usize, 256 * 512 * 2048 / 2), b.down);
    try t.expectEqual(@as(usize, 256 * 512 * 2048 / 16), b.down_scales);
    try t.expectEqual(@as(usize, 3 * 256 * 4), b.alpha);
    _ = try mma.admit(120, 1, 1, qwen);
    for ([_]u32{ 0, 80, 86, 89, 90, 100, 103, 110, 122, 130 }) |sm| try t.expectError(error.Qwen4Nvfp4MmaDevice, mma.admit(sm, 1, 1, qwen));
    try t.expectError(error.Qwen4Nvfp4MmaImage, mma.admit(121, 0, 1, qwen));
    try t.expectError(error.Qwen4Nvfp4MmaImage, mma.admit(121, 1, 0, qwen));
    const bad = [_]mma.Shape{
        .{ .hidden = 2048, .intermediate = 96, .experts = 256, .tile = 16 },
        .{ .hidden = 64, .intermediate = 512, .experts = 256, .tile = 16 },
        .{ .hidden = 0, .intermediate = 512, .experts = 256, .tile = 16 },
        .{ .hidden = 2048, .intermediate = 512, .experts = 0, .tile = 16 },
        .{ .hidden = 2048, .intermediate = 512, .experts = 256, .tile = 0 },
        .{ .hidden = 2048, .intermediate = 512, .experts = 256, .tile = 17 },
        .{ .hidden = 1 << 31, .intermediate = 512, .experts = 256, .tile = 16 },
        .{ .hidden = 1 << 30, .intermediate = 1 << 30, .experts = 1 << 20, .tile = 16 },
    };
    for (bad) |s| try t.expectError(error.Qwen4Nvfp4MmaShape, mma.admit(121, 1, 1, s));
}

test "Qwen4 NVFP4 mma: scratch, grid, plane offsets and the shared input scale" {
    const s: mma.Shape = .{ .hidden = 2048, .intermediate = 512, .experts = 256, .tile = 16 };
    const sc = try mma.scratch(4, 8, s);
    try t.expectEqual(@as(usize, 4608), sc.pairs_at);
    try t.expectEqual(@as(usize, 4608 + 32 * 256 + 32 * 32), sc.total);
    try t.expectEqual(@as(usize, 5 * 256), (try mma.scratch(1, 8, s)).pairs_at);
    try t.expectError(error.Overflow, mma.scratch(std.math.maxInt(usize) / 4, 8, s));
    try t.expectEqual(@as(usize, 1), mma.grid(0, 512, 48));
    try t.expectEqual(@as(usize, 12), mma.grid(3, 512, 48));
    try t.expectEqual(@as(usize, 48 * mma.blocks_per_sm), mma.grid(4096, 2048, 48));
    try t.expectEqual(@as(f32, 0.75), mma.activationScale(&.{ 0.25, 0.75, 0.5 }));
    for ([_]usize{ 0, 1 }) |m| for ([_]usize{ 0, 2, 5 }) |e| {
        const tile = q4mma_tile_of(int(m), 6, int(e), 256, 0, 3);
        try t.expectEqual([2]usize{ tile * 256 * 8, tile * 64 * 4 }, mma.planeAt(m, 6, e, 256, 192));
    };
}

test "Qwen4 NVFP4 mma: mma4::chunk on the CPU, and ldmatrix's eight rows a phase in eight bank groups" {
    for (0..64) |r| for (0..4) |c| {
        try t.expectEqual(int(c ^ ((r >> 2) & 1)), q4mma_chunk(0, int(r), int(c & 1)) + int(c & 2));
        try t.expectEqual(int(c ^ ((r >> 1) & 3)), q4mma_chunk(1, int(r), int(c)));
    };
    var seen: [32]bool = @splat(false);
    for (0..4) |q| {
        var groups: [8]bool = @splat(false);
        var plain: [8]bool = @splat(false);
        var plain_distinct = true;
        for (0..8) |i| {
            const lane = int(8 * q + i);
            const row = q4mma_ld_row(lane);
            const ch = q4mma_ld_chunk(lane);
            const at: usize = @intCast(q4mma_slot(row, ch));
            try t.expect(!seen[at] and at / 2 == row);
            seen[at] = true;
            try t.expect(!groups[at % 8]);
            groups[at % 8] = true;
            const unswizzled: usize = @intCast(2 * row + ch);
            if (plain[unswizzled % 8]) plain_distinct = false;
            plain[unswizzled % 8] = true;
        }
        try t.expect(!plain_distinct);
    }
}

const experts = 3;
const k_in = 192;
const n_out = 256;
const steps = k_in / 64;
const src_rows = 40;

/// Checkpoint-order NVFP4 tensors, both planes packed by tf_ck_pack4's own bodies.
const Fixture = struct {
    x: [src_rows][k_in / 2]u8,
    xs: [src_rows][k_in / 16]u8,
    w: [2][experts][n_out][k_in / 2]u8,
    ws: [2][experts][n_out][k_in / 16]u8,
    words: [2 * experts * n_out * k_in / 8]u32,
    tiles: [2 * experts * n_out * k_in / 16]u8,

    fn init(f: *Fixture, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        r.bytes(std.mem.asBytes(&f.x));
        r.bytes(std.mem.asBytes(&f.w));
        for (std.mem.asBytes(&f.xs)) |*v| v.* = 0x30 + r.uintLessThan(u8, 0x20);
        for (std.mem.asBytes(&f.ws)) |*v| v.* = 0x30 + r.uintLessThan(u8, 0x20);
        for (0..2) |m| {
            const at = mma.planeAt(m, experts, 0, n_out, k_in);
            q4mma_pack(@ptrCast(&f.w[m]), n_out, k_in, 0, k_in, experts, f.words[at[0] / 4 ..].ptr);
            q4mma_pack_scales(@ptrCast(&f.ws[m]), n_out, k_in, 0, k_in, f.tiles[at[1]..].ptr, experts * n_out * (k_in / 16));
        }
    }
};

fn e2m1(code: u4) f64 {
    const mag = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const v = mag[code & 7];
    return if (code & 8 != 0) -v else v;
}

fn ue4m3(b: u8) f64 {
    const e: i32 = (b >> 3) & 15;
    const m: f64 = @floatFromInt(b & 7);
    return if (e == 0) m / 8 * std.math.pow(f64, 2, -6) else (1 + m / 8) * std.math.pow(f64, 2, @floatFromInt(e - 7));
}

fn nib(bytes: []const u8, k: usize) u4 {
    return @truncate(bytes[k / 2] >> @intCast(4 * (k % 2)));
}

fn le(bytes: []const u8) u32 {
    return std.mem.readInt(u32, bytes[0..4], .little);
}

/// One plan item through the kernel's loader, ldmatrix, fragment reads and epilogue, each mma at PTX's m16n8k64 layout.
fn item(f: *const Fixture, m: usize, e: usize, members: []const u32, slots: usize, swizzled: bool, out: *[src_rows * 8][n_out]?f64) void {
    const cnt = members.len;
    for (0..n_out / 128) |ct| for (0..4) |warp| {
        const n0 = ct * 128 + warp * 32;
        const tile = q4mma_tile_of(int(m), experts, int(e), n_out, int(n0), steps);
        var d: [4][32][4]f64 = @splat(@splat(@splat(0)));
        for (0..steps) |kg| {
            var stage: [32][16]u8 = undefined;
            var sa: [16]u32 = undefined;
            for (0..48) |tid| {
                const lrow = if (tid < 32) tid >> 1 else (tid - 32) & 15;
                const half = tid & 1;
                const live = lrow < cnt;
                const pair = members[if (live) lrow else 0];
                const xr = if (slots != 0) pair / slots else pair;
                if (tid < 32) {
                    const at: usize = @intCast(q4mma_slot(int(lrow), int(half)));
                    stage[at] = if (live) f.x[xr][kg * 32 + half * 16 ..][0..16].* else @splat(0);
                } else sa[lrow] = le(f.xs[xr][kg * 4 ..]);
            }
            for (0..4) |j| {
                var a: [16][64]f64 = undefined;
                var b: [64][8]f64 = undefined;
                var s_a: [16][4]f64 = undefined;
                var s_b: [8][4]f64 = undefined;
                for (0..32) |lane| {
                    const g = lane >> 2;
                    const tq = lane & 3;
                    var frag: [4]u32 = undefined;
                    for (0..4) |q| {
                        const src = int(8 * q + g);
                        const row = q4mma_ld_row(src);
                        const ch = q4mma_ld_chunk(src);
                        const at: usize = @intCast(if (swizzled) q4mma_slot(row, ch) else 2 * row + ch);
                        frag[q] = le(stage[at][4 * tq ..]);
                    }
                    const word = q4mma_word_at(tile, int(n0), int(lane), int(j), int(kg));
                    const bw = [2]u32{ f.words[2 * word], f.words[2 * word + 1] };
                    const sb = le(f.tiles[4 * q4mma_scale_at(tile, int(n0), int(g), int(j), int(kg)) ..]);
                    const sa_lane = sa[g + (tq & 1) * 8];
                    for (0..8) |i| {
                        const sh: u5 = @intCast(4 * i);
                        a[g][8 * tq + i] = e2m1(@truncate(frag[0] >> sh));
                        a[g + 8][8 * tq + i] = e2m1(@truncate(frag[1] >> sh));
                        a[g][32 + 8 * tq + i] = e2m1(@truncate(frag[2] >> sh));
                        a[g + 8][32 + 8 * tq + i] = e2m1(@truncate(frag[3] >> sh));
                        b[8 * tq + i][g] = e2m1(@truncate(bw[0] >> sh));
                        b[32 + 8 * tq + i][g] = e2m1(@truncate(bw[1] >> sh));
                    }
                    for (0..4) |kb| {
                        const v = ue4m3(@truncate(sa_lane >> @intCast(8 * kb)));
                        if (tq == 0) s_a[g][kb] = v;
                        if (tq == 1) s_a[g + 8][kb] = v;
                        if (tq == 0) s_b[g][kb] = ue4m3(@truncate(sb >> @intCast(8 * kb)));
                    }
                }
                for (0..32) |lane| for (0..4) |i| {
                    const r = (lane >> 2) + 8 * (i >> 1);
                    const c = 2 * (lane & 3) + (i & 1);
                    for (0..4) |kb| {
                        var sum: f64 = 0;
                        for (16 * kb..16 * kb + 16) |k| sum += a[r][k] * b[k][c];
                        d[j][lane][i] += s_a[r][kb] * s_b[c][kb] * sum;
                    }
                };
            }
        }
        for (0..32) |lane| for (0..2) |h| {
            const g = lane >> 2;
            if (g + 8 * h >= cnt) continue;
            for (0..4) |j| for (0..2) |i| {
                const col = n0 + j * 8 + 2 * (lane & 3) + i;
                std.debug.assert(out[members[g + 8 * h]][col] == null);
                out[members[g + 8 * h]][col] = d[j][lane][2 * h + i];
            };
        };
    };
}

/// The checkpoint's W4A4 sum, read straight from the unpacked tensors: x codes times weights, both block scales.
fn reference(f: *const Fixture, m: usize, e: usize, xr: usize, col: usize) f64 {
    var sum: f64 = 0;
    for (0..k_in) |k| {
        const x = e2m1(nib(&f.x[xr], k)) * ue4m3(f.xs[xr][k / 16]);
        sum += x * e2m1(nib(&f.w[m][e][col], k)) * ue4m3(f.ws[m][e][col][k / 16]);
    }
    return sum;
}

fn agree(f: *const Fixture, m: usize, e: usize, members: []const u32, slots: usize, swizzled: bool) !bool {
    const out = try t.allocator.create([src_rows * 8][n_out]?f64);
    defer t.allocator.destroy(out);
    for (out) |*row| @memset(row, null);
    item(f, m, e, members, slots, swizzled, out);
    var same = true;
    for (out, 0..) |row, pair| for (row, 0..) |v, col| {
        const listed = std.mem.indexOfScalar(u32, members, @intCast(pair)) != null;
        try t.expectEqual(listed, v != null);
        if (v) |got| same = same and got == reference(f, m, e, if (slots != 0) pair / slots else pair, col);
    };
    return same;
}

test "Qwen4 NVFP4 mma: each warp's fragments of the packed planes give the checkpoint's W4A4 sums" {
    const f = try t.allocator.create(Fixture);
    defer t.allocator.destroy(f);
    f.init(0x8040);
    const full = [_]u32{ 3, 9, 17, 40, 41, 66, 80, 95, 101, 130, 150, 177, 200, 233, 250, 300 };
    // up: token rows by pair / 8, a full item on the gate plane, a short one on the up plane; down: one pair row
    try t.expect(try agree(f, 0, 1, &full, 8, true));
    try t.expect(try agree(f, 1, 2, full[0..5], 8, true));
    try t.expect(try agree(f, 0, 2, &.{37}, 0, true));
    try t.expect(try agree(f, 1, 0, &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, 0, true));
    // the same reads without mma4::chunk's slots swap rows 4-7 and 12-15's halves: the sums must change
    try t.expect(!try agree(f, 0, 1, &full, 8, false));
}

test "Qwen4 NVFP4 mma: the kernel's loader roles, fragment picks and epilogue are the ones the CPU twin runs" {
    for ([_][]const u8{
        "const int lrow_load = tid < 2 * ROWS ? tid >> 1 : (tid - 2 * ROWS) & (ROWS - 1), half = tid & 1;",
        "const bool load_a = tid < 2 * ROWS, load_s = tid >= 2 * ROWS && tid < 3 * ROWS;",
        "const bool live = lrow_load < cnt;",
        "const int pair = __ldg(members + first + (live ? lrow_load : 0));",
        "const size_t xr = slots ? pair / slots : pair;",
        "const uint8_t* a_src = codes + xr * (K / 2) + half * 16;",
        "if (load_a) qmm_frag::cp16z(&p.a[slot(lrow_load, half)], a_src + kg * 32, live);",
        "if (load_s) qmm_frag::cp4(&p.sa[lrow_load], s_src + kg * 4);",
        "qmm_frag::ldmatrix4(a, &p.a[slot(lrow, lchunk)]);",
        "const uint32_t sa = p.sa[g + (t & 1) * 8];",
        "const int it = unit / NB, n0 = (unit - it * NB) * COLS + warp * 8 * TJ;",
        "for (int m = 0; m < PLANES; ++m) tile[m] = tile_of(m, experts, e, N, n0, KG);",
        "if (g + 8 * h >= cnt) continue;",
        "const int col = n0 + j * 8 + 2 * t;",
        "mma4::mma_fp4(acc[m][j], a, b.x, b.y, sa, sb);",
        "o0 = swiglu(acc[0][j][2 * h] * ag, acc[1][j][2 * h] * au);",
        "const float ag = __ldg(alpha + e), au = __ldg(alpha + experts + e);",
    }) |line| try t.expectEqual(@as(usize, 1), std.mem.count(u8, kernel, line));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, kernel, "constexpr int ROWS = 16;"));
    try t.expectEqual(mma.item_rows, 16);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, kernel, "constexpr int COLS = WARPS * 8 * TJ;  // a block's 128 columns"));
    try t.expectEqual(mma.block_columns, 128);
}
