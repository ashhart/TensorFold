//! Every MLX width on qlinear's tiles: narrow products equal the 8-bit tiles', within float64, rows byte-equal.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const quant_ref = @import("quant_ref_tests.zig");
const Gpu = check.Gpu;

const qlinear = cuda.qlinear;
const Rig = quant_ref.RigT;
const bf = quant_ref.helpers.bfOf;
const bf16 = quant_ref.helpers.bf16Of;

/// `codes` packed `bits` wide, low code first, into little-endian words (MLX's layout; a code may cross a word).
fn packCodes(bits: u8, codes: []const u8, words: []u32) void {
    @memset(words, 0);
    for (codes, 0..) |code, i| {
        const bit = i * bits;
        const v: u64 = @as(u64, code) << @intCast(bit & 31);
        words[bit >> 5] |= @truncate(v);
        if ((bit & 31) + bits > 32) words[(bit >> 5) + 1] |= @truncate(v >> 32);
    }
}

const Matrix = struct { codes: []u8, scales: []u16, biases: []u16, n: usize, k: usize, bits: u8, group: u8 = 64 };

/// Random codes of `bits`, and per-`group` scales and biases (bias near -scale * half range).
fn matrixGroup(r: *Rig, n: usize, k: usize, bits: u8, group: u8) !Matrix {
    const codes = try r.a.alloc(u8, n * k);
    for (codes) |*c| c.* = @intCast(r.rng.uintLessThan(u16, @as(u16, 1) << @intCast(bits)));
    const scales = try r.a.alloc(u16, n * (k / group));
    const biases = try r.a.alloc(u16, n * (k / group));
    const half: f32 = @floatFromInt(@as(u16, 1) << @intCast(bits - 1));
    for (scales, biases) |*s, *b| {
        const sv = (r.rng.float(f32) * 0.9 + 0.1) * 0.02 / half;
        s.* = bf16(sv);
        b.* = bf16(-bf32(s.*) * half * (0.8 + 0.4 * r.rng.float(f32)));
    }
    return .{ .codes = codes, .scales = scales, .biases = biases, .n = n, .k = k, .bits = bits, .group = group };
}

fn matrix(r: *Rig, n: usize, k: usize, bits: u8) !Matrix {
    return matrixGroup(r, n, k, bits, 64);
}

fn bf32(x: u16) f32 {
    return @floatCast(bf(x));
}

/// The matrix's MLX words at `bits` (its own width, or a wider one its codes fit).
fn mlxWords(r: *Rig, m: Matrix, bits: u8) ![]u32 {
    const out = try r.a.alloc(u32, m.n * m.k * bits / 32);
    packCodes(bits, m.codes, out);
    return out;
}

/// y = x (s q + b)^T in float64 with its bound, and a looser one for bf16-rounded weights (dequantRow8 + bf16 matmul).
fn reference(r: *Rig, x: []const u16, rows: usize, m: Matrix) !struct { want: []f64, tol: []f64, loose: []f64 } {
    const want = try r.a.alloc(f64, rows * m.n);
    const tol = try r.a.alloc(f64, rows * m.n);
    const loose = try r.a.alloc(f64, rows * m.n);
    const kg = m.k / m.group;
    for (0..rows) |row| for (0..m.n) |j| {
        var sum: f64 = 0;
        var abs: f64 = 0;
        for (0..m.k) |i| {
            const g = j * kg + i / m.group;
            const s = bf(m.scales[g]);
            const b = bf(m.biases[g]);
            const q: f64 = @floatFromInt(m.codes[j * m.k + i]);
            const xv = bf(x[row * m.k + i]);
            sum += xv * (s * q + b);
            abs += @abs(xv) * (@abs(s * q) + @abs(b));
        }
        want[row * m.n + j] = sum;
        tol[row * m.n + j] = @abs(sum) * std.math.pow(f64, 2, -7) + abs * std.math.pow(f64, 2, -12) + 1e-30;
        loose[row * m.n + j] = @abs(sum) * std.math.pow(f64, 2, -7) + abs * std.math.pow(f64, 2, -8) + 1e-30;
    };
    return .{ .want = want, .tol = tol, .loose = loose };
}

/// Exact BF16-dequantized weight reference (`bf16(q * s + b)` per element, accumulated in float64) for group-32 8-bit.
fn referenceDequantBf16(r: *Rig, x: []const u16, rows: usize, m: Matrix) !struct { want: []f64, tol_bf16: []f64, tol_f32: []f64 } {
    const want = try r.a.alloc(f64, rows * m.n);
    const tol_bf16 = try r.a.alloc(f64, rows * m.n);
    const tol_f32 = try r.a.alloc(f64, rows * m.n);
    const kg = m.k / m.group;
    for (0..rows) |row| for (0..m.n) |j| {
        var sum: f64 = 0;
        var abs: f64 = 0;
        for (0..m.k) |i| {
            const g = j * kg + i / m.group;
            const s = bf32(m.scales[g]);
            const b = bf32(m.biases[g]);
            const q: f32 = @floatFromInt(m.codes[j * m.k + i]);
            const w_bf16 = bf(bf16(q * s + b)); // dequantRow8's fp32 product and sum, then bf16
            const xv = bf(x[row * m.k + i]);
            sum += xv * w_bf16;
            abs += @abs(xv) * @abs(w_bf16);
        }
        want[row * m.n + j] = sum;
        // bf16 output rounding (2^-7) + fp32 accumulation (2^-12)
        tol_bf16[row * m.n + j] = @abs(sum) * std.math.pow(f64, 2, -7) + abs * std.math.pow(f64, 2, -12) + 1e-30;
        // fp32 output: only fp32 accumulation error over the exact same bf16 dequantized weights
        tol_f32[row * m.n + j] = @abs(sum) * std.math.pow(f64, 2, -18) + abs * std.math.pow(f64, 2, -16) + 1e-30;
    };
    return .{ .want = want, .tol_bf16 = tol_bf16, .tol_f32 = tol_f32 };
}

/// tf_q35_sums's 64-group sums: fp32, in order.
fn sums(r: *Rig, x: []const u16, rows: usize, k: usize) ![]f32 {
    const out = try r.a.alloc(f32, rows * k / 64);
    for (0..rows) |row| for (0..k / 64) |g| {
        var s: f32 = 0;
        for (0..64) |j| s += bf32(x[row * k + g * 64 + j]);
        out[row * (k / 64) + g] = s;
    };
    return out;
}

const Kernels = struct { a4: *const qlinear.Affine4Kernels, an: *const qlinear.AffineNKernels };

/// One width at one shape: tiles or products against the host-widened codes', products against float64, rows and paths.
fn width(r: *Rig, k_: Kernels, n: usize, k: usize, bits: u8) !void {
    var name: [128]u8 = undefined;
    const m = try matrix(r, n, k, bits);
    const served = qlinear.servedBits(bits);
    const own = try r.dev(std.mem.sliceAsBytes(try mlxWords(r, m, bits)));
    const ds = try r.dev(std.mem.sliceAsBytes(m.scales));
    const db = try r.dev(std.mem.sliceAsBytes(m.biases));
    const l4 = qlinear.Affine4.layout(n, k);
    const npad = l4.npad;
    const words_len = if (served == 4) l4.words else qlinear.AffineN.layout(n, k, served).words;
    const t_own = try r.zeros(words_len);
    const ts = try r.zeros(l4.scales);
    const tb = try r.zeros(l4.scales);
    var t_wide: u64 = 0; // the 8-bit tiles of the codes widened on the host (narrow widths)
    if (served == 4) {
        // AffineN's pack onto the affine-4 tiles equals the affine-4 pack a 4-bit checkpoint gets
        try k_.an.packAt(r.s, own, bits, n, k, t_own, 4);
        const t4 = try r.zeros(words_len);
        try k_.a4.pack(r.s, own, ds, db, .{ .w = t4, .s = ts, .b = tb, .n = n, .k = k, .npad = npad });
        try check.sameBytes(try std.fmt.bufPrint(&name, "4-bit codes [{d}, {d}]: AffineN's pack equals the affine-4 pack", .{ n, k }), try r.back(t_own, words_len), try r.back(t4, words_len));
    } else {
        try k_.an.packWords(r.s, own, bits, n, k, t_own);
        try k_.an.packTable(r.s, ds, n, k, npad, ts);
        try k_.an.packTable(r.s, db, n, k, npad, tb);
        if (served != 8) {
            const l8 = qlinear.AffineN.layout(n, k, 8);
            t_wide = try r.zeros(l8.words);
            try k_.an.packWords(r.s, try r.dev(std.mem.sliceAsBytes(try mlxWords(r, m, 8))), 8, n, k, t_wide);
            // the device's widening pack onto 8-bit tiles equals the host-widened codes' pack
            const t8 = try r.zeros(l8.words);
            try k_.an.packAt(r.s, own, bits, n, k, t8, 8);
            try check.sameBytes(try std.fmt.bufPrint(&name, "{d}-bit codes [{d}, {d}]: 8-bit tiles equal the widened codes'", .{ bits, n, k }), try r.back(t8, l8.words), try r.back(t_wide, l8.words));
        }
    }
    // the embedding's widen: rows of `bits` codes into rows of the width the embed kernels read, word for word
    const row = qlinear.rowBits(bits);
    const widened = try r.zeros(n * k * row / 8);
    try k_.an.widen(r.s, own, bits, n, k, widened, row);
    const wide_rows = try r.dev(std.mem.sliceAsBytes(try mlxWords(r, m, row)));
    try check.sameBytes(try std.fmt.bufPrint(&name, "{d}-bit rows [{d}, {d}] widened to {d} bits", .{ bits, n, k, row }), try r.back(widened, n * k * row / 8), try r.back(wide_rows, n * k * row / 8));
    // products: 16 rows against float64, fewer rows byte-equal to the 16-row call's first rows
    const most = 16;
    const x = try r.bfs(most * k, 1.0);
    const dx = try r.dev(std.mem.sliceAsBytes(x));
    const dxs = try r.dev(std.mem.sliceAsBytes(try sums(r, x, most, k)));
    const ref = try reference(r, x, most, m);
    const counts = [_]usize{ 1, 2, 3, 4, 8, 9, most };
    var outs: [counts.len]u64 = undefined;
    for (counts, &outs) |rows, *o| {
        o.* = try r.zeros(rows * n * 2);
        if (served == 4) {
            try k_.a4.decode(r.s, dx, dxs, .{ .w = t_own, .s = ts, .b = tb, .n = n, .k = k, .npad = npad }, o.*, rows);
        } else {
            try k_.an.decode(r.s, dx, dxs, .{ .w = t_own, .s = ts, .b = tb, .n = n, .k = k, .npad = npad, .bits = served }, o.*, rows);
        }
    }
    if (bits == 6 or bits == 8) for (counts, outs) |rows, resident| {
        const raw = try r.zeros(rows * n * 2);
        try k_.an.decodeRaw(r.s, dx, dxs, .{ .w = own, .s = ds, .b = db, .n = n, .k = k, .bits = bits }, raw, rows);
        try check.sameBytes(try std.fmt.bufPrint(&name, "{d}-bit raw [{d}, {d}], {d} rows: unchanged MLX tables equal tiled decode", .{ bits, n, k, rows }), try r.back(raw, rows * n * 2), try r.back(resident, rows * n * 2));
    };
    // a narrow width's products: the same bits as its codes' on the 8-bit tiles, at every row count
    if (t_wide != 0) for (counts, outs) |rows, o| {
        const w8 = try r.zeros(rows * n * 2);
        try k_.an.decode(r.s, dx, dxs, .{ .w = t_wide, .s = ts, .b = tb, .n = n, .k = k, .npad = npad, .bits = 8 }, w8, rows);
        try check.sameBytes(try std.fmt.bufPrint(&name, "{d}-bit [{d}, {d}], {d} rows: equal the 8-bit tiles' products", .{ bits, n, k, rows }), try r.back(o, rows * n * 2), try r.back(w8, rows * n * 2));
    };
    try r.close(try std.fmt.bufPrint(&name, "{d}-bit [{d}, {d}] decode, {d} rows", .{ bits, n, k, most }), outs[counts.len - 1], false, ref.want, ref.tol);
    for (counts[0 .. counts.len - 1], outs[0 .. counts.len - 1]) |rows, o| {
        const a = try r.back(outs[counts.len - 1], rows * n * 2);
        const b = try r.back(o, rows * n * 2);
        try check.sameBytes(try std.fmt.bufPrint(&name, "{d}-bit [{d}, {d}]: {d} rows equal the 16-row call's", .{ bits, n, k, rows }), b, a);
    }
    try prompt(r, k_, m, own, t_own, t_wide, ts, tb);
    // AffineN's two paths: split-K CTAs and lane_gemv's loop over slices give one row the same bits
    if (served != 4) if (k_.an.split != null and qlinear.splitK(n, k) > 1) {
        var plain = k_.an.*;
        plain.split = null;
        const o = try r.zeros(most * n * 2);
        try plain.decode(r.s, dx, dxs, .{ .w = t_own, .s = ts, .b = tb, .n = n, .k = k, .npad = npad, .bits = served }, o, most);
        try check.sameBytes(try std.fmt.bufPrint(&name, "{d}-bit [{d}, {d}]: split-K equals lane_gemv's slices", .{ bits, n, k }), try r.back(o, most * n * 2), try r.back(outs[counts.len - 1], most * n * 2));
    };
}

/// The prompt GEMM over 144 rows: against float64, and bit for bit against the 4-bit or 8-bit tiles' GEMM.
fn prompt(r: *Rig, k_: Kernels, m: Matrix, own: u64, t_own: u64, t_wide: u64, ts: u64, tb: u64) !void {
    var name: [128]u8 = undefined;
    const n = m.n;
    const k = m.k;
    const bits = m.bits;
    const served = qlinear.servedBits(bits);
    const npad = qlinear.Affine4.layout(n, k).npad;
    const rows = 144;
    const x = try r.bfs(rows * k, 1.0);
    const dx = try r.dev(std.mem.sliceAsBytes(x));
    const ref = try reference(r, x, rows, m);
    const o = try r.zeros(rows * n * 2);
    if (served == 4) {
        try k_.a4.prompt(r.s, dx, .{ .w = t_own, .s = ts, .b = tb, .n = n, .k = k, .npad = npad }, o, rows);
    } else {
        try k_.an.prompt(r.s, dx, .{ .w = t_own, .s = ts, .b = tb, .n = n, .k = k, .npad = npad, .bits = served }, o, rows);
    }
    try r.close(try std.fmt.bufPrint(&name, "{d}-bit [{d}, {d}] prompt GEMM, {d} rows", .{ bits, n, k, rows }), o, false, ref.want, ref.loose);
    if (served == 4 or served == 8) return;
    const same = try r.zeros(rows * n * 2);
    if (bits < 4) {
        // the affine-4 prompt GEMM over these codes widened to 4 bits
        const t4 = try r.zeros(qlinear.Affine4.layout(n, k).words);
        try k_.an.packAt(r.s, own, bits, n, k, t4, 4);
        try k_.a4.prompt(r.s, dx, .{ .w = t4, .s = ts, .b = tb, .n = n, .k = k, .npad = npad }, same, rows);
    } else {
        try k_.an.prompt(r.s, dx, .{ .w = t_wide, .s = ts, .b = tb, .n = n, .k = k, .npad = npad, .bits = 8 }, same, rows);
    }
    try check.sameBytes(try std.fmt.bufPrint(&name, "{d}-bit [{d}, {d}] prompt GEMM equals the {d}-bit tiles'", .{ bits, n, k, if (bits < 4) @as(u8, 4) else 8 }), try r.back(o, rows * n * 2), try r.back(same, rows * n * 2));
}

/// Group-32 8-bit parity: gemv == split == prefill byte-equal across BF16/FP32 and all M, and within BF16 ref.
fn checkGroup32(gpu: Gpu, an: *const qlinear.AffineNKernels, n: usize, k: usize, row_counts: []const usize, ref_rows: usize) !f64 {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var prng = std.Random.DefaultPrng.init(31 + n * 7 + k);
    var r: Rig = .{ .gpu = gpu, .a = arena.allocator(), .s = s, .rng = prng.random() };
    defer {
        for (r.bufs.items) |*b| b.free();
        r.bufs.deinit(gpu.gpa);
    }
    var name: [160]u8 = undefined;
    const m = try matrixGroup(&r, n, k, 8, 32);
    const own = try r.dev(std.mem.sliceAsBytes(try mlxWords(&r, m, 8)));
    const ds = try r.dev(std.mem.sliceAsBytes(m.scales));
    const db = try r.dev(std.mem.sliceAsBytes(m.biases));
    const lay = qlinear.AffineN.layoutGroup(n, k, 8, 32);
    const tw = try r.zeros(lay.words);
    const ts = try r.zeros(lay.scales);
    const tb = try r.zeros(lay.scales);
    try an.packWordsG32(r.s, own, n, k, tw);
    try an.packTableGroup(r.s, ds, n, k, lay.npad, 32, ts);
    try an.packTableGroup(r.s, db, n, k, lay.npad, 32, tb);
    const q: qlinear.AffineN = .{ .w = tw, .s = ts, .b = tb, .n = n, .k = k, .npad = lay.npad, .bits = 8, .group = 32 };

    const max_rows = row_counts[row_counts.len - 1];
    const x = try r.bfs(max_rows * k, 1.0);
    const dx = try r.dev(std.mem.sliceAsBytes(x));
    const ref = try referenceDequantBf16(&r, x[0 .. ref_rows * k], ref_rows, m);

    var plain = an.*;
    plain.split = null;

    for ([_]bool{ false, true }) |f32_out| {
        const elem: usize = if (f32_out) 4 else 2;
        const kind = if (f32_out) "f32" else "bf16";
        // Reference full promptG32 output at max_rows
        const pf_full = try r.zeros(max_rows * n * elem);
        try an.promptG32(r.s, dx, k, q, pf_full, max_rows, f32_out);
        const pf_bytes = try r.back(pf_full, max_rows * n * elem);
        // Check first ref_rows against exact BF16 dequantized reference
        try r.close(try std.fmt.bufPrint(&name, "g32 [{d}, {d}] {s} prompt, {d} rows", .{ n, k, kind, ref_rows }), pf_full, f32_out, ref.want, if (f32_out) ref.tol_f32 else ref.tol_bf16);

        for (row_counts) |rows| {
            // 1. gemv (no split) must be byte-equal to promptG32's first `rows` rows
            if (rows <= 64) {
                const og = try r.zeros(rows * n * elem);
                try plain.decodeG32(r.s, dx, k, q, og, rows, f32_out);
                try check.sameBytes(try std.fmt.bufPrint(&name, "g32 [{d}, {d}] {s}: gemv ({d} rows) == prefill", .{ n, k, kind, rows }), try r.back(og, rows * n * elem), pf_bytes[0 .. rows * n * elem]);
                // 2. decodeG32 (with split-K when eligible) must be byte-equal to prefill/gemv
                const os = try r.zeros(rows * n * elem);
                try an.decodeG32(r.s, dx, k, q, os, rows, f32_out);
                try check.sameBytes(try std.fmt.bufPrint(&name, "g32 [{d}, {d}] {s}: decode/split ({d} rows) == prefill", .{ n, k, kind, rows }), try r.back(os, rows * n * elem), pf_bytes[0 .. rows * n * elem]);
            }
            // 3. matmulG32 at every row count (1, 4, 16, 64, 256, 1024) must be byte-equal to prefill
            const om = try r.zeros(rows * n * elem);
            try an.matmulG32(r.s, dx, k, q, om, rows, f32_out);
            try check.sameBytes(try std.fmt.bufPrint(&name, "g32 [{d}, {d}] {s}: matmulG32 ({d} rows) == prefill", .{ n, k, kind, rows }), try r.back(om, rows * n * elem), pf_bytes[0 .. rows * n * elem]);
        }
    }
    return r.worst;
}

pub fn run(gpu: Gpu) !void {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var prng = std.Random.DefaultPrng.init(17);
    var r: Rig = .{ .gpu = gpu, .a = arena.allocator(), .s = s, .rng = prng.random() };
    defer {
        for (r.bufs.items) |*b| b.free();
        r.bufs.deinit(gpu.gpa);
    }
    const kk = cuda.kernels;
    const images = [_][]const u8{ kk.qmm_group, kk.qmm_prefill, kk.lane_gemv, kk.affine4_pack, kk.affine8, kk.affine_prefill };
    var mods: [images.len]cuda.Module = undefined;
    var loaded: usize = 0;
    defer for (mods[0..loaded]) |*md| md.unload();
    for (images, &mods) |img, *md| {
        md.* = try cuda.Module.load(gpu.d, img);
        loaded += 1;
    }
    const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
    var a4 = try qlinear.Affine4Kernels.resolve(gpu.d, mods[0], mods[1], mods[2], mods[3], sms, false);
    defer a4.deinit();
    var an = try qlinear.AffineNKernels.resolveWithSplitAndRawHead(gpu.d, mods[4], mods[5], mods[3], sms, false, true);
    defer an.deinit();
    const k_: Kernels = .{ .a4 = &a4, .an = &an };
    // shapes: one K slice and several (split-K), rows short of a tile, a 64-row tile past the 128 padding
    const shapes = [_][2]usize{ .{ 320, 2560 }, .{ 2560, 512 }, .{ 200, 1024 }, .{ 48, 2048 } };
    var cases: usize = 0;
    for ([_]u8{ 2, 3, 4, 5, 6, 8 }) |bits| for (shapes) |nk| {
        try width(&r, k_, nk[0], nk[1], bits);
        cases += 1;
    };
    // Group-32 8-bit Flash Next shapes across M = 1, 4, 16, 48, 64, 256, 1024 (including lm_head 248320 x 2560)
    const g32_rows = [_]usize{ 1, 4, 16, 48, 64, 256, 1024 };
    const g32_shapes = [_][2]usize{
        .{ 324, 10240 }, // hc.down (sk=8, non-multiple of 64)
        .{ 320, 10240 }, // mixer.down (sk=8)
        .{ 10240, 320 }, // hc.up (sk=1)
        .{ 640, 2560 }, // shared.gate / shared.up (sk=8)
        .{ 2560, 640 }, // shared.down (sk=2)
        .{ 2560, 2560 }, // ple.val / mtp.fc_e / mtp.fc_h (sk=4)
        .{ 2560, 6144 }, // out_proj / o_proj (sk=4)
    };
    var g32_worst: f64 = 0;
    for (g32_shapes) |nk| {
        g32_worst = @max(g32_worst, try checkGroup32(gpu, &an, nk[0], nk[1], &g32_rows, 4));
        cases += 1;
    }
    // lm_head shape (248320 x 2560): M = 1, 4, 16, 64
    const head_rows = [_]usize{ 1, 4, 16, 64 };
    g32_worst = @max(g32_worst, try checkGroup32(gpu, &an, 248320, 2560, &head_rows, 1));
    cases += 1;
    check.pass("affine8: {d} cases over 2, 3, 4, 5, 6, 8 bits (g64) and 8-bit g32 Flash Next shapes: within {d:.3} (g64) / {d:.3} (g32) of reference, gemv/split/prefill byte-equal across all M", .{ cases, r.worst, g32_worst });
}
