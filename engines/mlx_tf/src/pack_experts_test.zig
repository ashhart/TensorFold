//! Host tests for packQkExperts: short stacked-expert sources are refused, valid ones pack as before.
const std = @import("std");
const st = @import("safetensors.zig");
const weights = @import("weights.zig");
const QkMatrix = weights.QkMatrix;
const packQkConcat = weights.packQkConcat;
const packQkExperts = weights.packQkExperts;
const qk_gs = weights.qk_gs;
const qk_nt = weights.qk_nt;

const E = 3;
// Gate/up (n=64, k=128) and down (n=128, k=64), the two shapes every MoE and Nemotron caller uses.
const shapes = [_][2]usize{ .{ 2 * qk_nt, 2 * qk_gs }, .{ 4 * qk_nt, qk_gs } };

fn tensor(bytes: []const u8, dtype: st.DType) st.Tensor {
    return .{ .bytes = bytes, .dtype = dtype, .shape = .{ bytes.len, 1, 0, 0, 0, 0 }, .rank = 2 };
}

fn fill(buf: []u8, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    rng.random().bytes(buf);
}

/// Finite bf16 values (exponent below the all-ones pattern) so the bf16 path quantizes real numbers.
fn fillBf16(buf: []u8, seed: u64) void {
    fill(buf, seed);
    var i: usize = 1;
    while (i < buf.len) : (i += 2) buf[i] &= 0x3f;
}

const Src = struct { w: []u8, s: ?[]u8, b: ?[]u8 };

fn makeSrc(a: std.mem.Allocator, n: usize, k: usize, quant: bool) !Src {
    const rows = E * n;
    if (quant) {
        const w = try a.alloc(u8, rows * k / 2);
        const s = try a.alloc(u8, rows * (k / qk_gs) * 2);
        const b = try a.alloc(u8, rows * (k / qk_gs) * 2);
        fill(w, 1);
        fillBf16(s, 2);
        fillBf16(b, 3);
        return .{ .w = w, .s = s, .b = b };
    }
    const w = try a.alloc(u8, rows * k * 2);
    fillBf16(w, 4);
    return .{ .w = w, .s = null, .b = null };
}

fn freeSrc(a: std.mem.Allocator, src: Src) void {
    a.free(src.w);
    if (src.s) |s| a.free(s);
    if (src.b) |b| a.free(b);
}

fn packAll(dst: []u8, src: Src, w_len: usize, s_len: usize, b_len: usize, n: usize, k: usize, stride: usize) !void {
    const w = tensor(src.w[0..w_len], if (src.s == null) .bf16 else .u32);
    const s: ?st.Tensor = if (src.s) |x| tensor(x[0..s_len], .bf16) else null;
    const b: ?st.Tensor = if (src.b) |x| tensor(x[0..b_len], .bf16) else null;
    try packQkExperts(dst.ptr, w, s, b, E, n, k, stride);
}

test "packQkExperts refuses a stacked-expert source one byte short" {
    const a = std.testing.allocator;
    for ([_]bool{ true, false }) |quant| for (shapes) |nk| {
        const n, const k = nk;
        const stride = std.mem.alignForward(usize, QkMatrix.byteSize(n, k), 64);
        const dst = try a.alloc(u8, E * stride);
        defer a.free(dst);
        const src = try makeSrc(a, n, k, quant);
        defer freeSrc(a, src);
        const wl = src.w.len;
        const sl = if (src.s) |x| x.len else 0;
        const bl = if (src.b) |x| x.len else 0;
        try packAll(dst, src, wl, sl, bl, n, k, stride);
        try std.testing.expectError(error.InvalidCheckpoint, packAll(dst, src, wl - 1, sl, bl, n, k, stride));
        if (quant) {
            try std.testing.expectError(error.InvalidCheckpoint, packAll(dst, src, wl, sl - 1, bl, n, k, stride));
            try std.testing.expectError(error.InvalidCheckpoint, packAll(dst, src, wl, sl, bl - 1, n, k, stride));
            try std.testing.expectError(error.InvalidCheckpoint, packAll(dst, src, wl, sl - 2, bl, n, k, stride));
        } else {
            try std.testing.expectError(error.InvalidCheckpoint, packAll(dst, src, wl - 2, sl, bl, n, k, stride));
        }
    };
}

test "packQkExperts refuses an expert count whose row total wraps" {
    const bytes: [4]u8 = @splat(0);
    const w = tensor(&bytes, .bf16);
    var dst: [64]u8 = @splat(0);
    try std.testing.expectError(error.InvalidCheckpoint, packQkExperts(&dst, w, null, null, std.math.maxInt(usize), 2, qk_gs, 0));
}

// SHA-256 of the packed bytes from main before the check was added, in loop order (quant, then shape).
const main_digests = [_]*const [64]u8{
    "b294526e5e586ec73090aadc17deb17cdf7f478fe21df1854dab8a82d46e38fb",
    "4c746b977aa0e135f685adcb7f6fbc398d8dc7a9e1d07f9cf91b039c910be6d1",
    "933f75a91ee7f41a2b450db626433827a1aeba48d5da04ec2d26b5df16caf631",
    "f6e2fbe927895f7ca57dee9983d51a921df4d4ca174e298066230159960bdd05",
};

test "packQkExperts packs a valid source byte-identically to main and to per-expert packQkConcat" {
    const a = std.testing.allocator;
    var case: usize = 0;
    for ([_]bool{ true, false }) |quant| for (shapes) |nk| {
        const n, const k = nk;
        const stride = std.mem.alignForward(usize, QkMatrix.byteSize(n, k), 64);
        const got = try a.alloc(u8, E * stride);
        defer a.free(got);
        const want = try a.alloc(u8, E * stride);
        defer a.free(want);
        @memset(got, 0xa5);
        @memset(want, 0xa5);
        const src = try makeSrc(a, n, k, quant);
        defer freeSrc(a, src);
        try packAll(got, src, src.w.len, if (src.s) |x| x.len else 0, if (src.b) |x| x.len else 0, n, k, stride);

        const w_row = if (quant) k / 2 else k * 2;
        const sb_row = (k / qk_gs) * 2;
        for (0..E) |e| {
            const w = tensor(src.w[e * n * w_row ..][0 .. n * w_row], if (quant) .u32 else .bf16);
            const s: ?st.Tensor = if (src.s) |x| tensor(x[e * n * sb_row ..][0 .. n * sb_row], .bf16) else null;
            const b: ?st.Tensor = if (src.b) |x| tensor(x[e * n * sb_row ..][0 .. n * sb_row], .bf16) else null;
            try packQkConcat(want.ptr + e * stride, &.{.{ .w = w, .s = s, .b = b, .n = n }}, n, k);
        }
        try std.testing.expectEqualSlices(u8, want, got);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(got, &digest, .{});
        try std.testing.expectEqualStrings(main_digests[case], &std.fmt.bytesToHex(digest, .lower));
        case += 1;
    };
}
