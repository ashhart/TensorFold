//! `pack12-bits [slice ...]`: TF_DSV41_PACK12's kernels against the BF16 ones: every output byte, and the times.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");

const p12 = dsv41.pack12;
const rg = dsv41.ops.rg;
const mhc = dsv41.ops.mhc;
const D = rg.D;
const R = 16;
const repeats = 25;
const coef_bytes = R * 24 * 4;

const Bench = struct {
    gpu: check.Gpu,
    set: p12.Set,
    f: [2]dsv41.ops.Functions, // the launches as they are, and with the twins
    s: cuda.Stream,
    e: [2]cuda.Event,
    in: cuda.DeviceBuffer, // streams, partials of two ranks, coefficients, the small weights
    out: cuda.DeviceBuffer, // everything the launches write
    sweep: cuda.DeviceBuffer, // more than any L2: what was in it is gone
    bad: cuda.DeviceBuffer,

    fn ops(b: *const Bench, which: usize) dsv41.ops.Ops {
        return .{ .f = &b.f[which], .s = b.s };
    }

    /// The twin of `w` on the device, read back there; one bit turned over must show.
    fn add(b: *Bench, w: cuda.DeviceBuffer, packed_: []const u8, lines: u8) !cuda.DeviceBuffer {
        var buf = try cuda.DeviceBuffer.fromHost(b.gpu.d, packed_);
        errdefer buf.free();
        const t: p12.Twin = .{ .at = buf.ptr, .bytes = packed_.len, .plain = w.len, .lines = lines };
        var lost: [2]i32 = undefined;
        for (&lost, 0..) |*n, turned| {
            const at = packed_.len / 2;
            try buf.upload(at, &.{packed_[at] ^ @as(u8, @intCast(turned))});
            try b.bad.fill8(0, null);
            try b.set.f.check(b.s, w.ptr, t, b.bad.ptr);
            try b.s.synchronize();
            try b.bad.download(0, std.mem.asBytes(n));
            try buf.upload(at, packed_[at..][0..1]);
        }
        try check.expect(lost[0] == 0 and lost[1] > 0, "pack12: {d} values differ from BF16, {d} with a bit turned over", .{ lost[0], lost[1] });
        b.set.twins.clearRetainingCapacity();
        try b.set.twins.put(b.gpu.gpa, w.ptr, t);
        return buf;
    }

    /// `go` on both kernels: the same bytes out, then both medians in us with `w`'s bytes out of the L2 and in it.
    fn compare(b: *Bench, name: []const u8, rows: usize, timed: bool, ctx: anytype, comptime go: anytype) !void {
        var got: [2][]u8 = undefined;
        for (&got, 0..) |*g, which| {
            try b.out.fill8(0, b.s.handle);
            try go(ctx, b.ops(which), rows);
            try b.s.synchronize();
            g.* = try check.download(b.gpu, b.out);
        }
        defer for (got) |g| b.gpu.gpa.free(g);
        try check.sameBytes(name, got[1], got[0]);
        if (!timed) return;
        var us: [2][2][repeats]f64 = undefined;
        for (0..repeats) |i| for (0..2) |which| {
            try b.sweep.fill8(@truncate(i), b.s.handle);
            for (&us) |*warm| {
                try b.e[0].record(b.s);
                try go(ctx, b.ops(which), rows);
                try b.e[1].record(b.s);
                try b.e[1].synchronize();
                warm[which][i] = 1e3 * try cuda.Event.elapsedMs(b.e[0], b.e[1]);
            }
        };
        std.debug.print("RESULT {s}, {d} rows: out of the L2 {d:.2} us in BF16, {d:.2} in 12 bits; again at once {d:.2}, {d:.2}\n", .{ name, rows, check.median(&us[0][0]), check.median(&us[0][1]), check.median(&us[1][0]), check.median(&us[1][1]) });
    }
};

const Gate = struct {
    b: *const Bench,
    w: u64,
    E: usize,

    /// The round's fused launch: selection, prune, kit weights, groups.
    fn go(g: Gate, o: dsv41.ops.Ops, rows: usize) !void {
        // Both launches must use a BF16 row tile available on this branch.
        const rt = for (rg.rts) |t| {
            if (t >= rows) break t;
        } else unreachable;
        const at = g.b.out.ptr;
        const k: c_int = if (g.E == 384) 6 else 3;
        const slots: usize = @intCast(k + 1);
        const pairs = 4 * rows * slots;
        try o.route(.{
            .x = g.b.in.ptr,
            .xs = D,
            .w = g.w,
            .bias = g.b.in.ptr + g.b.in.len - 4 * 512,
            .pick = at + 4096,
            .wts = at + 4096 + pairs,
            .lg = at + 65536,
            .cnt = at,
            .R = @intCast(rows),
            .E = @intCast(g.E),
            .K = k,
            .slots = @intCast(slots),
            .select = 1,
            .scale = 1.5,
            .kit = 1,
            .gid = at + 4096 + 2 * pairs,
            .gcnt = at + 2048,
            .gmem = at + 4096 + 3 * pairs,
            .GE = @intCast(g.E + 1),
            .maxm = @intCast(rows),
            .group = 1,
            .prune = .{ .topp = 0.9, .scale = 1.5, .min_k = 2, .drop = @intCast(g.E + 1), .on = 1 },
        }, rt, 2, 0, R * g.E, 128);
    }
};

const Site = struct {
    b: *const Bench,
    w: u64,
    mode: u32,

    /// A deferred boundary and the coefficients behind it, as R1 issues them.
    fn go(s: Site, o: dsv41.ops.Ops, rows: usize) !void {
        const in = s.b.in.ptr;
        const at = s.b.out.ptr;
        const coef = in + 6 * R * D * 2 * 2;
        const post = s.mode == 0;
        const a: mhc.Args = .{
            .x = in,
            .xs = 4 * D,
            .xout = if (post) at + (1 << 20) else 0,
            .g = if (post) in + R * 4 * D * 2 else 0,
            .gr = @intCast(rows * D),
            .world = 2,
            .gbf16 = 1,
            .post = coef,
            .comb = coef + rows * 4 * 4,
            .pre = coef + rows * 20 * 4,
            .@"fn" = s.w,
            .base = coef + coef_bytes,
            .scale = coef + coef_bytes + 24 * 4,
            .part = at + (4 << 20),
            .c = at + (3 << 20),
            .nw = coef + 2 * coef_bytes,
            .out = at + (3 << 20) + R * D * 2,
            .opre = at + 4096,
            .opost = at + 4096 + rows * 4 * 4,
            .ocomb = at + 4096 + rows * 8 * 4,
            .cnt = at,
            .R = @intCast(rows),
            .eps = 1e-20,
            .hc_eps = 1e-6,
            .post_alpha = 2.0,
            .iters = 20,
            .spin = 8000,
            .@"defer" = 1,
        };
        try o.mhcBoundary(a, s.mode, false);
        try o.mhcCoef(a);
    }
};

/// fp32 to BF16, half to even.
fn bf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u + 0x7fff + (u >> 16 & 1)) >> 16);
}

fn gate(b: *Bench, name: []const u8, w: []const u16) !void {
    const gpa = b.gpu.gpa;
    var plain = try cuda.DeviceBuffer.fromHost(b.gpu.d, std.mem.sliceAsBytes(w));
    defer plain.free();
    const p = try p12.gate.pack(gpa, w) orelse return check.expect(false, "pack12: {s} would stay in BF16", .{name});
    defer gpa.free(p.bytes);
    var twin = try b.add(plain, p.bytes, 0);
    defer twin.free();
    for (1..R + 1) |rows| try b.compare(name, rows, rows <= 6 or rows == R, Gate{ .b = b, .w = plain.ptr, .E = w.len / D }, Gate.go);
    check.pass("pack12: {s}: {d} of {d} bytes, {d} groups in BF16; logits, picks, weights and groups the same at 1 to 16 rows", .{ name, p.bytes.len, 2 * w.len, p.kept });
}

fn mixer(b: *Bench, name: []const u8, w: []const u16) !void {
    const gpa = b.gpu.gpa;
    var plain = try cuda.DeviceBuffer.fromHost(b.gpu.d, std.mem.sliceAsBytes(w));
    defer plain.free();
    const p = try p12.mixer.pack(gpa, w) orelse return check.expect(false, "pack12: {s} would stay in BF16", .{name});
    defer gpa.free(p.bytes);
    var twin = try b.add(plain, p.bytes, p.lines);
    defer twin.free();
    for (0..3) |mode| for (1..R + 1) |rows| try b.compare(name, rows, mode == 0 and rows <= 6, Site{ .b = b, .w = plain.ptr, .mode = @intCast(mode) }, Site.go);
    check.pass("pack12: {s}: {d} of {d} bytes, {d} values beside the codes; streams, partials, coefficients and inputs the same at 1 to 16 rows of every mode", .{ name, p.bytes.len, 2 * w.len, p.odd });
}

/// Made-up weights; and `files`: gates in fp16 [384, 5120], mixers in fp32 [24, 20480], as the checkpoint stores them.
pub fn run(gpu: check.Gpu, k: *const dsv41.Kernels, files: []const [:0]const u8) !void {
    const d = gpu.d;
    const gpa = gpu.gpa;
    var b: Bench = .{
        .gpu = gpu,
        .set = .{ .f = try k.pack12Functions() },
        .f = .{ k.ops, k.ops },
        .s = try cuda.Stream.init(d, false),
        .e = .{ try cuda.Event.init(d, true), try cuda.Event.init(d, true) },
        .in = try cuda.DeviceBuffer.alloc(d, 4 << 20),
        .out = try cuda.DeviceBuffer.alloc(d, 6 << 20),
        .sweep = try cuda.DeviceBuffer.alloc(d, 128 << 20),
        .bad = try cuda.DeviceBuffer.alloc(d, 256),
    };
    defer {
        b.set.twins.deinit(gpa);
        for (&b.e) |*e| e.deinit();
        for ([_]*cuda.DeviceBuffer{ &b.in, &b.out, &b.sweep, &b.bad }) |x| x.free();
        b.s.deinit();
    }
    b.f[0].pack12 = null;
    b.f[1].pack12 = &b.set;
    var prng = std.Random.DefaultPrng.init(0x7412);
    const r = prng.random();
    { // streams and partials in BF16, then coefficients, norms and biases in fp32
        const in = try gpa.alloc(u16, b.in.len / 2);
        defer gpa.free(in);
        for (in) |*v| v.* = bf16(@floatCast(r.floatNorm(f64)));
        const small = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(in[6 * R * D * 2 ..]));
        for (small) |*v| v.* = r.float(f32) * 0.25;
        try b.in.upload(0, std.mem.sliceAsBytes(in));
    }
    const w = try gpa.alloc(u16, p12.mixer.kinds * p12.mixer.columns + 384 * D);
    defer gpa.free(w);
    for ([_]usize{ 384, 128 }) |E| {
        const g = w[0 .. E * D];
        for (g) |*v| v.* = @intCast(@as(u32, @bitCast(@as(f32, @as(f16, @floatCast(r.floatNorm(f64) / 64))))) >> 16);
        @memset(g[0..D], 0);
        @memset(g[D..][0..D], 0x8000);
        for (g[2 * D ..][0..D]) |*v| v.* = r.int(u16) & 0x807f; // subnormal numbers
        for (0..E / 40) |i| g[(40 * i + 3) * D + r.uintLessThan(usize, D)] = 0x2a55; // values no code gives
        try gate(&b, if (E == 384) "a made-up gate" else "a made-up draft gate", g);
    }
    const m = w[0 .. p12.mixer.kinds * p12.mixer.columns];
    for (m) |*v| v.* = bf16(@floatCast(r.floatNorm(f64) / 32));
    for (0..400) |i| m[r.uintLessThan(usize, m.len)] = if (i % 2 == 0) 0 else 0x4481;
    for (0..30) |i| m[(i % 24) * p12.mixer.columns + 128 * 77 + i] = 0x8000;
    try mixer(&b, "a made-up mixer", m);
    for (files) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, gpa, .limited(1 << 24));
        defer gpa.free(bytes);
        const name = std.fs.path.basename(path);
        if (bytes.len == 384 * D * 2) {
            const g = w[0 .. 384 * D];
            for (g, 0..) |*v, i| v.* = bf16(@as(f16, @bitCast(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little))));
            try gate(&b, name, g);
        } else if (bytes.len == m.len * 4) {
            for (m, 0..) |*v, i| v.* = bf16(@bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little)));
            try mixer(&b, name, m);
        } else return check.expect(false, "pack12: {s} is neither a gate nor a mixer", .{path});
    }
}
