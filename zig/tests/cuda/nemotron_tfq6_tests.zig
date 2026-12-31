//! tf-cuda-test nemotron-tfq6 [SHARDS PLAIN]: Mamba and attention matrices in BF16, FP8 and TFQ v6, the engine's way.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Weight = cuda.qlinear.Weight;

/// A 31B hybrid's projections: outputs, inputs, and the layers that run one in a window.
const Shape = struct { name: []const u8, n: u32, k: u32, uses: f64 };
const shapes = [_]Shape{
    .{ .name = "mamba in", .n = 10304, .k = 2688, .uses = 23 },
    .{ .name = "mamba out", .n = 2688, .k = 4096, .uses = 23 },
    .{ .name = "attention qkv", .n = 4608, .k = 2688, .uses = 6 },
    .{ .name = "attention o", .n = 2688, .k = 4096, .uses = 6 },
};
const counts = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 63, 64, 65, 511, 512, 513, 520, 1025 };
const timed = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 512, 4096 };
const sheets = 8; // weights met in turn, so that none stays in a cache
const samples = 11;
const most = 4096;
const block = 64 * 48 * 4; // a 128x128 block's bytes at 6 bits
const guard = 4096;

const Rig = struct {
    gpu: check.Gpu,
    a: std.mem.Allocator,
    s: cuda.Stream,
    lin: cuda.qlinear.Linear,
    bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,

    fn room(r: *Rig, bytes: usize) !cuda.DeviceBuffer {
        try r.bufs.ensureUnusedCapacity(r.a, 1);
        const b = try cuda.DeviceBuffer.alloc(r.gpu.d, bytes);
        r.bufs.appendAssumeCapacity(b);
        return b;
    }
    fn up(r: *Rig, v: anytype) !u64 {
        const b = try r.room(std.mem.sliceAsBytes(v).len);
        try b.upload(0, std.mem.sliceAsBytes(v));
        return b.ptr;
    }
    fn free(r: *Rig) void {
        for (r.bufs.items) |*b| b.free();
        r.bufs.clearRetainingCapacity();
    }
    fn go(r: *Rig, w: Weight, x: u64, out: u64, rows: usize) !void {
        return if (rows > 16) r.lin.prompt(r.s, w, .{ .x = x }, out, rows) else r.lin.decode(r.s, w, .{ .x = x }, out, rows);
    }
};

fn bf(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}
fn fp(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// `sh` in the three formats, `sheets` copies each at addresses of their own; the bytes are random and finite.
fn weights(r: *Rig, rng: std.Random, sh: Shape) ![3][sheets]Weight {
    const np: u32 = @intCast(cuda.modelopt.padded(sh.n));
    const blocks = np / 128 * (sh.k / 128);
    const plain = try r.a.alloc(u8, @as(usize, np) * sh.k * 2);
    rng.bytes(plain);
    for (plain) |*b| b.* &= 0xbf; // finite as bf16 and as e4m3
    const words = try r.a.alloc(u8, blocks * block);
    rng.bytes(words);
    const scales = try r.a.alloc(f16, blocks);
    for (scales) |*v| v.* = @floatCast(0.01 + 0.002 * rng.floatNorm(f32));
    const su = try r.a.alloc(f16, sh.k);
    const sv = try r.a.alloc(f16, np);
    for ([_][]f16{ su, sv }) |vs| for (vs) |*v| {
        v.* = @floatCast((1 + 0.2 * rng.float(f32)) * @as(f32, if (rng.boolean()) 1 else -1));
    };
    var out: [3][sheets]Weight = undefined;
    for (0..sheets) |i| {
        out[0][i] = .{ .bf16 = .{ .mode = .bf16, .codes = try r.up(plain), .scales = 0, .n = sh.n, .k = sh.k, .npad = np } };
        out[1][i] = .{ .fp8 = .{ .mode = .fp8, .codes = try r.up(plain[0 .. plain.len / 2]), .scales = 0, .n = sh.n, .k = sh.k, .npad = np } };
        out[2][i] = .{ .tfq6 = .{ .words = try r.up(words), .scales = try r.up(scales), .su = try r.up(su), .sv = try r.up(sv), .n = np, .k = sh.k, .orig_n = sh.n, .orig_k = sh.k, .rate_x2 = 12, .flags = cuda.tfq3_format.tfq6.flag_a8_hadamard } };
    }
    return out;
}

/// Rows of `w` at every count equal their one-row launches, and nothing is written past them.
fn rowsAlone(r: *Rig, name: []const u8, w: Weight, x: u64, out: cuda.DeviceBuffer) !void {
    const n = w.outputs();
    const top = counts[counts.len - 1];
    try out.fill8(0xff, null); // NaN: an output left unwritten is seen, here and in the reference
    for (0..top) |i| try r.go(w, x + i * w.inputs() * 2, out.ptr + i * n * 2, 1);
    const alone = try r.a.alloc(u8, top * n * 2);
    try r.s.synchronize();
    try out.download(0, alone);
    var live: usize = 0;
    for (std.mem.bytesAsSlice(u16, alone)) |v| {
        try check.expect(std.math.isFinite(fp(v)), "nemotron-tfq6: {s} has a value that is not finite", .{name});
        live += @intFromBool(v & 0x7fff != 0);
    }
    try check.expect(live > alone.len / 4, "nemotron-tfq6: {s} is mostly zeros", .{name});
    const k = r.lin.tfq6.?; // the format's own decode of a row, its inputs in one slice
    try out.fill8(0xff, null);
    for (0..top) |i| {
        try k.launchFwhtA8(r.s, x + i * w.inputs() * 2, w.tfq6.su, k.x_i8.?.ptr, k.x_sc.?.ptr, w.tfq6.k, w.tfq6.orig_k, w.inputs(), 1, false);
        try k.matvecDecodeA8FromQuant(r.s, w.tfq6, k.x_i8.?.ptr, k.x_sc.?.ptr, out.ptr + i * n * 2, n, 1, 1, false);
    }
    const own = try r.a.alloc(u8, top * n * 2);
    try r.s.synchronize();
    try out.download(0, own);
    try check.sameBytes(name, own, alone);
    const got = try r.a.alloc(u8, top * n * 2 + guard);
    for (counts) |m| {
        try out.fill8(0xa5, null);
        try r.go(w, x, out.ptr, m);
        try r.s.synchronize();
        const end = m * n * 2;
        try out.download(0, got[0 .. end + guard]);
        try check.sameBytes(name, got[0..end], alone[0..end]);
        try check.expect(std.mem.allEqual(u8, got[end..][0..guard], 0xa5), "nemotron-tfq6: {s}, {d} rows wrote past their end", .{ name, m });
    }
}

/// Microseconds a launch over cold weights, the median of `samples`; the formats take turns.
fn times(r: *Rig, all: *const [3][sheets]Weight, x: u64, out: u64, rows: usize) ![3]f64 {
    const again: usize = if (rows > 16) 1 else 4;
    var us: [3][samples]f64 = undefined;
    for (0..samples + 1) |i| for (0..3) |j| {
        const f = (i + j) % 3;
        try r.s.synchronize();
        const from = check.now(r.gpu.io);
        for (0..again) |_| for (all[f]) |w| try r.go(w, x, out, rows);
        try r.s.synchronize();
        const took = @as(f64, @floatFromInt(check.now(r.gpu.io) - from)) / 1e3 / @as(f64, @floatFromInt(again * sheets));
        if (i > 0) us[f][i - 1] = took; // the first turn warms up
    };
    return .{ check.median(&us[0]), check.median(&us[1]), check.median(&us[2]) };
}

fn synthetic(r: *Rig) !void {
    var prng = std.Random.DefaultPrng.init(0x656431);
    const rng = prng.random();
    var window: [timed.len][3]f64 = @splat(@splat(0));
    for (shapes) |sh| {
        const xs = try r.a.alloc(u16, most * @as(usize, sh.k));
        for (xs, 0..) |*v, i| v.* = if (i / sh.k == 5) 0 else bf(rng.floatNorm(f32) * std.math.pow(f32, 2, @floatFromInt(i % 11))); // a row of zeros
        const x = try r.up(xs);
        const out = try r.room(most * @as(usize, sh.n) * 2 + guard);
        const all = try weights(r, rng, sh);
        try rowsAlone(r, sh.name, all[2][0], x, out);
        for (timed, &window) |rows, *sum| {
            const us = try times(r, &all, x, out.ptr, rows);
            std.debug.print("RESULT {s} {d} x {d}, {d} rows: BF16 {d:.1} FP8 {d:.1} TFQ6 {d:.1} us\n", .{ sh.name, sh.n, sh.k, rows, us[0], us[1], us[2] });
            for (sum, us) |*v, u| v.* += u * sh.uses / 1e3;
        }
        try r.s.synchronize();
        r.free();
    }
    for (timed, window) |rows, v| std.debug.print("RESULT window {d} rows: BF16 {d:.2} FP8 {d:.2} TFQ6 {d:.2} ms, TFQ6 - BF16 {d:.2}, TFQ6 - FP8 {d:.2}\n", .{ rows, v[0], v[1], v[2], v[2] - v[0], v[2] - v[1] });
    check.pass("nemotron-tfq6: rows of {d} shapes at {d} counts equal their one-row launches", .{ shapes.len, counts.len });
}

/// Every matrix of `shards` against `plain`'s, on 64 random rows; both go the engine's way.
fn against(r: *Rig, shards: []const u8, plain: []const u8) !void {
    const rows = 64;
    var store = try cuda.tfq6.Tfp6Store.loadDir(r.gpu.gpa, r.gpu.io, r.gpu.d, shards);
    defer store.deinit();
    var ck = try core.Checkpoint.openModel(r.gpu.gpa, r.gpu.io, plain);
    defer ck.close();
    var pack = try cuda.modelopt.Packer.load(r.gpu.d);
    defer pack.unload();
    var prng = std.Random.DefaultPrng.init(0x656432);
    const rng = prng.random();
    var worst: f64 = 0;
    var best: f64 = 1;
    var it = store.tensors.iterator();
    while (it.next()) |e| {
        const w = e.value_ptr.*;
        const n = w.effN();
        const k = w.effK();
        const t = try ck.expect(try std.fmt.allocPrint(r.a, "{s}.weight", .{e.key_ptr.*}), .bf16, &.{ n, k });
        const lane = try r.room(cuda.modelopt.padded(n) * k * 2);
        try pack.bf16Lane(r.s, try r.up(t.bytes), lane.ptr, n, k);
        const xs = try r.a.alloc(u16, rows * k);
        for (xs) |*v| v.* = bf(rng.floatNorm(f32));
        const x = try r.up(xs);
        const out = try r.room(rows * n * 2);
        const pair = [2]Weight{ .{ .bf16 = .{ .mode = .bf16, .codes = lane.ptr, .scales = 0, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(cuda.modelopt.padded(n)) } }, .{ .tfq6 = w } };
        var y: [2][]u16 = undefined;
        for (&y, pair) |*v, q| {
            v.* = try r.a.alloc(u16, rows * n);
            try out.fill8(0xff, null); // NaN: an output left unwritten fails the comparison
            try r.go(q, x, out.ptr, rows);
            try r.s.synchronize();
            try out.download(0, std.mem.sliceAsBytes(v.*));
        }
        var off: f64 = 0;
        var size: f64 = 0;
        for (y[0], y[1]) |p, q| {
            const d: f64 = fp(q) - fp(p);
            off += d * d;
            size += @as(f64, fp(p)) * fp(p);
        }
        const apart = @sqrt(off / size);
        worst = @max(worst, apart);
        best = @min(best, apart);
        // 6 bits under 8-bit rows stand far closer than this; a wrong name or order stands near 1
        try check.expect(apart < 0.1, "nemotron-tfq6: {s} stands {d:.4} from the checkpoint's own", .{ e.key_ptr.*, apart });
        r.free();
    }
    try check.expect(store.tensors.count() > 0 and ck.unused() == 0, "nemotron-tfq6: {s} holds {d} matrices, {d} of {s} are not among them", .{ shards, store.tensors.count(), ck.unused(), plain });
    check.pass("nemotron-tfq6: {d} matrices stand {d:.4} to {d:.4} from the checkpoint's own", .{ store.tensors.count(), best, worst });
}

pub fn run(gpu: check.Gpu, dirs: []const []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try cuda.tfq6.Kernels.load(gpu.d);
    defer k.unload();
    try cuda.qlinear.tfq6_project.reserve(&k, 4096, 10368);
    var lane = try cuda.qmmf.Lane.load(gpu.d, @intCast(try gpu.ctx.attribute(.compute_capability_major)));
    defer lane.unload();
    var gemm = try cuda.nvfp4.Prompt.load(gpu.d);
    defer gemm.unload();
    var r: Rig = .{ .gpu = gpu, .a = arena.allocator(), .s = s, .lin = .{ .lane = &lane, .nvfp4_prompt = &gemm, .tfq6 = &k } };
    defer r.free();
    defer s.synchronize() catch {};
    if (dirs.len == 0) return synthetic(&r);
    if (dirs.len != 2) return error.MissingArgument;
    return against(&r, dirs[0], dirs[1]);
}
