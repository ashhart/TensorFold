//! TF_GLM_DSA_COLUMNS: full-K split projections and their gather layout, byte-equal to the whole projection's output.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const check = @import("check.zig");
pub const Gpu = check.Gpu;

const row_counts = [_]usize{ 1, 2, 4, 8, 16, 32, 256 }; // 256: the lane's slices meet in one block, glm_mm takes a prompt block
const Shape = struct { n: usize, k: usize, world: usize, mxfp8: bool = false };
/// GLM-5.3-Flash's [q_a | kv_a] and wq_b over two ranks, full GLM's [q_a | kv_a] over three as both formats store it.
const shapes = [_]Shape{
    .{ .n = 2048, .k = 4096, .world = 2 },
    .{ .n = 4096, .k = 1536, .world = 2 },
    .{ .n = 2624, .k = 6144, .world = 3 },
    .{ .n = 2624, .k = 6144, .world = 3, .mxfp8 = true },
};

fn bf(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn copy(gpu: Gpu, s: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
    try gpu.d.check(gpu.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, s.handle), "cuMemcpyDtoDAsync");
}

const Runner = struct {
    gpu: Gpu,
    s: cuda.Stream,
    mk: *const glm.mm.Kernels,
    lane: *const cuda.qmmf.Lane,
    set: glm.glue.Set,
};

/// Rows [lo, hi) of one seeded weight on the device, as the loader lays them out for their format.
const Held = struct {
    bufs: [2]cuda.DeviceBuffer,
    w: union(enum) { bf16: glm.mm.Tiled, mxfp8: cuda.qmmf.Weight },

    fn init(r: Runner, codes: []const u16, scales: []const u8, sh: Shape, lo: usize, hi: usize) !Held {
        const a = r.gpu.gpa;
        const n = hi - lo;
        const k = sh.k;
        if (!sh.mxfp8) {
            const bytes = std.mem.sliceAsBytes(codes[lo * k .. hi * k]);
            var w = try cuda.DeviceBuffer.fromHost(r.gpu.d, bytes);
            errdefer w.free();
            var t = try cuda.DeviceBuffer.alloc(r.gpu.d, bytes.len);
            errdefer t.free();
            try glm.mm.tile(r.mk, r.s, w.ptr, t.ptr, n, k);
            return .{ .bufs = .{ w, t }, .w = .{ .bf16 = .{ .w = t.ptr, .n = @intCast(n), .k = @intCast(k) } } };
        }
        const e4m3 = try a.alloc(u8, n * k);
        defer a.free(e4m3);
        for (e4m3, codes[lo * k .. hi * k]) |*c, v| { // any code but NaN
            c.* = @truncate(v);
            if (c.* & 0x7f == 0x7f) c.* ^= 1;
        }
        const pc = try a.alloc(u8, cuda.mxfp8.padded(n) * k); // whole 128-row blocks, as the loader's
        defer a.free(pc);
        cuda.mxfp8.packCodes(pc, e4m3, n, k);
        const ps = try a.alloc(u8, cuda.mxfp8.padded(n) * k / 32);
        defer a.free(ps);
        cuda.mxfp8.packScales(ps, scales[lo * k / 32 .. hi * k / 32], n, k);
        var w = try cuda.DeviceBuffer.fromHost(r.gpu.d, pc);
        errdefer w.free();
        var t = try cuda.DeviceBuffer.fromHost(r.gpu.d, ps);
        errdefer t.free();
        return .{ .bufs = .{ w, t }, .w = .{ .mxfp8 = cuda.mxfp8.weight(w.ptr, t.ptr, n, k) } };
    }

    fn deinit(h: *Held) void {
        for (&h.bufs) |*b| b.free();
    }

    fn matmul(h: Held, r: Runner, x: u64, k: usize, out: u64, part: u64, rows: usize) !void {
        switch (h.w) {
            .bf16 => |t| try glm.mm.matmul(r.mk, r.s, x, k, t, out, part, rows, false, false),
            .mxfp8 => |w| try (cuda.qlinear.Linear{ .lane = r.lane }).decode(r.s, .{ .mxfp8 = w }, .{ .x = x, .ldx = k, .part = part }, out, rows),
        }
    }
};

fn runShape(r: Runner, sh: Shape) !void {
    const a = r.gpu.gpa;
    const d = r.gpu.d;
    const n = sh.n;
    const k = sh.k;
    const rows_max = row_counts[row_counts.len - 1];
    const hw = try a.alloc(u16, n * k);
    defer a.free(hw);
    const scales = try a.alloc(u8, n * k / 32);
    defer a.free(scales);
    const hx = try a.alloc(u16, rows_max * k);
    defer a.free(hx);
    var prng = std.Random.DefaultPrng.init(n * 131 + k);
    const rng = prng.random();
    if (sh.mxfp8) rng.bytes(std.mem.sliceAsBytes(hw)) else for (hw) |*v| v.* = bf((rng.float(f32) - 0.5) / 16);
    for (scales) |*v| v.* = 118 + rng.uintLessThan(u8, 5);
    for (hx) |*v| v.* = bf((rng.float(f32) - 0.5) / 16);

    var full = try Held.init(r, hw, scales, sh, 0, n);
    defer full.deinit();
    var locals: [3]Held = undefined;
    var shards: [3]cuda.DeviceBuffer = undefined;
    var held: usize = 0;
    defer for (0..held) |rank| {
        locals[rank].deinit();
        shards[rank].free();
    };
    const sent = (try glm.shard.Share.outputColumns(n, 0, sh.world)).len(); // the widest share's columns
    for (0..sh.world) |rank| {
        const span = try glm.shard.Share.outputColumns(n, rank, sh.world);
        locals[rank] = try Held.init(r, hw, scales, sh, span.lo, span.hi);
        shards[rank] = cuda.DeviceBuffer.alloc(d, rows_max * sent * 2) catch |e| {
            locals[rank].deinit();
            return e;
        };
        held += 1;
    }

    var x = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(hx));
    defer x.free();
    var reference = try cuda.DeviceBuffer.alloc(d, rows_max * n * 2);
    defer reference.free();
    var gathered = try cuda.DeviceBuffer.alloc(d, rows_max * n * 2);
    defer gathered.free();
    var stage = try cuda.DeviceBuffer.alloc(d, rows_max * sent * sh.world * 2);
    defer stage.free();
    var part = try cuda.DeviceBuffer.alloc(d, 8 * rows_max * n * 4); // up to 8 K slices of fp32 sums
    defer part.free();
    const want = try a.alloc(u8, rows_max * n * 2);
    defer a.free(want);
    const got = try a.alloc(u8, rows_max * n * 2);
    defer a.free(got);
    defer r.s.synchronize() catch @panic("GLM DSA column contract retains device work until completion");

    for (row_counts) |rows| {
        try gathered.fill8(0xff, r.s.handle); // a column no rank writes stays NaN
        try full.matmul(r, x.ptr, k, reference.ptr, part.ptr, rows);
        if (rows == 1 and sent * sh.world == n) {
            for (0..sh.world) |rank| try locals[rank].matmul(r, x.ptr, k, gathered.ptr + rank * sent * 2, part.ptr, rows);
        } else {
            for (0..sh.world) |rank| {
                try locals[rank].matmul(r, x.ptr, k, shards[rank].ptr, part.ptr, rows);
                try copy(r.gpu, r.s, stage.ptr + rank * rows * sent * 2, shards[rank].ptr, rows * sent * 2);
            }
            try glm.dsa_block.unpackColumns(r.set, r.s, stage.ptr, gathered.ptr, n, rows, sh.world);
        }
        try r.s.synchronize();
        try reference.download(0, want[0 .. rows * n * 2]);
        try gathered.download(0, got[0 .. rows * n * 2]);
        try check.sameBytes("glm-dsa-columns-contract: whole projection versus full-K shards and gather", want[0 .. rows * n * 2], got[0 .. rows * n * 2]);
    }
    std.debug.print("glm-dsa-columns-contract: {d} x {d} {s} over {d} ranks identical\n", .{ n, k, if (sh.mxfp8) "MXFP8" else "BF16", sh.world });
}

pub fn run(gpu: Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var mm_mod = try cuda.Module.load(gpu.d, cuda.kernels.glm_mm);
    defer mm_mod.unload();
    var ops = try cuda.Module.load(gpu.d, cuda.kernels.glm_ops);
    defer ops.unload();
    var lane = try cuda.qmmf.Lane.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer lane.unload();
    const mk = try glm.mm.Kernels.load(mm_mod);
    const glue: glm.glue.Kernels = undefined;
    const set: glm.glue.Set = .{ .glue = &glue, .copy_rows = try ops.function("tf_glm_copy_rows") };
    const r: Runner = .{ .gpu = gpu, .s = s, .mk = &mk, .lane = &lane, .set = set };
    for (shapes) |sh| try runShape(r, sh);
    check.pass("glm-dsa-columns-contract: Flash proj and qb over 2 ranks, full GLM proj over 3 in BF16 and MXFP8, rows 1/2/4/8/16/32/256, every byte identical", .{});
}
