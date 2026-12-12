//! dense3-k16: dense3 K2=16 against x3seg (its own loads and windows) on the same stored strips, byte for byte.

const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41_kernels");
const check = @import("../check.zig");

const dense = dsv41.dense;
const K2: u32 = 16;

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s ^= r.s << 13;
        r.s ^= r.s >> 7;
        r.s ^= r.s << 17;
        return r.s;
    }
};

fn upload(d: *const cuda.Driver, bytes: []const u8) !cuda.DeviceBuffer {
    return cuda.DeviceBuffer.fromHost(d, bytes);
}

fn download(gpa: std.mem.Allocator, b: cuda.DeviceBuffer) ![]u8 {
    const x = try gpa.alloc(u8, b.len);
    try b.download(0, x);
    return x;
}

fn zeroed(d: *const cuda.Driver, n: usize) !cuda.DeviceBuffer {
    const b = try cuda.DeviceBuffer.alloc(d, @max(n, 4));
    try b.fill8(0, null);
    return b;
}

const Case = struct { k: usize, n: usize, sk: usize };
// one group a warp (final group, no next), several groups, 1-8 k splits, 1-3 column blocks
const cases = [_]Case{ .{ .k = 256, .n = 128, .sk = 4 }, .{ .k = 512, .n = 256, .sk = 1 }, .{ .k = 1024, .n = 128, .sk = 2 }, .{ .k = 2048, .n = 384, .sk = 4 }, .{ .k = 4096, .n = 512, .sk = 8 } };
const rows = [_]usize{ 1, 7, 8, 9, 16, 17, 31, 32, 33, 64, 128 };
const dtypes = [_]dense.DType{ .bf16, .f16, .f32 };

const Bufs = struct { xh: u64, S: u64, L: u64, svh: u64, y: cuda.DeviceBuffer, z: u64, counters: cuda.DeviceBuffer };

fn launch(gpa: std.mem.Allocator, o: dense.Ops, b: Bufs, seg: dense.Seg, m: usize, dt: dense.DType, minb: u32, lanes: bool, T: u64) ![]u8 {
    const segs = [_]dense.Seg{seg};
    const lay = try dense.layout(&segs, m);
    const bufs = [_]dense.SegBufs{.{ .T = T, .svh = b.svh, .y = b.y.ptr, .ld = seg.n }};
    const lt = lay.launches[0];
    const tab = dense.linTable(lay, lt, &segs, &bufs, dt, b.xh, b.z, b.counters.ptr);
    try b.y.fill8(0, null);
    if (lanes) try o.lanesLinear(tab, dt, m, lt, minb, false) else try o.segLinear(tab, dt, m, lt, if (seg.wk == 8) 1 else 3, false);
    try o.s.synchronize();
    return download(gpa, b.y);
}

pub fn run(gpu: check.Gpu, k: *const dsv41.Kernels) !void {
    const gpa = gpu.gpa;
    const d = gpu.d;
    var stream = try cuda.Stream.init(d, false);
    defer stream.deinit();
    const o: dense.Ops = .{ .f = &k.dense, .s = stream };
    var rng: Rng = .{ .s = 0x16d3_5eed };
    var launches: usize = 0;
    var controls: usize = 0;
    for (cases) |c| {
        const words = (c.k / 16) * (c.n / 16) * 4 * K2;
        const host = try gpa.alloc(u32, words);
        defer gpa.free(host);
        for (host) |*w| w.* = @truncate(rng.next());
        const xs = try gpa.alloc(f16, 128 * c.k);
        defer gpa.free(xs);
        for (xs) |*v| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(rng.next() % 2001)) - 1000)) / 1000.0);
        const sv = try gpa.alloc(f16, c.n);
        defer gpa.free(sv);
        for (sv) |*v| v.* = @floatCast(0.01 + @as(f32, @floatFromInt(rng.next() % 1000)) / 50000.0);
        var S = try upload(d, std.mem.sliceAsBytes(host));
        defer S.free();
        var L = try zeroed(d, 4 * words);
        defer L.free();
        var back = try zeroed(d, 4 * words);
        defer back.free();
        try o.relayout(S.ptr, L.ptr, words, K2, c.k, true);
        try o.relayout(L.ptr, back.ptr, words, K2, c.k, false);
        try stream.synchronize();
        const rt = try download(gpa, back);
        defer gpa.free(rt);
        try check.sameBytes("dense3 K2=16 to_lanes then to_strips", rt, std.mem.sliceAsBytes(host));
        // stored-byte decode: lanes_unpack (pair_frags) against linear.cu's strips unpack, fp16 W bytes
        const st = dense.strides(c.k, K2);
        var w_lanes = try zeroed(d, 2 * c.k * c.n);
        defer w_lanes.free();
        var w_strips = try zeroed(d, 2 * c.k * c.n);
        defer w_strips.free();
        try o.lanesUnpack(L.ptr, w_lanes.ptr, c.k, c.n, st[0], st[1], K2);
        try o.unpack(S.ptr, w_strips.ptr, c.k, c.n, st[0], st[1], K2);
        try stream.synchronize();
        const wl = try download(gpa, w_lanes);
        defer gpa.free(wl);
        const ws = try download(gpa, w_strips);
        defer gpa.free(ws);
        try check.sameBytes("dense3 K2=16 lanes_unpack against strips unpack", wl, ws);
        // planted words: lanes 0 and 1 swap chunk 0 of group 0 (prefix source), chunks 1 and 2 swap (chunk order)
        const bad_prefix = try gpa.alloc(u32, words);
        defer gpa.free(bad_prefix);
        const bad_chunk = try gpa.alloc(u32, words);
        defer gpa.free(bad_chunk);
        const lw = try download(gpa, L);
        defer gpa.free(lw);
        @memcpy(std.mem.sliceAsBytes(bad_prefix), lw);
        @memcpy(std.mem.sliceAsBytes(bad_chunk), lw);
        std.mem.swap([4]u32, bad_prefix[0..4], bad_prefix[4..8]);
        std.mem.swap([128]u32, bad_chunk[128..256], bad_chunk[256..384]);
        var P = try upload(d, std.mem.sliceAsBytes(bad_prefix));
        defer P.free();
        var C = try upload(d, std.mem.sliceAsBytes(bad_chunk));
        defer C.free();
        var xh = try upload(d, std.mem.sliceAsBytes(xs));
        defer xh.free();
        var svh = try upload(d, std.mem.sliceAsBytes(sv));
        defer svh.free();
        var y = try zeroed(d, 128 * c.n * 4);
        defer y.free();
        var z = try zeroed(d, c.sk * 128 * c.n * 4);
        defer z.free();
        var counters = try zeroed(d, 8 * (c.n / 128) * 4);
        defer counters.free();
        const b: Bufs = .{ .xh = xh.ptr, .S = S.ptr, .L = L.ptr, .svh = svh.ptr, .y = y, .z = z.ptr, .counters = counters };
        for (dense.lanes_cfgs) |cfg| {
            const wk: usize = cfg[0];
            if ((c.k / 16) % (c.sk * wk) != 0) continue;
            const seg: dense.Seg = .{ .k = c.k, .n = c.n, .k2 = K2, .sk = c.sk, .wk = wk };
            for (rows) |m| for (dtypes) |dt| {
                var name: [128]u8 = undefined;
                const what = try std.fmt.bufPrint(&name, "dense3 K2=16 K {d} N {d} SK {d} WK {d} MINB {d} M {d} {s}", .{ c.k, c.n, c.sk, wk, cfg[1], m, @tagName(dt) });
                const want = try launch(gpa, o, b, seg, m, dt, cfg[1], false, S.ptr);
                defer gpa.free(want);
                const got = try launch(gpa, o, b, seg, m, dt, cfg[1], true, L.ptr);
                defer gpa.free(got);
                try check.sameBytes(what, got, want);
                const cn = try download(gpa, counters);
                defer gpa.free(cn);
                for (cn) |x| try check.expect(x == 0, "{s}: k-split counters not back at zero", .{what});
                launches += 1;
                if (m != 16 or dt != .bf16) continue;
                for ([_]u64{ P.ptr, C.ptr }, [_][]const u8{ "prefix", "chunk" }) |T, kind| {
                    const bad = try launch(gpa, o, b, seg, m, dt, cfg[1], true, T);
                    defer gpa.free(bad);
                    try check.expect(!std.mem.eql(u8, bad, want), "{s}: planted {s} words left the output unchanged", .{ what, kind });
                    controls += 1;
                }
            };
        }
    }
    check.pass("dense3 K2=16: {d} launches equal to x3seg byte for byte; {d} planted controls differ", .{ launches, controls });
}
