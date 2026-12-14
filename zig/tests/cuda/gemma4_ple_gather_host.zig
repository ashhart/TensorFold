//! The fused per-layer gather's kernel source and the production rows kernel run as host C++, against the contract.
const std = @import("std");
const draws = @import("ple_gather_draws");
const g = draws.g;
const t = std.testing;

extern fn tf_ple_gather_emu(fused: c_int, f16: c_int, ids: [*]const u32, p: [*]const u16, table: [*]const u16, w: [*]const u16, out: [*]u16, rows: c_int, parts: c_int, first: c_int, stride: c_longlong, vocab: c_uint, scale: f32, token: f32, mix: f32, eps: f32, fault: *c_uint) c_int;

/// One emulated launch over `d`'s buffers into `out`; the fault word it leaves.
fn emulate(fused: bool, l: g.Layout, d: *const draws.Draw, out: []u16, c: g.Scalars) !c_uint {
    var fault: c_uint = 0;
    const rc = tf_ple_gather_emu(@intFromBool(fused), @intFromBool(l.dtype == .f16), d.ids.ptr, d.p.ptr, d.table.ptr, &d.w, out.ptr, @intCast(d.ids.len), @intCast(l.count), @intCast(l.first), @intCast(l.stride), l.vocab, c.scale, c.token, c.mix, c.eps, &fault);
    if (rc != 0) return error.EmulatorRefused;
    return fault;
}

test "fused PLE gather kernels as host C++: the fused source equals the production rows kernel and the contract bit for bit" {
    var prng = std.Random.DefaultPrng.init(8131);
    const a = t.allocator;
    var launches: usize = 0;
    for ([_]g.Variant{ .e2b, .e4b }) |v| for ([_]g.Dtype{ .bf16, .f16 }) |dt| for (draws.slices(v, dt), 0..) |l, si| {
        for (1..17) |rows| {
            // every batch from 1 to 16 on one whole table each; 1, 8 and 16 rows on the other slices
            if (!(si == 0 and (v == .e4b) == (dt == .bf16)) and rows != 1 and rows != 8 and rows != 16) continue;
            var d = try draws.Draw.init(a, prng.random(), l, rows, if (rows % 2 == 0) 1 else 40);
            defer d.deinit(a);
            const c = g.scalars(v);
            try d.run(a, l, c);
            try g.compare(d.want, d.got);
            const unfused = try a.alloc(u16, d.got.len);
            defer a.free(unfused);
            const fused = try a.alloc(u16, d.got.len);
            defer a.free(fused);
            try t.expectEqual(@as(c_uint, 0), try emulate(false, l, &d, unfused, c));
            try t.expectEqual(@as(c_uint, 0), try emulate(true, l, &d, fused, c));
            try g.compare(unfused, fused);
            try g.compare(d.want, unfused);
            launches += 2;
        }
    };
    try t.expectEqual(@as(usize, 2 * (2 * 16 + 14 * 3)), launches);
}

test "fused PLE gather kernels as host C++: NaN and infinities propagate the same bits fused and unfused" {
    var prng = std.Random.DefaultPrng.init(41);
    const a = t.allocator;
    const l = draws.slices(.e2b, .bf16)[1];
    var d = try draws.Draw.init(a, prng.random(), l, 3, 1);
    defer d.deinit(a);
    d.p[5] = 0x7fc0;
    d.p[l.count * g.width] = 0xff80;
    d.table[@intCast(d.ids[2] * l.stride + l.first * g.width + 2)] = 0x7f80;
    const c = g.scalars(.e2b);
    try d.run(a, l, c);
    const fused = try a.alloc(u16, d.got.len);
    defer a.free(fused);
    const unfused = try a.alloc(u16, d.got.len);
    defer a.free(unfused);
    _ = try emulate(true, l, &d, fused, c);
    _ = try emulate(false, l, &d, unfused, c);
    try g.compare(unfused, fused);
    try g.compare(d.want, fused);
}

test "fused PLE gather kernels as host C++: a token id past the table sets the fault word and writes nothing of its row" {
    var prng = std.Random.DefaultPrng.init(3);
    const a = t.allocator;
    const l = draws.slices(.e4b, .f16)[1];
    var d = try draws.Draw.init(a, prng.random(), l, 4, 1);
    defer d.deinit(a);
    d.ids[2] = l.vocab;
    const out = try a.alloc(u16, d.got.len);
    defer a.free(out);
    @memset(out, 0xabcd);
    try t.expectEqual(@as(c_uint, 1), try emulate(true, l, &d, out, g.scalars(.e4b)));
    const span = l.count * g.width;
    for (out[2 * span ..][0..span]) |b| try t.expectEqual(@as(u16, 0xabcd), b);
    for (out[0 .. 2 * span]) |b| try t.expect(b != 0xabcd);
    try t.expectError(error.PleGatherTokenOutOfRange, g.fused(l, d.ids, d.p, d.table, &d.w, d.got, g.scalars(.e4b)));
}

test "fused PLE gather kernel source: two symbols, 64-thread bounds, the production steps' header and no inline assembly" {
    const src = @embedFile("gemma4_ple_gather_cu");
    inline for (.{ "tf_gemma4_ple_gather_bf16(", "tf_gemma4_ple_gather_f16(" }) |sym| {
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, src, "__launch_bounds__(64) " ++ sym));
    }
    try t.expect(std.mem.indexOf(u8, src, "#include \"gemma4_ple.cuh\"") != null);
    for ([_][]const u8{ "asm", "__ldg", "ld.global", "cp.async" }) |op| try t.expect(std.mem.indexOf(u8, src, op) == null);
}
