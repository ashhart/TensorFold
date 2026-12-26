//! Live Metal Q4_K: kernels against the host oracle at 0 ULP, and a Q4_K model's decode equal to its verify pass.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

const t = std.testing;

const Gpu = struct {
    dev: mtl.Device,
    q: mtl.Queue,
    lib: mtl.Library,
    fn init() !Gpu {
        if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
        const dev = mtl.Device.init() catch return error.SkipZigTest;
        errdefer dev.deinit();
        const q = dev.queue4() catch try dev.queue();
        errdefer q.deinit();
        return .{ .dev = dev, .q = q, .lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes) };
    }
    fn deinit(g: Gpu) void {
        g.lib.deinit();
        g.q.deinit();
        g.dev.deinit();
    }
};

test "Q4_K Metal: every kernel variant, row count and stride equals the host oracle at 0 ULP" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var k = try mg.q4k_kernels.Kernels.init(g.dev, g.lib);
    defer k.deinit();
    const rep = try mg.q4k_parity.run(t.allocator, g.dev, g.q, &k);
    if (rep.first) |m| std.debug.print("first Q4_K mismatch: {any}\n", .{m});
    try t.expectEqual(@as(u64, 0), rep.mismatches);
    try t.expectEqual(@as(u64, 0), rep.strays);
    try t.expectEqual(@as(u32, 50), rep.cases);
}

test "Q4_K Metal: a Q4_K model's token-by-token decode equals its five-row verify pass bit for bit" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var base = try mg.kernels.Kernels.init(g.dev, g.lib);
    defer base.deinit();
    var k = try mg.q4k_kernels.Kernels.init(g.dev, g.lib);
    defer k.deinit();
    const r = try mg.q4k_parity.decodeVerify(t.allocator, g.dev, g.q, &base, &k);
    try t.expectEqual(@as(u32, 0), r.nonfinite);
    try t.expectEqual(@as(u32, 0), r.mismatches);
    try t.expectEqual(@as(u32, 5 * 64), r.logits);
}
