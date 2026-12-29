//! Metal 4.0 / 4.1 shader compilation parity and null-pipeline fallback verification for DeepSeek-V4.1 decode.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");
const ff = @import("fixture_fwd.zig");

const pl = pkg.pipelines;
const fwd = pkg.forward;

test "dsv41 metal 4.0/4.1 compile parity and null-pipeline decode fallback verification" {
    const a = std.testing.allocator;
    var device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits() or mtl.objc.osVersion().major < 26) return error.SkipZigTest;

    var cfg = fixture.config();
    cfg.heads = 16;

    // 1. Explicit Metal 4.0 (macOS 26) and Metal 4.1 (macOS 27+) compilation for csa2_nax, xdec, and route_turbo.
    const sources = @import("kernel_sources");
    const m40: mtl.CompileOptions = .{ .language = mtl.types.languageVersion(4, 0) };
    var np40 = try pl.attn.nax.Pipelines.loadSourceWith(device, sources.dsv41.csa2_nax, m40);
    defer np40.deinit();
    var xd40 = try pl.xdec.Pipelines.loadSourceWith(device, sources.dsv41.xdec, m40);
    defer xd40.deinit();
    const rt_src = try pl.routeTurboSource(a, cfg.experts, cfg.topk);
    defer a.free(rt_src);
    const rt_lib40 = try mtl.Library.fromSource(device, rt_src, m40);
    defer rt_lib40.deinit();
    const rt40 = try mtl.Pipeline.init(device, rt_lib40, "tf_dsv41_route_gate_plan_turbo", false);
    defer rt40.deinit();

    if (mtl.objc.osVersion().major >= 27) {
        const m41: mtl.CompileOptions = .{ .language = mtl.types.languageVersion(4, 1) };
        var np41 = try pl.attn.nax.Pipelines.loadSourceWith(device, sources.dsv41.csa2_nax, m41);
        defer np41.deinit();
        var xd41 = try pl.xdec.Pipelines.loadSourceWith(device, sources.dsv41.xdec, m41);
        defer xd41.deinit();
        const rt_lib41 = try mtl.Library.fromSource(device, rt_src, m41);
        defer rt_lib41.deinit();
        const rt41 = try mtl.Pipeline.init(device, rt_lib41, "tf_dsv41_route_gate_plan_turbo", false);
        defer rt41.deinit();
    }

    // 2. Full decode forward 0-ULP parity when xdec + gate_plan_turbo are null, plus non-NAX Metal 3.2 fallback.
    const rows: usize = 6;
    const look: usize = 3;
    var f_turbo = try ff.Fwd.initWith(a, std.testing.io, cfg, 256, 0x4041);
    defer f_turbo.deinit();
    f_turbo.r.p.deinit();
    f_turbo.r.p = try pl.Pipelines.loadWith(a, f_turbo.r.device, &f_turbo.r.c, .{ .nax_turbo = true });
    if (f_turbo.r.p.lbf11) |*lb| lb.deinit();
    f_turbo.r.p.lbf11 = null;
    try std.testing.expect(f_turbo.r.p.xdec != null and f_turbo.r.p.gate_plan_turbo != null and f_turbo.r.p.attn.decodeNax() != null);

    var f_mid = try ff.Fwd.initWith(a, std.testing.io, cfg, 256, 0x4041);
    defer f_mid.deinit();
    f_mid.r.p.deinit();
    f_mid.r.p = try pl.Pipelines.loadWith(a, f_mid.r.device, &f_mid.r.c, .{ .nax_turbo = true });
    if (f_mid.r.p.lbf11) |*lb| lb.deinit();
    f_mid.r.p.lbf11 = null;
    if (f_mid.r.p.xdec) |*q| q.deinit();
    f_mid.r.p.xdec = null;
    if (f_mid.r.p.gate_plan_turbo) |r| r.deinit();
    f_mid.r.p.gate_plan_turbo = null;
    if (f_mid.r.p.gate_plan_dspark_turbo) |r| r.deinit();
    f_mid.r.p.gate_plan_dspark_turbo = null;

    var f_fb = try ff.Fwd.initWith(a, std.testing.io, cfg, 256, 0x4041);
    defer f_fb.deinit();
    f_fb.r.p.deinit();
    f_fb.r.p = try pl.Pipelines.loadWith(a, f_fb.r.device, &f_fb.r.c, .{ .nax_turbo = false });
    try std.testing.expect(f_fb.r.p.xdec == null and f_fb.r.p.gate_plan_turbo == null and f_fb.r.p.gate_plan_dspark_turbo == null and f_fb.r.p.attn.decodeNax() == null);

    const hist = try ff.ids(a, &f_turbo.r.c, look + rows, 0x7777);
    defer a.free(hist);
    for ([_]*ff.Fwd{ f_turbo, f_mid }) |f| {
        try fwd.prepare(&f.b, &f.r.c, hist[look..], hist[0..look], f.lookup());
        try f.r.s.writeRows(&f.r.c, 8, @intCast(rows));
        const x = f.r.ctx(&f.r.slot, 8, @intCast(rows));
        const pass = fixture.Pass.begin(f.r.queue);
        try fwd.encode(&x, pass.e, f.model(), &f.b);
        try pass.finish();
    }
    const nbytes = rows * cfg.vocab * 4;
    try std.testing.expectEqualSlices(u8, f_turbo.b.bytes(f_turbo.b.logits, nbytes), f_mid.b.bytes(f_mid.b.logits, nbytes));

    try fwd.prepare(&f_fb.b, &f_fb.r.c, hist[look .. look + 1], hist[0..look], f_fb.lookup());
    try f_fb.r.s.writeRows(&f_fb.r.c, 8, 1);
    const x1 = f_fb.r.ctx(&f_fb.r.slot, 8, 1);
    const p1 = fixture.Pass.begin(f_fb.r.queue);
    try fwd.encode(&x1, p1.e, f_fb.model(), &f_fb.b);
    try p1.finish();
    const row0_bytes = cfg.vocab * 4;
    try std.testing.expectEqualSlices(u8, f_turbo.b.bytes(f_turbo.b.logits, row0_bytes), f_fb.b.bytes(f_fb.b.logits, row0_bytes));
}
