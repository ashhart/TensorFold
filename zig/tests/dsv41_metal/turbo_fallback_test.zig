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

    // 2. Failed CSA2 NAX compile fallback while turbo stays requested, explicit forced refusal, and 0-ULP parity.
    const broken_nax = "#error planted csa2_nax compile failure\n";
    var p_pre_fb = try pl.Pipelines.loadWith(a, device, &cfg, .{
        .nax_turbo = false,
        .prefill_tensorops = .turbo,
        .csa2_nax_source = broken_nax,
    });
    defer p_pre_fb.deinit();
    try std.testing.expect(p_pre_fb.attn.nax_pipes == null and p_pre_fb.attn.decodeNax() == null);

    const rows: usize = 6;
    const look: usize = 3;
    var f_turbo = try ff.Fwd.initWith(a, std.testing.io, cfg, 256, 0x4041);
    defer f_turbo.deinit();
    try f_turbo.reloadPipelines(.{ .nax_turbo = true });
    if (f_turbo.r.p.lbf11) |*lb| lb.deinit();
    f_turbo.r.p.lbf11 = null;
    try std.testing.expect(f_turbo.r.p.xdec != null and f_turbo.r.p.gate_plan_turbo != null and f_turbo.r.p.attn.decodeNax() != null);

    var f_mid = try ff.Fwd.initWith(a, std.testing.io, cfg, 256, 0x4041);
    defer f_mid.deinit();
    try f_mid.reloadPipelines(.{ .nax_turbo = true });
    if (f_mid.r.p.lbf11) |*lb| lb.deinit();
    f_mid.r.p.lbf11 = null;
    if (f_mid.r.p.xdec) |*q| q.deinit();
    f_mid.r.p.xdec = null;
    if (f_mid.r.p.gate_plan_turbo) |r| r.deinit();
    f_mid.r.p.gate_plan_turbo = null;
    if (f_mid.r.p.gate_plan_dspark_turbo) |r| r.deinit();
    f_mid.r.p.gate_plan_dspark_turbo = null;

    var f_nax_off = try ff.Fwd.initWith(a, std.testing.io, cfg, 256, 0x4041);
    defer f_nax_off.deinit();
    try f_nax_off.reloadPipelines(.{ .nax_turbo = true, .csa2_nax = false });
    if (f_nax_off.r.p.lbf11) |*lb| lb.deinit();
    f_nax_off.r.p.lbf11 = null;
    try std.testing.expect(f_nax_off.r.p.xdec != null and f_nax_off.r.p.gate_plan_turbo != null);
    try std.testing.expect(f_nax_off.r.p.attn.nax_pipes == null and f_nax_off.r.p.attn.decodeNax() == null);

    var f_nax_fail = try ff.Fwd.initWith(a, std.testing.io, cfg, 256, 0x4041);
    defer f_nax_fail.deinit();
    try f_nax_fail.reloadPipelines(.{
        .nax_turbo = true,
        .prefill_tensorops = .turbo,
        .csa2_nax_source = broken_nax,
    });
    if (f_nax_fail.r.p.lbf11) |*lb| lb.deinit();
    f_nax_fail.r.p.lbf11 = null;
    try std.testing.expect(f_nax_fail.r.p.xdec != null and f_nax_fail.r.p.gate_plan_turbo != null);
    try std.testing.expect(f_nax_fail.r.p.attn.nax_pipes == null and f_nax_fail.r.p.attn.decodeNax() == null);

    // Control: explicitly forcing CSA2 NAX refuses broken source and leaves f_nax_fail.r.p intact for use and deinit.
    try std.testing.expectError(error.LibraryLoad, f_nax_fail.reloadPipelines(.{
        .nax_turbo = true,
        .csa2_nax = true,
        .csa2_nax_source = broken_nax,
    }));
    try std.testing.expect(f_nax_fail.r.p.xdec != null and f_nax_fail.r.p.lbf11 == null and f_nax_fail.r.p.attn.nax_pipes == null);

    var f_fb = try ff.Fwd.initWith(a, std.testing.io, cfg, 256, 0x4041);
    defer f_fb.deinit();
    try f_fb.reloadPipelines(.{ .nax_turbo = false });
    try std.testing.expect(f_fb.r.p.xdec == null and f_fb.r.p.gate_plan_turbo == null and f_fb.r.p.gate_plan_dspark_turbo == null and f_fb.r.p.attn.decodeNax() == null);

    const hist = try ff.ids(a, &f_turbo.r.c, look + rows, 0x7777);
    defer a.free(hist);
    for ([_]*ff.Fwd{ f_turbo, f_mid, f_nax_off, f_nax_fail }) |f| {
        try fwd.prepare(&f.b, &f.r.c, hist[look..], hist[0..look], f.lookup());
        try f.r.s.writeRows(&f.r.c, 8, @intCast(rows));
        const x = f.r.ctx(&f.r.slot, 8, @intCast(rows));
        const pass = fixture.Pass.begin(f.r.queue);
        try fwd.encode(&x, pass.e, f.model(), &f.b);
        try pass.finish();
    }
    const nbytes = rows * cfg.vocab * 4;
    try std.testing.expectEqualSlices(u8, f_turbo.b.bytes(f_turbo.b.logits, nbytes), f_mid.b.bytes(f_mid.b.logits, nbytes));
    try std.testing.expectEqualSlices(u8, f_nax_off.b.bytes(f_nax_off.b.logits, nbytes), f_nax_fail.b.bytes(f_nax_fail.b.logits, nbytes));

    try fwd.prepare(&f_fb.b, &f_fb.r.c, hist[look .. look + 1], hist[0..look], f_fb.lookup());
    try f_fb.r.s.writeRows(&f_fb.r.c, 8, 1);
    const x1 = f_fb.r.ctx(&f_fb.r.slot, 8, 1);
    const p1 = fixture.Pass.begin(f_fb.r.queue);
    try fwd.encode(&x1, p1.e, f_fb.model(), &f_fb.b);
    try p1.finish();
    const row0_bytes = cfg.vocab * 4;
    try std.testing.expectEqualSlices(u8, f_turbo.b.bytes(f_turbo.b.logits, row0_bytes), f_fb.b.bytes(f_fb.b.logits, row0_bytes));
    try std.testing.expectEqualSlices(u8, f_nax_fail.b.bytes(f_nax_fail.b.logits, row0_bytes), f_fb.b.bytes(f_fb.b.logits, row0_bytes));

    // Prompt prefill fallback parity after failed CSA2 NAX load while turbo stays requested.
    const phist = try ff.ids(a, &f_turbo.r.c, 16, 0x7778);
    defer a.free(phist);
    const pr = pkg.prompt;
    const popts: pr.Opts = .{ .chunk = 16, .head_rows = 16, .taps_rows = 16 };
    var p_off = try pr.Prompt.init(f_nax_off.r.device, &f_nax_off.r.c, popts, 256);
    defer p_off.deinit();
    var s_off = try pkg.kv.Slot.init(a, f_nax_off.r.device, &f_nax_off.r.c, 256);
    defer s_off.deinit();
    var t_off = try pr.Tail.init(f_nax_off.r.device, &f_nax_off.r.c, try pr.tailRows(&f_nax_off.r.c, popts));
    defer t_off.deinit();
    try p_off.run(.{ .c = &f_nax_off.r.c, .p = &f_nax_off.r.p, .tables = &f_nax_off.r.tables, .model = f_nax_off.model(), .lookup = f_nax_off.lookup(), .queue = f_nax_off.r.queue }, &s_off, &t_off, phist);

    var p_fail = try pr.Prompt.init(f_nax_fail.r.device, &f_nax_fail.r.c, popts, 256);
    defer p_fail.deinit();
    var s_fail = try pkg.kv.Slot.init(a, f_nax_fail.r.device, &f_nax_fail.r.c, 256);
    defer s_fail.deinit();
    var t_fail = try pr.Tail.init(f_nax_fail.r.device, &f_nax_fail.r.c, try pr.tailRows(&f_nax_fail.r.c, popts));
    defer t_fail.deinit();
    try p_fail.run(.{ .c = &f_nax_fail.r.c, .p = &f_nax_fail.r.p, .tables = &f_nax_fail.r.tables, .model = f_nax_fail.model(), .lookup = f_nax_fail.lookup(), .queue = f_nax_fail.r.queue }, &s_fail, &t_fail, phist);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(p_off.logits(&f_nax_off.r.c)), std.mem.sliceAsBytes(p_fail.logits(&f_nax_fail.r.c)));
}
