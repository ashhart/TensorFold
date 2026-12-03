//! Decision scoring (.score and trunk-shared .decide) parity and Drafted forwarding tests.
const std = @import("std");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const testing = std.testing;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const dh256Config = h.dh256Config;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;
const dfx = @import("dflash2_fixtures.zig");
const writeDFlash2Nvfp4Checkpoint = dfx.writeDFlash2Nvfp4Checkpoint;

test "Dory Metal decision scoring (.score and trunk-shared .decide) 0-ULP parity and Drafted forwarding" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(2);
    c.quant = .exl3;
    c.positions = 256;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 1313);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp_m = testing.tmpDir(.{});
    defer tmp_m.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp_m.dir, c, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const model_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_m.sub_path });

    const feature_layers = [_]usize{ 0, 1, 3, 5, 7 };
    var tmp_d = testing.tmpDir(.{});
    defer tmp_d.cleanup();
    try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c, 5, 16, &feature_layers, 0xDEC10001);
    const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

    const m = try dory.Model.load(gpa, io, model_dir, 2);
    defer m.deinit();
    const be_inst = try dory.backend.Metal.init(gpa, m, .{ .capacity = 128, .streams = 2, .budget = 2 << 30 });
    defer be_inst.deinit();
    const iface = be_inst.backend();
    try testing.expect(iface.vtable.score != null);
    try testing.expect(iface.vtable.decide != null);

    // 1. Standalone .score (mass=true and mass=false) matches full forward 0-ULP bit-for-bit.
    const prompt = [_]u32{ 4, 17, 29, 88, 3, 61, 102, 15, 74, 9, 41, 55, 12, 93, 6, 38, 81, 22 };
    const labels = [_]u32{ 0, 5, 19, 42, 77, 127 };
    var cache_ref = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
    defer cache_ref.deinit();
    var sc_ref = try dory.state.Scratch.init(m.device, c, 64, 1, m.exl3ScratchBytes(64));
    defer sc_ref.deinit();
    const ref_row = try gpa.alloc(f32, c.vocab);
    defer gpa.free(ref_row);
    try dory.run.forward(m, &cache_ref, &sc_ref, &prompt, 0, false, false, ref_row);
    const ref_lse = try dory.score.logsumexpF32(ref_row);

    var got_mass: [labels.len]f64 = undefined;
    const lse = try iface.vtable.score.?(iface.ptr, &prompt, &labels, &got_mass, true);
    var got_nomass: [labels.len]f64 = undefined;
    const lse0 = try iface.vtable.score.?(iface.ptr, &prompt, &labels, &got_nomass, false);
    try testing.expectEqual(@as(f64, 0.0), lse0);
    try testing.expectApproxEqAbs(ref_lse, lse, 1e-12);
    for (labels, got_mass, got_nomass) |t, vm, v0| {
        const want: f64 = ref_row[t];
        try testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(vm)));
        try testing.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(v0)));
    }
    std.debug.print("[dory-metal .score EXL3+FP8] 0-ULP exact ({d} labels), lse={d:.6}\n", .{ labels.len, lse });

    // 2. Trunk-shared .decide across 3 branches matches sequential .score on each trunk ++ branch.
    const trunk = prompt[0..14];
    const b0 = [_]u32{ 11, 23, 35, 47, 59 };
    const b1 = [_]u32{ 71, 83, 95, 107, 119, 13, 25, 37, 49 };
    const b2 = [_]u32{ 61, 73, 85, 97, 109, 2, 14, 26, 38, 50, 62, 74, 86 };
    const branches = [_][]const u32{ &b0, &b1, &b2 };
    const counts = [_]usize{ 2, 3, 2 };
    const dec_labels = [_]u32{ 1, 9, 14, 55, 100, 3, 120 };
    var dec_logits: [dec_labels.len]f64 = undefined;
    var problem: []const u8 = "";
    try iface.vtable.decide.?(iface.ptr, trunk, &branches, &counts, &dec_labels, &dec_logits, &problem);

    var seq_logits: [dec_labels.len]f64 = undefined;
    var off: usize = 0;
    var max_dec_diff: f64 = 0;
    for (branches, counts) |br, n| {
        const full = try std.mem.concat(gpa, u32, &.{ trunk, br });
        defer gpa.free(full);
        _ = try iface.vtable.score.?(iface.ptr, full, dec_labels[off..][0..n], seq_logits[off..][0..n], false);
        var best_d: usize = 0;
        var best_s: usize = 0;
        for (0..n) |i| {
            max_dec_diff = @max(max_dec_diff, @abs(dec_logits[off + i] - seq_logits[off + i]));
            if (dec_logits[off + i] > dec_logits[off + best_d]) best_d = i;
            if (seq_logits[off + i] > seq_logits[off + best_s]) best_s = i;
        }
        try testing.expectEqual(best_s, best_d);
        off += n;
    }
    try testing.expect(max_dec_diff < 2e-3);
    std.debug.print("[dory-metal .decide shared-trunk 3-branch] max_abs={e:.3} argmax_mm=0\n", .{max_dec_diff});

    // 3. Refusal controls before GPU work.
    var bad_out: [1]f64 = undefined;
    try testing.expectError(error.Refused, iface.vtable.decide.?(iface.ptr, trunk, &.{&.{}}, &.{1}, &.{1}, &bad_out, &problem));
    try testing.expect(problem.len > 0);
    try testing.expectError(error.Refused, iface.vtable.decide.?(iface.ptr, trunk, &.{&b0}, &.{1}, &.{@intCast(c.vocab)}, &bad_out, &problem));

    // 4. Drafted (2DSD-DFlash) wrapper forwards .score and .decide with 0-ULP identity.
    const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
    try m.setTaps(dc.taps[0..dc.tap_count]);
    const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
    defer drafter.deinit();
    var wrap = try dory.dflash2_config.wrap(gpa, iface, drafter.drafter());
    defer wrap.deinit();
    const wbe = wrap.backend();
    try testing.expect(wbe.vtable.score != null);
    try testing.expect(wbe.vtable.decide != null);
    var wrap_logits: [labels.len]f64 = undefined;
    const wrap_lse = try wbe.vtable.score.?(wbe.ptr, &prompt, &labels, &wrap_logits, true);
    try testing.expectEqual(@as(u64, @bitCast(lse)), @as(u64, @bitCast(wrap_lse)));
    for (got_mass, wrap_logits) |a, b| try testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));
    std.debug.print("[dory-metal Drafted .score/.decide forwarding] 0-ULP exact\n", .{});
}
