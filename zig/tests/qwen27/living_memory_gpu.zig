//! Metal GPU end-to-end check of Qwen27 Living Weights (--slide): teach, persist, restore, ring sync, untaught parity.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const q = tf.qwen27;
const living = @import("living");
const mem = living.memory;
const q27_mem = @import("qwen27_memory");
const lb = q27_mem.lanes_backend;
const graph = @import("synthetic_graph.zig");
const draft_graph = @import("dflash_graph.zig");

fn logitsOf(a: std.mem.Allocator, r: *q.decode_round.Runner, slot: u32, prompt: []const u32) ![]u16 {
    try r.reset(slot);
    try r.admit(slot, @intCast(prompt.len));
    const sess = q.session.Session{ .runner = r, .slot = slot };
    try sess.prefill(prompt, 32);
    const vocab = r.model.config.vocab;
    return a.dupe(u16, r.model.frame.get(.logits).buffer.slice(u16, vocab));
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const m = try graph.createLayers(arena, 5);
    defer m.deinit();
    const drafter = try draft_graph.create(arena, m);
    defer drafter.deinit();
    var runner = try q.decode_round.Runner.init(gpa, m, 2, 128);
    defer runner.deinit();
    const draft = try lb.Draft.attach(gpa, &runner, .{ .dflash2 = drafter }, false);
    defer draft.deinit();
    const back = try lb.Metal.init(gpa, &runner, draft);
    defer back.deinit();

    const prompt = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31 };
    const untaught_before = try logitsOf(gpa, &runner, 0, &prompt);
    defer gpa.free(untaught_before);

    const dir = try std.fmt.allocPrint(gpa, "/tmp/tf-q27-living-{d}", .{std.c.getpid()});
    defer gpa.free(dir);
    std.Io.Dir.cwd().deleteTree(io, dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, dir);
    defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};

    // 1. Attach Adapter + empty Bank: untaught forward must remain 100% bit-identical.
    const adapter = try q27_mem.Adapter.init(gpa, back);
    defer adapter.deinit(gpa);
    const be = adapter.backend();
    const bank = try mem.Bank.init(gpa, io, dir, be);
    defer bank.deinit();

    const untaught_empty = try logitsOf(gpa, &runner, 0, &prompt);
    defer gpa.free(untaught_empty);
    if (!std.mem.eql(u16, untaught_before, untaught_empty)) return error.UntaughtDriftEmptyBank;

    // 2. Teach a lesson via real Metal GPU extractHiddenFn + compileStateFn, save to disk.
    const prefix_ids = [_]u32{ 1, 2, 3, 4 };
    const suffix_ids = [_]u32{ 5, 6 };
    const cal0 = [_]u32{ 10, 11, 12, 13 };
    const cal1 = [_]u32{ 14, 15, 16, 17 };
    const cal2 = [_]u32{ 18, 19, 20, 21 };
    const cal_ids = [_][]const u32{ &cal0, &cal1, &cal2 };
    try bank.ensureCalibrated(&cal_ids, &prefix_ids, &suffix_ids);
    const body_ids = [_]u32{ 40, 41, 42, 43, 44, 45, 46, 47 };
    const gate_ids = [_]u32{ 40, 41, 42, 43 };
    const pid = try bank.teachChunk(.{
        .parent_id = 1,
        .body_ids = &body_ids,
        .gate_ids = &gate_ids,
        .is_small_fact = true,
        .staged = true,
    });
    if (pid == 0) return error.TeachReturnedZero;
    _ = try bank.publishParent(1);
    const saved_bytes = try bank.save();
    if (saved_bytes == 0) return error.SaveEmpty;

    // 3. Untaught forward after teaching remains bit-identical to pre-slide baseline.
    const untaught_after = try logitsOf(gpa, &runner, 0, &prompt);
    defer gpa.free(untaught_after);
    if (!std.mem.eql(u16, untaught_before, untaught_after)) return error.UntaughtDriftAfterTeach;

    // 4. Reload bank from disk (restart persistence) and build a live GPU snapshot via buildSnapFn.
    const reloaded = try mem.Bank.init(gpa, io, dir, be);
    defer reloaded.deinit();
    if (!try reloaded.loadIfPresent()) return error.ReloadMissing;
    if (reloaded.activeUnitCount() != 1) return error.ReloadUnitCountMismatch;

    var raw = try reloaded.composeRawState(&.{0});
    defer raw.deinit(gpa);
    const snap_handle = try be.buildSnap(be.ctx, &raw, &suffix_ids);
    defer be.dropSnap(be.ctx, snap_handle.saved);
    if (snap_handle.at != raw.len + suffix_ids.len) return error.BadSnapLength;
    // DFlash2 tap ring on the borrowed idle slot must be reset cleanly to 0 after buildSnapFn.
    if (back.ringOf(1)) |ring| if (ring.end.* != 0) return error.DraftRingDesynced;

    // Restore built snapshot into slot 1, run prompt tail, verify finite shifted logits.
    const st_ptr: *q.snapshot.State = @ptrCast(@alignCast(snap_handle.saved));
    try q.snapshot.restoreSlot(gpa, &runner, 1, back.ringOf(1), st_ptr);
    const sess1 = q.session.Session{ .runner = &runner, .slot = 1 };
    try sess1.prefill(&prompt, 32);
    const taught_logits = runner.model.frame.get(.logits).buffer.slice(u16, m.config.vocab);
    var diffs: usize = 0;
    for (taught_logits, untaught_before) |a_w, b_w| {
        if ((a_w & 0x7f80) == 0x7f80) return error.NonfiniteTaughtLogits;
        if (a_w != b_w) diffs += 1;
    }
    if (diffs == 0) return error.MemoryHadNoEffect;

    // 5. Bounds control: oversized extractHidden returns error.PromptTooLong without clobbering slot 0.
    try runner.reset(0);
    try runner.admit(0, @intCast(prompt.len));
    const sess0 = q.session.Session{ .runner = &runner, .slot = 0 };
    try sess0.prefill(&prompt, 32);
    const off_before = runner.offsets[0];
    var big_ids: [140]u32 = @splat(1);
    const dummy_buf = try gpa.alloc(f32, big_ids.len * m.config.hidden);
    defer gpa.free(dummy_buf);
    if (be.extractHidden(be.ctx, &big_ids, 1, 2, dummy_buf, dummy_buf)) |_| {
        return error.ExpectedPromptTooLong;
    } else |err| {
        if (err != error.PromptTooLong) return err;
    }
    if (runner.offsets[0] != off_before) return error.StandingSlotClobbered;

    // 6. Planted arch-mismatch control: bank with altered arch must reject reload.
    var bad_be = be;
    bad_be.arch.num_attn += 1;
    const bad_bank = try mem.Bank.init(gpa, io, dir, bad_be);
    defer bad_bank.deinit();
    if (bad_bank.loadIfPresent()) |_| {
        return error.MissedArchMismatchControl;
    } else |err| {
        if (err != error.LivingWeightsArchMismatch) return err;
    }

    std.debug.print("PASS qwen27 living memory GPU: teach, save/reload, snap restore ({d} shifted logits), DFlash2 ring sync, untaught bit-exact, bounds and planted arch control\n", .{diffs});
}
