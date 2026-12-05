//! tf-moss-image-lora's cache case: past TF_LORA_CACHE_MIB the least recently picked go first; plain stays main's.
const std = @import("std");
const mi = @import("moss_image");

/// One plain step at the loaded size (seeded prompt rows and latents, a prompt then a forward): its velocity.
pub fn plainStep(gpa: std.mem.Allocator, model: *mi.Model) ![]f32 {
    var prng = std.Random.DefaultPrng.init(0x706c61696e);
    const embeds = try gpa.alloc(u16, 16 * mi.config.context);
    defer gpa.free(embeds);
    for (embeds) |*e| e.* = mi.host.bf16(@floatCast(prng.random().floatNorm(f64)));
    var p = try model.prompt(embeds);
    defer p.deinit();
    const latents = try gpa.alloc(f32, model.image * mi.config.channels);
    defer gpa.free(latents);
    for (latents) |*l| l.* = @floatCast(prng.random().floatNorm(f64));
    const velocity = try gpa.alloc(f32, latents.len);
    errdefer gpa.free(velocity);
    _ = try model.forward(&p, latents, 0.5, null, velocity);
    return velocity;
}

/// A cap of `synthetic`'s bytes: more adapters than fit, then a stack past it, then a plain step: count of failures.
pub fn check(gpa: std.mem.Allocator, io: std.Io, model: *mi.Model, dir: []const u8, synthetic: []const u8, plain_before: []const f32) !usize {
    if (model.lora) |b| b.deinit();
    model.lora = null;
    try model.useLoras(io, dir, &.{.{ .name = synthetic, .scale = 1 }});
    const bank = model.lora.?;
    bank.cap = bank.held;
    var bad: usize = 0;
    // the three small adapters fit beside each other; the synthetic one fits only alone
    const turns = [_]struct { []const u8, usize }{ .{ "gate-cancel-f32", 1 }, .{ "gate-cancel-f16", 2 }, .{ "gate-scale-strength", 3 }, .{ synthetic, 1 }, .{ "gate-cancel-f32", 1 } };
    for (turns) |c| {
        try model.useLoras(io, dir, &.{.{ .name = c[0], .scale = 1 }});
        const ok = bank.held <= bank.cap and bank.adapters.count() == c[1];
        std.debug.print("cache, {s}: {d} adapters, {d} of {d} bytes{s}\n", .{ c[0], bank.adapters.count(), bank.held, bank.cap, if (ok) "" else " (WRONG)" });
        if (!ok) bad += 1;
    }
    const r = model.useLoras(io, dir, &.{ .{ .name = synthetic, .scale = 1 }, .{ .name = "gate-cancel-f16", .scale = 1 } });
    const refused = if (r) |_| false else |e| e == error.LoraCacheFull;
    std.debug.print("cache, {s} with gate-cancel-f16 (past the cap together): {s}\n", .{ synthetic, if (refused) "refused (LoraCacheFull)" else "NOT refused" });
    if (!refused or bank.held > bank.cap) bad += 1;
    try model.useLoras(io, dir, &.{});
    const now = try plainStep(gpa, model);
    defer gpa.free(now);
    const same = std.mem.eql(u8, std.mem.sliceAsBytes(plain_before), std.mem.sliceAsBytes(now));
    std.debug.print("cache, plain prompt and forward after them: {s}\n", .{if (same) "the bytes it gave before any LoRA" else "DIFFERS from before any LoRA"});
    if (!same) bad += 1;
    return bad;
}
