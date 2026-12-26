//! Times one GGUF CPU token at chosen context lengths over filled caches, and hashes the logits it writes.
const std = @import("std");
const fwd = @import("gguf_forward.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 4) return error.ExpectedModelRepetitionsAndContexts;
    const reps = try std.fmt.parseInt(usize, args[2], 10);
    var problem: []const u8 = "";
    const model = try fwd.Model.open(gpa, init.io, args[1], init.arena.allocator(), &problem);
    defer model.deinit();
    var longest: usize = 0;
    for (args[3..]) |text| longest = @max(longest, try std.fmt.parseInt(usize, text, 10));
    var cache = try fwd.KvCache.init(gpa, model.info(), longest + 1);
    defer cache.deinit();
    var scratch = try fwd.Scratch.init(gpa, model.info(), longest + 1);
    defer scratch.deinit();
    var prng = std.Random.DefaultPrng.init(17);
    for (cache.k) |*v| v.* = prng.random().floatNorm(f32);
    for (cache.v) |*v| v.* = prng.random().floatNorm(f32);
    for (args[3..]) |text| {
        const context = try std.fmt.parseInt(usize, text, 10);
        cache.len = context;
        try fwd.stepToken(model, &cache, &scratch, 100, true);
        const start = std.Io.Clock.awake.now(init.io);
        for (0..reps) |_| {
            cache.len = context;
            try fwd.stepToken(model, &cache, &scratch, 100, true);
        }
        const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds;
        var line: [128]u8 = undefined;
        const text_out = try std.fmt.bufPrint(&line, "{d} {d:.3} {x}\n", .{
            context,
            @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(reps)),
            std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(cache.logits)),
        });
        try std.Io.File.stdout().writeStreamingAll(init.io, text_out);
    }
}
