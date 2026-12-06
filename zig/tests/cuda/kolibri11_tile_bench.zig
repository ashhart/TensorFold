//! Kolibri 1.1's indexed layer 4 over an N-token prompt: picks a tile at a time vs every row's picks kept, timed.
const std = @import("std");
const cuda = @import("cuda");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const lt = @import("kolibri_layer_tests.zig");
const Gpu = check.Gpu;

const fwd = kolibri1.forward;
const indexed = kolibri1.indexed;
const audit = kolibri1.audit;
const layer = 4; // the first indexed layer: it scores, picks, lists and attends
const reps = 3;

/// CUDA events around layer 4 (its input to after its attention), summed over a prompt's chunks.
const Clock = struct {
    s: cuda.Stream,
    start: cuda.Event,
    end: cuda.Event,
    ms: f64 = 0,

    fn at(ctx: *anyopaque, _: *anyopaque, i: usize, _: usize, p: audit.Point) anyerror!void {
        const k: *Clock = @ptrCast(@alignCast(ctx));
        if (i != layer) return;
        switch (p) {
            .input => try k.start.record(k.s),
            .attn => {
                try k.end.record(k.s);
                try k.end.synchronize();
                k.ms += try k.start.elapsedMs(k.end);
            },
            .out => {},
        }
    }
};

/// One arm: the layer's milliseconds a prompt (median of `reps` after a warm-up) and the picks' buffer bytes.
fn arm(gpu: Gpu, model: []const u8, ids: []const u32, whole: bool) !struct { ms: f64, bytes: usize, logits: u64 } {
    indexed.keep_picks = whole;
    defer indexed.keep_picks = false;
    var rig: lt.Rig = undefined;
    try rig.init(gpu, model, layer + 1, (ids.len + 16 + 1023) / 1024 * 1024, 1, fwd.prompt_rows);
    defer rig.deinit();
    const x = rig.m.ix orelse return error.NoSelection;
    var k: Clock = .{ .s = rig.s, .start = try cuda.Event.init(gpu.d, true), .end = try cuda.Event.init(gpu.d, true) };
    defer k.start.deinit();
    defer k.end.deinit();
    rig.m.tap = .{ .ctx = &k, .at = Clock.at };
    var ms: [reps + 1]f64 = undefined;
    var hash: u64 = 0;
    for (&ms) |*v| {
        k.ms = 0;
        const logits = try rig.prompt(0, ids);
        defer gpu.gpa.free(logits);
        hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(logits));
        v.* = k.ms;
    }
    std.mem.sort(f64, ms[1..], {}, std.sort.asc(f64));
    const rows = if (x.whole[layer]) rig.m.max_rows else @min(rig.m.max_rows, indexed.tile_rows);
    return .{ .ms = ms[1 + reps / 2], .bytes = rows * (x.p.topk + 1) * 4, .logits = hash };
}

/// `kolibri11-tile-bench MODEL IDS N`: layer 4's time over an N-token prompt, both schedules; the picks must not move.
pub fn run(gpu: Gpu, model: []const u8, ids_file: []const u8, n_text: []const u8) !void {
    const ids = try lt.readIds(gpu, ids_file);
    defer gpu.gpa.free(ids);
    const n = try std.fmt.parseInt(usize, n_text, 10);
    if (n > ids.len) return error.ShortIds;
    const whole = try arm(gpu, model, ids[0..n], true);
    const tiled = try arm(gpu, model, ids[0..n], false);
    // picks out and back per prompt row past the capacity: topk writes k + 1 int32, the lists read them
    const past = n -| 2184;
    std.debug.print("RESULT kolibri11 tile-bench n={d}: layer 4 every row's picks {d:.3} ms, a tile's {d:.3} ms; pick buffers {d} vs {d} bytes; picks moved {d} bytes either way\n", .{ n, whole.ms, tiled.ms, whole.bytes, tiled.bytes, 2 * past * 2049 * 4 });
    try check.expect(whole.logits == tiled.logits, "kolibri11 tile-bench n={d}: the last row's logits differ between the schedules", .{n});
    check.pass("kolibri11 tile-bench n={d}: {d:.3} -> {d:.3} ms ({d:.1} %)", .{ n, whole.ms, tiled.ms, 100 * (tiled.ms - whole.ms) / whole.ms });
}
