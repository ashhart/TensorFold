//! Muse Glimmer's native Metal adapter: refusals, memory fit and prompt cache rules, without a device.
const std = @import("std");
const api = @import("engine_api");
const family = @import("muse_glimmer");
const mg = @import("muse_glimmer_metal.zig");
const GiB: u64 = 1 << 30;

test "muse_glimmer_metal refusal rejects lossy kv8, precision, speed_up, and bad flags" {
    const base = api.Open{ .dir = "d", .model_type = "muse_glimmer" };
    try std.testing.expect(mg.refusal(base) == null);
    var bad = base;
    bad.kv8 = true;
    try std.testing.expect(mg.refusal(bad) != null);
    bad = base;
    bad.precision = .full;
    try std.testing.expect(mg.refusal(bad) != null);
    bad = base;
    bad.speed_up = "fast";
    try std.testing.expect(mg.refusal(bad) != null);
    bad = base;
    bad.tp = 2;
    try std.testing.expect(mg.refusal(bad) != null);
    bad = base;
    bad.lanes = 9;
    bad.lanes_fixed = true;
    try std.testing.expect(mg.refusal(bad) != null);
    try std.testing.expect(std.mem.indexOf(u8, mg.words(null, error.UnsupportedNaxTreeAttn).?, family.nax_attn.env_name) != null);
}

test "muse_glimmer_metal checkMemoryFit rejects buffers over maxBufferLength and working set" {
    var c = family.config.Config{
        .layers = 52,
        .full_count = 13,
        .sliding_count = 39,
        .n_kv = 2,
        .head_dim = 128,
        .sliding_window = 2048,
    };
    c.max_pos = 1_048_576;
    var problem: []const u8 = "";
    try mg.checkMemoryFit(c, 60 * GiB, 1, 1_048_576, 4 * GiB, 192 * GiB, &problem);
    try std.testing.expectError(error.MuseGlimmerMemoryLimit, mg.checkMemoryFit(c, 60 * GiB, 1, 1_048_576, 256 << 20, 192 * GiB, &problem));
    try std.testing.expectError(error.MuseGlimmerMemoryLimit, mg.checkMemoryFit(c, 60 * GiB, 4, 1_048_576, 4 * GiB, 96 * GiB, &problem));

    // EXL3 checkpoints reserve NAX slab/scratch headroom in addition to mapped weights and KV.
    var c_exl3 = c;
    c_exl3.quant = .exl3;
    try mg.checkMemoryFit(c_exl3, 20 * GiB, 1, 32768, 4 * GiB, 32 * GiB, &problem);
    try std.testing.expectError(error.MuseGlimmerMemoryLimit, mg.checkMemoryFit(c_exl3, 20 * GiB, 1, 32768, 4 * GiB, 21 * GiB, &problem));
}

test "muse_glimmer_metal cache wiring enables fork, message starts, edit cache and compressed RAM charging" {
    try std.testing.expect(mg.cache_rules.fork);
    try std.testing.expectEqual(@as(u8, 4), mg.cache_rules.message_starts);
    try std.testing.expectEqual(@as(?bool, true), mg.cache_rules.edit_cache);
    try std.testing.expect(mg.snapshots_vtable.compressed_ram);
    try std.testing.expect(mg.snapshots_vtable.charged != null);
}

test "muse_glimmer_metal cache_rules disable decoded reply keeps and yield warm passes" {
    try std.testing.expectEqual(.waits, mg.cache_rules.warm);
    try std.testing.expect(!mg.cache_rules.allow_decoded_reply);
    try std.testing.expectEqual(@as(u64, 0), mg.warmQuietFor(0));
    try std.testing.expectEqual(@as(u64, 150 * std.time.ns_per_ms), mg.warmQuietFor(2 * GiB));
}
