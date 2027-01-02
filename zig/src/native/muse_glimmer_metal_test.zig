//! Muse Glimmer's native Metal adapter: refusals, memory fit, prompt cache rules, and keepalive wiring.
const std = @import("std");
const api = @import("engine_api");
const family = @import("muse_glimmer");
const mtl = @import("metal");
const metallib_mod = @import("muse_glimmer_metallib");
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

fn writeTinyCheckpoint(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    const config_json =
        \\{
        \\  "model_type": "muse_glimmer_text",
        \\  "num_hidden_layers": 1,
        \\  "hidden_size": 128,
        \\  "intermediate_size": 128,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "vocab_size": 32,
        \\  "max_position_embeddings": 32,
        \\  "sliding_window": 16,
        \\  "layer_types": ["sliding_attention"]
        \\}
    ;
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = config_json });

    const Spec = struct { name: []const u8, shape: []const u32 };
    const specs = [_]Spec{
        .{ .name = "model.embed_tokens.weight", .shape = &.{ 32, 128 } },
        .{ .name = "model.norm.weight", .shape = &.{128} },
        .{ .name = "lm_head.weight", .shape = &.{ 32, 128 } },
        .{ .name = "model.layers.0.input_layernorm.weight", .shape = &.{128} },
        .{ .name = "model.layers.0.self_attn.q_proj.weight", .shape = &.{ 512, 128 } },
        .{ .name = "model.layers.0.self_attn.k_proj.weight", .shape = &.{ 256, 128 } },
        .{ .name = "model.layers.0.self_attn.v_proj.weight", .shape = &.{ 256, 128 } },
        .{ .name = "model.layers.0.self_attn.gate_proj.weight", .shape = &.{ 512, 128 } },
        .{ .name = "model.layers.0.self_attn.o_proj.weight", .shape = &.{ 128, 512 } },
        .{ .name = "model.layers.0.post_attention_layernorm.weight", .shape = &.{128} },
        .{ .name = "model.layers.0.pre_feedforward_layernorm.weight", .shape = &.{128} },
        .{ .name = "model.layers.0.mlp.gate_proj.weight", .shape = &.{ 128, 128 } },
        .{ .name = "model.layers.0.mlp.up_proj.weight", .shape = &.{ 128, 128 } },
        .{ .name = "model.layers.0.mlp.down_proj.weight", .shape = &.{ 128, 128 } },
        .{ .name = "model.layers.0.post_feedforward_layernorm.weight", .shape = &.{128} },
    };

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var off: usize = 0;
    for (specs, 0..) |sp, i| {
        var elems: usize = 1;
        for (sp.shape) |d| elems *= d;
        const bytes = elems * 2;
        const end = off + bytes;
        if (i > 0) try hdr.append(a, ',');
        const entry = if (sp.shape.len == 2)
            try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ sp.name, sp.shape[0], sp.shape[1], off, end })
        else
            try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ sp.name, sp.shape[0], off, end });
        defer a.free(entry);
        try hdr.appendSlice(a, entry);
        off = end;
    }
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');

    const file = try a.alloc(u8, 8 + hdr.items.len + off);
    defer a.free(file);
    std.mem.writeInt(u64, file[0..8], hdr.items.len, .little);
    @memcpy(file[8..][0..hdr.items.len], hdr.items);
    @memset(file[8 + hdr.items.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file });
}

test "muse_glimmer_metal open registers keepalive target, ticks cleanly, and tears down without leaks" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    const os = mtl.objc.osVersion();
    const lib_bytes = mtl.selectMetallib(metallib_mod, os.major, os.minor, dev.tensorUnits());
    dev.deinit();
    if (lib_bytes.len == 0) return error.SkipZigTest;

    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeTinyCheckpoint(a, io, tmp.dir);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var problem: []const u8 = "";
    const opened = (try mg.open(arena.allocator(), a, io, .{
        .dir = dir_path,
        .model_type = "muse_glimmer_text",
        .context = 32,
        .lanes = 1,
        .lanes_fixed = true,
        .drafts = false,
        .prompt_cache_gib = 0,
    }, &problem)) orelse return error.OpenFailed;
    defer opened.close(opened.ctx);

    const target = opened.engine.keepaliveTarget() orelse return error.MissingMuseGlimmerKeepalive;
    target.tick(target.ctx);
}

test "muse_glimmer_metal Keepalive arms residency set, ticks, and disarms symmetrically" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const queue = dev.queue4() catch try dev.queue();
    defer queue.deinit();

    const a = std.testing.allocator;
    const io = std.testing.io;
    const lanes = @import("tensorfold").lanes;
    var cfg = try lanes.Config.init(a, .{ .max_streams = 1 }, 1, 0);
    defer cfg.deinit(a);
    var clock: lanes.backend.WallClock = .{ .io = io };
    const noop_vt = lanes.backend.Backend.VTable{
        .prefill = struct {
            fn f(_: *anyopaque, _: *lanes.Stream) !void {}
        }.f,
        .first = struct {
            fn f(_: *anyopaque, _: *lanes.Stream, _: u64) !u64 {
                return 0;
            }
        }.f,
        .queue = struct {
            fn f(_: *anyopaque, _: *lanes.Stream, _: lanes.backend.Feed, _: u64) !u64 {
                return 0;
            }
        }.f,
        .read = struct {
            fn f(_: *anyopaque, _: u64) !u32 {
                return 0;
            }
        }.f,
        .verify = struct {
            fn f(_: *anyopaque, _: []const lanes.backend.Window, _: []lanes.backend.Verified) !void {}
        }.f,
        .keep = struct {
            fn f(_: *anyopaque, _: []const lanes.backend.Window, _: []const []const u32) !void {}
        }.f,
        .draft = struct {
            fn f(_: *anyopaque, _: []const lanes.backend.DraftRequest) !void {}
        }.f,
        .release = struct {
            fn f(_: *anyopaque, _: *lanes.Stream) void {}
        }.f,
    };
    var dummy: u8 = 0;
    var core = lanes.Engine.init(a, &cfg, .{ .ptr = &dummy, .vtable = &noop_vt }, clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, io, &core, .{ .name = "muse_glimmer", .lanes = 1 });
    try std.testing.expect(host.engine().keepaliveTarget() == null);

    // Path 1: resident set present -> scratch added on arm, removed on disarm, double disarm is a no-op.
    const seed = try dev.buffer(64, mtl.ResourceOptions.shared);
    defer seed.deinit();
    const resident = dev.residencySet(2) catch null;
    defer if (resident) |r| {
        queue.removeResidencySet(r);
        r.deinit();
    };
    if (resident) |r| {
        r.add(seed);
        r.commit();
        r.requestResidency();
        queue.addResidencySet(r);
    }
    const base_count: usize = if (resident) |r| r.count() else 0;

    var ka: mg.Keepalive = .{};
    try ka.arm(dev, queue, resident, &host);
    try std.testing.expect(ka.scratch != null);
    if (resident) |r| {
        try std.testing.expectEqual(@as(usize, 1), ka.target.?.sets.len);
        try std.testing.expectEqual(base_count + 1, r.count());
    }
    const target = host.engine().keepaliveTarget() orelse return error.MissingMuseGlimmerKeepalive;
    target.tick(target.ctx);
    ka.disarm(resident, &host);
    try std.testing.expect(host.engine().keepaliveTarget() == null);
    try std.testing.expect(ka.scratch == null);
    try std.testing.expect(ka.target == null);
    if (resident) |r| try std.testing.expectEqual(base_count, r.count());
    ka.disarm(resident, &host);

    // Path 2: resident == null fallback still arms queue + scratch and cleans up cleanly.
    var fallback: mg.Keepalive = .{};
    try fallback.arm(dev, queue, null, &host);
    try std.testing.expectEqual(@as(usize, 0), fallback.target.?.sets.len);
    try std.testing.expect(fallback.scratch != null);
    const fb_target = host.engine().keepaliveTarget() orelse return error.MissingMuseGlimmerKeepalive;
    fb_target.tick(fb_target.ctx);
    fallback.disarm(null, &host);
    try std.testing.expect(host.engine().keepaliveTarget() == null);
    try std.testing.expect(fallback.scratch == null);
}
