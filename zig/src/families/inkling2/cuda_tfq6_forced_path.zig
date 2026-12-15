const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const shards = @import("tfp6_shards.zig");
const ops = @import("ops.zig");
const modelopt = @import("modelopt.zig");
pub const Outcome = struct { ids: []u32, dispatch: []u8, witness: ?[64]u8 = null };

pub fn admit(a: std.mem.Allocator, io: std.Io, dir: []const u8) !cfg.Text {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
    defer a.free(bytes);
    var why: cfg.Why = .{};
    const config = try cfg.parse(a, bytes, &why);
    const t = config.text;
    if (t.hidden != 2304 or t.expert_inter != 1152 or t.experts != 128 or t.topk != 8 or t.layers != 24) return error.NotMiniTfq6;
    const files = try @import("core").checkpoint_host.shardFiles(a, io, dir);
    defer {
        for (files) |file| a.free(file);
        a.free(files);
    }
    if (!try @import("metal/tfq6_admission.zig").selected(a, io, dir, files, t.layers)) return error.Tfq6CheckpointRequired;
    return t;
}

fn former(k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: cuda.tfq6.MoeLayer, x: u64, picks: u64, out: u64, gate_cap: f32, up_cap: f32) !void {
    const moe = cuda.tfq6.moe_rt;
    const scratch = k.moe_batch orelse return error.Tfq6ScratchNotReserved;
    const slots = scratch.ptr + try moe.tilesRegionBytes(k.moe_batch_slots);
    const tiles = try moe.maxTiles(1, 8, l.experts, 16);
    try moe.launchBucketTokens(k, s, picks, scratch.ptr, slots, 1, 8, 8, l.experts, 16, tiles);
    var gu: cuda.Args = .{};
    inline for (.{ l.words, l.scales, l.su_sv, l.metas, x, scratch.ptr, slots, k.moe_act.?.ptr }) |value| gu.add(value);
    inline for (.{ l.dims, l.inter, l.experts, @as(u32, 8), l.dims, @as(u32, @backingInt(cuda.tfq6_format.MoeActMode.swiglu_softcap)) }) |value| gu.add(value);
    gu.add(gate_cap);
    gu.add(up_cap);
    gu.add(@as(u32, 12));
    try cuda.launch.launch(k.moe_gu_a8_batched, .{ .grid = .{ .x = tiles, .y = l.inter / 128 }, .block = .{ .x = 256 } }, s, &gu);
    var down: cuda.Args = .{};
    inline for (.{ l.words, l.scales, l.su_sv, l.metas, k.moe_act.?.ptr, scratch.ptr, slots, out }) |value| down.add(value);
    inline for (.{ l.dims, l.inter, l.experts, @as(u32, 8), @as(u32, 8), @as(u32, 12) }) |value| down.add(value);
    try cuda.launch.launch(k.moe_down_a8_batched, .{ .grid = .{ .x = tiles, .y = l.dims / 128 }, .block = .{ .x = 256 } }, s, &down);
}

pub fn run(a: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, s: cuda.Stream, glue: *const ops.Kernels, dir: []const u8, prompt: []const u8, max_new: usize, reference: bool) !Outcome {
    const t = try admit(a, io, dir);
    var owned = try cuda.tfq6.uploadMoeLayerSlice(a, io, s.d, dir, 0, t.experts, t.hidden, t.expert_inter, 0, t.experts);
    defer owned.deinit();
    if (!owned.layer.prefers_a8 or !owned.layer.has_gate) return error.Tfq6ExpertNotA8;
    var kernels = try cuda.tfq6.Kernels.load(s.d);
    defer kernels.unload();
    try kernels.reserveMoe(@as(usize, t.topk) * t.expert_inter);
    var combine = try modelopt.Kernels.load(s.d, @intCast(try ctx.attribute(.multiprocessor_count)));
    defer combine.unload();
    var x = try cuda.DeviceBuffer.alloc(s.d, t.hidden * 2);
    defer x.free();
    const pick_ids = [_]i32{ 127, 0, 63, 1, 64, 2, 126, 3 };
    var picks = try cuda.DeviceBuffer.fromHost(s.d, std.mem.asBytes(&pick_ids));
    defer picks.free();
    const route_weights = [_]f32{ 0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625 };
    var weights = try cuda.DeviceBuffer.fromHost(s.d, std.mem.asBytes(&route_weights));
    defer weights.free();
    var down = try cuda.DeviceBuffer.alloc(s.d, t.topk * t.hidden * 2);
    defer down.free();
    var out = try cuda.DeviceBuffer.alloc(s.d, t.hidden * 2);
    defer out.free();
    const host_x = try a.alloc(u16, t.hidden);
    defer a.free(host_x);
    const host_out = try a.alloc(u8, out.len);
    defer a.free(host_out);
    const unembed_host = try a.alloc(u16, 1024 * t.hidden);
    defer a.free(unembed_host);
    var rng = std.Random.DefaultPrng.init(0x51f15e);
    for (unembed_host) |*v| v.* = @import("bf16_round").bits(rng.random().float(f32) * 2 - 1);
    var unembed = try cuda.DeviceBuffer.fromHost(s.d, std.mem.sliceAsBytes(unembed_host));
    defer unembed.free();
    var logits = try cuda.DeviceBuffer.alloc(s.d, 1024 * 4);
    defer logits.free();
    var score = try cuda.DeviceBuffer.alloc(s.d, 4);
    defer score.free();
    var token = try cuda.DeviceBuffer.alloc(s.d, 4);
    defer token.free();
    const ids = try a.alloc(u32, max_new);
    errdefer a.free(ids);
    var previous: u32 = 0;
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for (ids) |*id| {
        rng = .init(std.hash.Wyhash.hash(previous, prompt));
        for (host_x) |*v| v.* = @import("bf16_round").bits(rng.random().float(f32) * 2 - 1);
        try x.upload(0, std.mem.sliceAsBytes(host_x));
        if (reference) {
            try former(&kernels, s, owned.layer, x.ptr, picks.ptr, down.ptr, t.gate_cap, t.up_cap);
        } else try kernels.moeSoftcap(s, owned.layer, x.ptr, t.hidden, picks.ptr, t.topk, down.ptr, t.topk, 1, t.topk, t.gate_cap, t.up_cap, false, false, false);
        try modelopt.combine(&combine, s, picks.ptr, weights.ptr, down.ptr, out.ptr, 1, t.hidden, t.topk, t.experts);
        try ops.rowdot(glue, s, out.ptr, unembed.ptr, logits.ptr, 1, 1024, t.hidden, false, false);
        try ops.top1(glue, s, logits.ptr, 1, 1024, 1024, 0, score.ptr, token.ptr);
        try s.synchronize();
        try token.download(0, std.mem.asBytes(id));
        try out.download(0, host_out);
        hash.update(host_out);
        previous = id.*;
    }
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    return .{ .ids = ids, .witness = std.fmt.bytesToHex(digest, .lower), .dispatch = try std.fmt.allocPrint(a, "tfq6 checkpoint layer0;A8 {s};tf_tfq6_moe_gu_swiglu_a8_batched;tf_tfq6_moe_down_a8_batched;tf_ink2moe_combine_v2;tf_ink2_rowdot;tf_ink2_top1", .{if (reference) "former-loop reference flags12" else "production moeSoftcap flags4"}) };
}
