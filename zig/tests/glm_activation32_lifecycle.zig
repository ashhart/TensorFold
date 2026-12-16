//! Loop 2 GLM-5.3-Flash opt-in float32 lifecycle, pressure, cache, store, packing and control suite runner.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const tf = @import("tensorfold");
const kernels = tf.glm.kernels;
const pool_mod = tf.glm.pool;
const eng_h = @import("glm_activation32_engine.zig");
const rows_s = @import("glm_activation32_rows.zig");
const select_s = @import("glm_activation32_select.zig");
const slots_s = @import("glm_activation32_slots.zig");
const mtp_s = @import("glm_activation32_mtp.zig");
const cache_s = @import("glm_activation32_cache.zig");
const store_s = @import("glm_activation32_store.zig");
const pressure_s = @import("glm_activation32_pressure.zig");
const packing_s = @import("glm_activation32_packing.zig");
const controls_s = @import("glm_activation32_controls.zig");

pub fn main() !void {
    const a = std.heap.page_allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const k_bf16 = try kernels.load(a, device);
    defer {
        k_bf16.deinit();
        a.destroy(k_bf16);
    }
    const k_f32 = try kernels.load(a, device);
    defer {
        k_f32.deinit();
        a.destroy(k_f32);
    }
    try k_f32.enableF32(device);
    const pool_env = pool_mod.wanted();
    const seed: u64 = if (platform.c.getenv("GLM_L2_SEED")) |v|
        std.fmt.parseInt(u64, std.mem.span(v), 0) catch 0x8402
    else if (pool_env)
        0x8402
    else
        0x8403;
    var stats: eng_h.Stats = .{};
    var rc: eng_h.RunCtx = .{
        .a = a,
        .device = device,
        .queue = queue,
        .k_bf16 = k_bf16,
        .k_f32 = k_f32,
        .seed = seed,
        .pool_env = pool_env,
        .stats = &stats,
    };
    std.debug.print("tf-glm-activation32-lifecycle: device={s} seed=0x{x} GLM_POOL={d}\n", .{ std.mem.span(device.name()), seed, @intFromBool(pool_env) });
    try controls_s.runPreDispatch(&rc);
    try eng_h.run(&rc);
    try rows_s.run(&rc);
    try select_s.run(&rc);
    try slots_s.run(&rc);
    try mtp_s.run(&rc);
    try cache_s.run(&rc);
    try store_s.run(&rc);
    try pressure_s.run(&rc);
    try packing_s.run(&rc);
    try controls_s.run(&rc);
    try eng_h.check(stats.cases >= 80, "insufficient case count: {d}", .{stats.cases});
    try eng_h.check(stats.drafted > 0 and stats.accepted > 0 and stats.rejected > 0, "required MTP branch counts must be nonzero (drafted={d} accepted={d} rejected={d})", .{ stats.drafted, stats.accepted, stats.rejected });
    try eng_h.check(stats.cache_hits > 0 and stats.tokens_reused > 0, "required cache reuse counts must be nonzero (hits={d} reused={d})", .{ stats.cache_hits, stats.tokens_reused });
    try eng_h.check(stats.controls_green >= 3 and stats.controls_red >= 6, "required control counts not met (green={d} red={d})", .{ stats.controls_green, stats.controls_red });
    std.debug.print("SUMMARY lifecycle seed=0x{x} pool={d} cases={d} max_f32_err={e:.3} max_select_err={e:.3} max_pack_err={e:.3} drafted={d} accepted={d} rejected={d} cache_hits={d} tokens_reused={d} bf16_src={x:0>16} f32_src={x:0>16} bf16_digest_v2={x:0>16} f32_digest={x:0>16} controls_green={d} controls_red={d}\n", .{
        seed,
        @intFromBool(pool_env),
        stats.cases,
        stats.max_f32_err,
        stats.max_select_err,
        stats.max_pack_err,
        stats.drafted,
        stats.accepted,
        stats.rejected,
        stats.cache_hits,
        stats.tokens_reused,
        stats.bf16_src_hash,
        stats.f32_src_hash,
        stats.bf16_digest_v2,
        stats.f32_digest,
        stats.controls_green,
        stats.controls_red,
    });
}
