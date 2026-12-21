//! Production shared prompt regions for the MoE suite, and its check that a refused launch ends its encoder.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const prompt = tf.dsv41_metal.prompt_scratch;
const rig = @import("rig.zig");

pub const Shared = struct {
    scratch: prompt.Scratch,
    saved: []u8,
    end: usize,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, rows: u32, hidden: u32, width: u32) !Shared {
        var cfg = tf.dsv41_metal.host.config.tiny();
        cfg.hidden = hidden;
        cfg.expert_width = width;
        cfg.experts = 16;
        cfg.topk = 8;
        cfg.engram_layers = .{};
        cfg.head_dim = 128;
        cfg.q_lora = 128;
        cfg.index_dim = 128;
        var s = try prompt.Scratch.init(device, &cfg, rows, 1, rows);
        errdefer s.deinit();
        const end = s.eout.off + s.moe_scratch.eout_bytes;
        @memset(s.buf.contents()[s.act.off - rig.guard .. s.act.off], 0xa5);
        @memset(s.buf.contents()[end..s.meta.off], 0xa5);
        try s.writeRows(&cfg, 97, rows, 8192, 0);
        return .{ .scratch = s, .saved = try a.dupe(u8, s.buf.contents()[end..s.x3.off]), .end = end };
    }

    pub fn intact(s: *const Shared) bool {
        for (s.scratch.buf.contents()[s.scratch.act.off - rig.guard .. s.scratch.act.off]) |b|
            if (b != 0xa5) return false;
        return std.mem.eql(u8, s.saved, s.scratch.buf.contents()[s.end..s.scratch.x3.off]);
    }

    pub fn deinit(s: *Shared, a: std.mem.Allocator) void {
        a.free(s.saved);
        s.scratch.deinit();
    }
};

test "dsv41 exl3 suite: a tensorops moe launch that fails ends its encoder, so the error returns instead of aborting" {
    const a = std.testing.allocator;
    const sh = @import("exl3_moe_cases.zig").sh;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    // the pool encloses every pass: draining it releases any encoder left open, which Metal asserts on
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var q = try @import("metal_dsv41_exl3_tensorops_moe.zig").Proj.init(a, device, queue, .{ .mode = .low }, "moe refused");
    defer q.deinit();
    // without tensor units the MoE pipelines never load; with them the test takes them away for the two calls
    const loaded = q.pipes.tensorops_moe;
    defer q.pipes.tensorops_moe = loaded;
    q.pipes.tensorops_moe = null;
    try std.testing.expect(try q.prepare(sh(8, 256, 512), .random, 0x7401));
    try std.testing.expectError(error.TensorOpsMoEMissing, q.run());
    try std.testing.expect(try q.prepare(sh(17, 256, 512), .random, 0x7402));
    try std.testing.expectError(error.TensorPathRefused, q.run());
}
