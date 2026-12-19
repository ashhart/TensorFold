//! Production shared prompt regions, with neighboring data and row records retained across GPU launches.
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
