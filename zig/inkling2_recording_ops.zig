//! Ordered scalar fixture operations for recorded forwards and draws; no Metal shader is executed.
const std = @import("std");
const m = @import("inkling2_recording_metal.zig");
const lanes = @import("lanes");
pub const Ref = struct { buf: m.Buffer, off: usize = 0 };
pub const Op = union(enum) {
    forward: struct { source: ?Ref, token: u32, position: usize, out: Ref },
    sample: struct { logits: Ref, output: Ref, sampling: ?lanes.Sampling, position: u32 },
    exact: struct { logits: Ref, output: Ref, top_k: u32, inv_t: f32 }, // the reference for core/exact_topk.metal
};
pub const Command = struct {
    ops: [128]Op = undefined,
    len: usize = 0,
    committed: bool = false,
    released: bool = false,
    pipeline: []const u8 = "",
    buffers: [16]Ref = undefined,
    cfgs: [32][4]f32 = undefined,
    positions: [32]u32 = @splat(0),
    seeds: [32]u64 = @splat(0),
    caps: [32]u32 = @splat(0),
    pub fn add(c: *Command, op: Op) void {
        c.ops[c.len] = op;
        c.len += 1;
    }
    pub fn setBytes(c: *Command, bytes: []const u8, slot: usize) void {
        switch (slot) {
            1 => for (0..@min(32, bytes.len / 8)) |i| {
                c.seeds[i] = std.mem.bytesToValue(u64, bytes[i * 8 ..][0..8]);
            },
            2 => for (0..@min(32, bytes.len / 4)) |i| {
                c.positions[i] = std.mem.bytesToValue(u32, bytes[i * 4 ..][0..4]);
            },
            3 => for (0..@min(32, bytes.len / 16)) |i| {
                c.cfgs[i] = std.mem.bytesToValue([4]f32, bytes[i * 16 ..][0..16]);
            },
            4 => for (0..@min(32, bytes.len / 4)) |i| {
                c.caps[i] = std.mem.bytesToValue(u32, bytes[i * 4 ..][0..4]);
            },
            else => {},
        }
    }
    pub fn draw(c: *Command, rows: usize) void {
        if (std.mem.eql(u8, c.pipeline, "tf_exact_topk_f32")) { // slot 1's rules read as seeds: top_k, then 1 / T
            for (0..rows) |i| c.add(.{ .exact = .{
                .logits = .{ .buf = c.buffers[0].buf, .off = c.buffers[0].off + i * 128 },
                .output = .{ .buf = c.buffers[2].buf, .off = c.buffers[2].off + i * lanes.exact_topk.row_bytes },
                .top_k = @truncate(c.seeds[i]),
                .inv_t = @bitCast(@as(u32, @truncate(c.seeds[i] >> 32))),
            } });
            return;
        }
        if (!std.mem.eql(u8, c.pipeline, "tf_ink2_argmax") and
            !std.mem.eql(u8, c.pipeline, "tf_ink2_topk_rule_f32") and
            !std.mem.eql(u8, c.pipeline, "tf_ink2_rule_1024_f32") and
            !std.mem.eql(u8, c.pipeline, "tf_sample_full_f32")) return;
        const greedy = std.mem.eql(u8, c.pipeline, "tf_ink2_argmax");
        for (0..rows) |i| {
            const cfg = if (greedy) [4]f32{ 1, 1, 20, -std.math.inf(f32) } else c.cfgs[i];
            const sampling: ?lanes.Sampling = if (greedy) null else .{
                .seed = c.seeds[i],
                .temperature = 1 / cfg[0],
                .top_p = cfg[1],
                .min_p = if (std.math.isNegativeInf(cfg[3])) 0 else @exp(cfg[3]),
                .top_k = c.caps[i],
            };
            const logits = c.buffers[0];
            const output = c.buffers[if (greedy) 1 else 5];
            c.add(.{ .sample = .{
                .logits = .{ .buf = logits.buf, .off = logits.off + i * 128 },
                .output = .{ .buf = output.buf, .off = output.off + i * 4 },
                .sampling = sampling,
                .position = c.positions[i],
            } });
        }
    }
};
pub fn execute(op: Op) !void {
    switch (op) {
        .forward => |x| {
            std.debug.assert(x.out.buf.id.alive);
            if (x.source) |src| std.debug.assert(src.buf.id.alive);
            const token = if (x.source) |s| s.buf.slice(u32, (s.off + 4) / 4)[s.off / 4] else x.token;
            const values = x.out.buf.slice(f32, x.out.off / 4 + 32)[x.out.off / 4 ..][0..32];
            for (values, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + token * 11 + x.position * 7) % 43)) - 21)) / 8;
        },
        .sample => |x| {
            std.debug.assert(x.logits.buf.id.alive and x.output.buf.id.alive);
            const values = x.logits.buf.slice(f32, x.logits.off / 4 + 32)[x.logits.off / 4 ..][0..32];
            const token = try lanes.gpu_full.draw(std.testing.allocator, values, x.sampling, x.position, null);
            x.output.buf.slice(u32, x.output.off / 4 + 1)[x.output.off / 4] = token;
        },
        .exact => |x| {
            std.debug.assert(x.logits.buf.id.alive and x.output.buf.id.alive);
            const values = x.logits.buf.slice(f32, x.logits.off / 4 + 32)[x.logits.off / 4 ..][0..32];
            const words = lanes.exact_topk.row_words;
            const out = x.output.buf.slice(u32, x.output.off / 4 + words)[x.output.off / 4 ..][0..words];
            lanes.exact_topk.reference(f32, values, x.top_k, x.inv_t, out);
        },
    }
}
