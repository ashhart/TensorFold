//! Compute-encoder dispatch helpers for Qwen4 Metal SiOQ MoE (NAX16, coalesced HSQ4/HI6, grouped, decode).
const std = @import("std");
const T = @import("metal_sioq_pop25_moe_types.zig");

pub fn encodeNax(s: anytype, enc: anytype, c: anytype, lv: *const T.LayerViews, x: anytype, picks: anytype, acts: anytype, expert_out: anytype, rows: usize, slots: usize, ga: *const T.GuArgs, da: *const T.DownArgs, gate_rot: bool) void {
    const nax = s.nax.?;
    const fa: T.FwhtArgs = .{ .rows = @intCast(rows), .hidden = @intCast(c.hidden), .use_rot = if (gate_rot) 1 else 0 };
    enc.setPipeline(nax.fwht_a8);
    enc.setBuffer(x.buffer, x.offset, 0);
    enc.setBuffer(s.signs_buf, lv.signs_r_in_off, 1);
    enc.setBuffer(nax.x_i8, 0, 2);
    enc.setBuffer(nax.x_sc, 0, 3);
    enc.setBytes(std.mem.asBytes(&fa), 4);
    enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();

    const ba: T.BucketArgs = .{ .slots = @intCast(slots), .experts = @intCast(c.experts), .tile_m = 16 };
    enc.setPipeline(s.bucket_pipe);
    enc.setBuffer(picks.buffer, picks.offset, 0);
    enc.setBuffer(s.bucket_order, 0, 1);
    enc.setBuffer(s.bucket_tiles, 0, 2);
    enc.setBuffer(s.bucket_total, 0, 3);
    enc.setBytes(std.mem.asBytes(&ba), 4);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    const gbuf = s.shard_bufs[lv.gate.shard_idx];
    const ubuf = s.shard_bufs[lv.up.shard_idx];
    const dbuf = s.shard_bufs[lv.down.shard_idx];
    const max_tiles = @min(slots, (slots / 16) + c.experts);

    enc.setPipeline(nax.gu_nax16);
    enc.setBuffer(gbuf, lv.gate.data_off, 0);
    enc.setBuffer(gbuf, lv.gate.scale_off, 1);
    enc.setBuffer(ubuf, lv.up.data_off, 2);
    enc.setBuffer(ubuf, lv.up.scale_off, 3);
    enc.setBuffer(nax.x_i8, 0, 4);
    enc.setBuffer(nax.x_sc, 0, 5);
    enc.setBuffer(s.bucket_order, 0, 6);
    enc.setBuffer(s.bucket_tiles, 0, 7);
    enc.setBuffer(s.bucket_total, 0, 8);
    enc.setBuffer(s.signs_buf, lv.signs_l_gate_off, 9);
    enc.setBuffer(s.signs_buf, lv.signs_l_up_off, 10);
    enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 11);
    enc.setBuffer(nax.act_i8, 0, 12);
    enc.setBuffer(nax.act_sc, 0, 13);
    enc.setBytes(std.mem.asBytes(ga), 14);
    enc.dispatchGroups(.{ .width = c.intermediate / 128, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    _ = acts;

    enc.setPipeline(nax.down_nax16);
    enc.setBuffer(dbuf, lv.down.data_off, 0);
    enc.setBuffer(dbuf, lv.down.scale_off, 1);
    enc.setBuffer(nax.act_i8, 0, 2);
    enc.setBuffer(nax.act_sc, 0, 3);
    enc.setBuffer(s.bucket_order, 0, 4);
    enc.setBuffer(s.bucket_tiles, 0, 5);
    enc.setBuffer(s.bucket_total, 0, 6);
    enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 7);
    enc.setBuffer(expert_out.buffer, expert_out.offset, 8);
    enc.setBytes(std.mem.asBytes(da), 9);
    enc.dispatchGroups(.{ .width = c.hidden / 128, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
}

pub fn encodeSimd(s: anytype, enc: anytype, c: anytype, lv: *const T.LayerViews, x: anytype, picks: anytype, acts: anytype, expert_out: anytype, rows: usize, slots: usize, ga: *const T.GuArgs, da: *const T.DownArgs, gate_rot: bool, down_rot: bool) void {
    const fa: T.FwhtArgs = .{ .rows = @intCast(rows), .hidden = @intCast(c.hidden), .use_rot = if (gate_rot) 1 else 0 };
    enc.setPipeline(s.fwht_x);
    enc.setBuffer(x.buffer, x.offset, 0);
    enc.setBuffer(s.signs_buf, lv.signs_r_in_off, 1);
    enc.setBuffer(s.xrot, 0, 2);
    enc.setBytes(std.mem.asBytes(&fa), 3);
    enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();

    const gbuf = s.shard_bufs[lv.gate.shard_idx];
    const ubuf = s.shard_bufs[lv.up.shard_idx];
    const dbuf = s.shard_bufs[lv.down.shard_idx];
    const is_hsq4_all = (lv.gate.tier == T.tier_hsq4 and lv.up.tier == T.tier_hsq4 and lv.down.tier == T.tier_hsq4 and c.experts <= 512);
    const is_hi6_all = (lv.gate.tier == T.tier_hi6 and lv.up.tier == T.tier_hi6 and lv.down.tier == T.tier_hi6 and c.experts <= 512);

    if (s.use_hsq4_coal and rows == 1 and s.hsq4_coal_min_rows <= 1 and is_hsq4_all and !down_rot) {
        enc.setPipeline(s.hsq4_gu_coal_32_m1);
        enc.setBuffer(gbuf, lv.gate.data_off, 0);
        enc.setBuffer(gbuf, lv.gate.scale_off, 1);
        enc.setBuffer(ubuf, lv.up.data_off, 2);
        enc.setBuffer(ubuf, lv.up.scale_off, 3);
        enc.setBuffer(s.xrot, 0, 4);
        enc.setBuffer(picks.buffer, picks.offset, 5);
        enc.setBuffer(acts.buffer, acts.offset, 6);
        enc.setBytes(std.mem.asBytes(ga), 7);
        enc.dispatchGroups(.{ .width = (c.intermediate + 31) / 32, .height = slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(s.hsq4_down_coal_m1);
        enc.setBuffer(dbuf, lv.down.data_off, 0);
        enc.setBuffer(dbuf, lv.down.scale_off, 1);
        enc.setBuffer(acts.buffer, acts.offset, 2);
        enc.setBuffer(picks.buffer, picks.offset, 3);
        enc.setBuffer(expert_out.buffer, expert_out.offset, 4);
        enc.setBytes(std.mem.asBytes(da), 5);
        enc.dispatchGroups(.{ .width = (c.hidden + 31) / 32, .height = slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
    } else if (s.use_hsq4_coal and rows >= @max(s.hsq4_coal_min_rows, 2) and is_hsq4_all) {
        runBucket(s, enc, picks, slots, c.experts);
        const max_tiles = @min(slots, (slots / 8) + c.experts);
        enc.setPipeline(if (!down_rot) s.hsq4_gu_coal_32 else s.hsq4_gu_coal);
        enc.setBuffer(gbuf, lv.gate.data_off, 0);
        enc.setBuffer(gbuf, lv.gate.scale_off, 1);
        enc.setBuffer(ubuf, lv.up.data_off, 2);
        enc.setBuffer(ubuf, lv.up.scale_off, 3);
        enc.setBuffer(s.xrot, 0, 4);
        enc.setBuffer(s.bucket_order, 0, 5);
        enc.setBuffer(s.bucket_tiles, 0, 6);
        enc.setBuffer(s.bucket_total, 0, 7);
        enc.setBuffer(s.signs_buf, lv.signs_l_gate_off, 8);
        enc.setBuffer(s.signs_buf, lv.signs_l_up_off, 9);
        enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 10);
        enc.setBuffer(acts.buffer, acts.offset, 11);
        enc.setBytes(std.mem.asBytes(ga), 12);
        if (!down_rot) {
            enc.dispatchGroups(.{ .width = (c.intermediate + 31) / 32, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = c.intermediate / 128, .height = max_tiles, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.barrier();
        enc.setPipeline(s.hsq4_down_coal);
        enc.setBuffer(dbuf, lv.down.data_off, 0);
        enc.setBuffer(dbuf, lv.down.scale_off, 1);
        enc.setBuffer(acts.buffer, acts.offset, 2);
        enc.setBuffer(s.bucket_order, 0, 3);
        enc.setBuffer(s.bucket_tiles, 0, 4);
        enc.setBuffer(s.bucket_total, 0, 5);
        enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 6);
        enc.setBuffer(expert_out.buffer, expert_out.offset, 7);
        enc.setBytes(std.mem.asBytes(da), 8);
        enc.dispatchGroups(.{ .width = (c.hidden + 31) / 32, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
    } else if (s.use_hi6_coal and rows == 1 and is_hi6_all) {
        enc.setPipeline(s.hi6_gu_coal_m1);
        enc.setBuffer(gbuf, lv.gate.data_off, 0);
        enc.setBuffer(gbuf, lv.gate.scale_off, 1);
        enc.setBuffer(ubuf, lv.up.data_off, 2);
        enc.setBuffer(ubuf, lv.up.scale_off, 3);
        enc.setBuffer(s.xrot, 0, 4);
        enc.setBuffer(picks.buffer, picks.offset, 5);
        enc.setBuffer(acts.buffer, acts.offset, 6);
        enc.setBytes(std.mem.asBytes(ga), 7);
        enc.dispatchGroups(.{ .width = (c.intermediate + 31) / 32, .height = slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        if (down_rot) {
            enc.setPipeline(s.hi6_fwht_act);
            enc.setBuffer(acts.buffer, acts.offset, 0);
            enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 1);
            enc.setBytes(std.mem.asBytes(ga), 2);
            enc.dispatchGroups(.{ .width = c.intermediate / 128, .height = slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
        enc.setPipeline(s.hi6_down_coal_m1);
        enc.setBuffer(dbuf, lv.down.data_off, 0);
        enc.setBuffer(dbuf, lv.down.scale_off, 1);
        enc.setBuffer(acts.buffer, acts.offset, 2);
        enc.setBuffer(picks.buffer, picks.offset, 3);
        enc.setBuffer(expert_out.buffer, expert_out.offset, 4);
        enc.setBytes(std.mem.asBytes(da), 5);
        enc.dispatchGroups(.{ .width = (c.hidden + 31) / 32, .height = slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
    } else if (s.use_hi6_coal and rows > 1 and is_hi6_all) {
        runBucket(s, enc, picks, slots, c.experts);
        const max_tiles = @min(slots, (slots / 8) + c.experts);
        enc.setPipeline(s.hi6_gu_coal);
        enc.setBuffer(gbuf, lv.gate.data_off, 0);
        enc.setBuffer(gbuf, lv.gate.scale_off, 1);
        enc.setBuffer(ubuf, lv.up.data_off, 2);
        enc.setBuffer(ubuf, lv.up.scale_off, 3);
        enc.setBuffer(s.xrot, 0, 4);
        enc.setBuffer(s.bucket_order, 0, 5);
        enc.setBuffer(s.bucket_tiles, 0, 6);
        enc.setBuffer(s.bucket_total, 0, 7);
        enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 8);
        enc.setBuffer(acts.buffer, acts.offset, 9);
        enc.setBytes(std.mem.asBytes(ga), 10);
        enc.dispatchGroups(.{ .width = c.intermediate / 128, .height = max_tiles, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(s.hi6_down_coal);
        enc.setBuffer(dbuf, lv.down.data_off, 0);
        enc.setBuffer(dbuf, lv.down.scale_off, 1);
        enc.setBuffer(acts.buffer, acts.offset, 2);
        enc.setBuffer(s.bucket_order, 0, 3);
        enc.setBuffer(s.bucket_tiles, 0, 4);
        enc.setBuffer(s.bucket_total, 0, 5);
        enc.setBuffer(expert_out.buffer, expert_out.offset, 6);
        enc.setBytes(std.mem.asBytes(da), 7);
        enc.dispatchGroups(.{ .width = (c.hidden + 31) / 32, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
    } else if (rows > 1 and c.experts <= 512) {
        runBucket(s, enc, picks, slots, c.experts);
        const max_tiles = @min(slots, (slots / 8) + c.experts);
        enc.setPipeline(s.moe_gu_grouped);
        enc.setBuffer(gbuf, lv.gate.data_off, 0);
        enc.setBuffer(gbuf, lv.gate.scale_off, 1);
        enc.setBuffer(ubuf, lv.up.data_off, 2);
        enc.setBuffer(ubuf, lv.up.scale_off, 3);
        enc.setBuffer(s.xrot, 0, 4);
        enc.setBuffer(s.bucket_order, 0, 5);
        enc.setBuffer(s.bucket_tiles, 0, 6);
        enc.setBuffer(s.bucket_total, 0, 7);
        enc.setBuffer(s.signs_buf, lv.signs_l_gate_off, 8);
        enc.setBuffer(s.signs_buf, lv.signs_l_up_off, 9);
        enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 10);
        enc.setBuffer(acts.buffer, acts.offset, 11);
        enc.setBytes(std.mem.asBytes(ga), 12);
        enc.dispatchGroups(.{ .width = c.intermediate / 128, .height = max_tiles, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(s.moe_down_grouped);
        enc.setBuffer(dbuf, lv.down.data_off, 0);
        enc.setBuffer(dbuf, lv.down.scale_off, 1);
        enc.setBuffer(acts.buffer, acts.offset, 2);
        enc.setBuffer(s.bucket_order, 0, 3);
        enc.setBuffer(s.bucket_tiles, 0, 4);
        enc.setBuffer(s.bucket_total, 0, 5);
        enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 6);
        enc.setBuffer(expert_out.buffer, expert_out.offset, 7);
        enc.setBytes(std.mem.asBytes(da), 8);
        enc.dispatchGroups(.{ .width = c.hidden / 128, .height = max_tiles, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    } else {
        enc.setPipeline(s.moe_gu);
        enc.setBuffer(gbuf, lv.gate.data_off, 0);
        enc.setBuffer(gbuf, lv.gate.scale_off, 1);
        enc.setBuffer(ubuf, lv.up.data_off, 2);
        enc.setBuffer(ubuf, lv.up.scale_off, 3);
        enc.setBuffer(s.xrot, 0, 4);
        enc.setBuffer(picks.buffer, picks.offset, 5);
        enc.setBuffer(s.signs_buf, lv.signs_l_gate_off, 6);
        enc.setBuffer(s.signs_buf, lv.signs_l_up_off, 7);
        enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 8);
        enc.setBuffer(acts.buffer, acts.offset, 9);
        enc.setBytes(std.mem.asBytes(ga), 10);
        enc.dispatchGroups(.{ .width = c.intermediate / 128, .height = slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(s.moe_down);
        enc.setBuffer(dbuf, lv.down.data_off, 0);
        enc.setBuffer(dbuf, lv.down.scale_off, 1);
        enc.setBuffer(acts.buffer, acts.offset, 2);
        enc.setBuffer(picks.buffer, picks.offset, 3);
        enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 4);
        enc.setBuffer(expert_out.buffer, expert_out.offset, 5);
        enc.setBytes(std.mem.asBytes(da), 6);
        enc.dispatchGroups(.{ .width = c.hidden / 128, .height = slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }
}

fn runBucket(s: anytype, enc: anytype, picks: anytype, slots: usize, experts: usize) void {
    const ba: T.BucketArgs = .{ .slots = @intCast(slots), .experts = @intCast(experts), .tile_m = 8 };
    enc.setPipeline(s.bucket_pipe);
    enc.setBuffer(picks.buffer, picks.offset, 0);
    enc.setBuffer(s.bucket_order, 0, 1);
    enc.setBuffer(s.bucket_tiles, 0, 2);
    enc.setBuffer(s.bucket_total, 0, 3);
    enc.setBytes(std.mem.asBytes(&ba), 4);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
}
