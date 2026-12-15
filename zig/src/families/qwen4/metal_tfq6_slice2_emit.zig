//! Slice 2 producer/consumer barriers and binding indices match the split Metal entry points.
const std = @import("std");
const plan = @import("metal_tfq6_slice2_plan.zig");
const dispatch = @import("moe_route_dispatch.zig");
const Blocks = extern struct { rows: u32, top: u32 = 8, experts: u32 = 256, shared: u32 = 256, hidden: u32 = 2048, inter: u32 = 512, stage: u32 = 0, tiles: u32 = 0 };
const Router = extern struct { rows: u32, k: u32 = 2048, width: u32 = 256, top: u32 = 8 };
fn bind(enc: anytype, t: anytype, i: usize) void {
    enc.setBuffer(t.buffer, t.offset, i);
}

pub fn router(comptime M: type, s: anytype, enc: M.ComputeEncoder, layer: usize, pipe: M.Pipeline, route: anytype, rw: anytype, x: anytype, logits: anytype, gate: anytype, picks: anytype, weights: anytype) void {
    const ind = layer * 256;
    const rows: u32 = @intCast(x.rows);
    if (rw) |w| {
        enc.setPipeline(s.pipes[if (rows <= 8) @as(usize, 6) else 7]);
        bind(enc, x, 0);
        enc.setBuffer(w.w_router, w.w_router_off, 1);
        enc.setBuffer(w.w_shared, w.w_shared_off, 2);
        bind(enc, logits, 3);
        bind(enc, gate, 4);
        bind(enc, picks, 5);
        bind(enc, weights, 6);
        enc.setBuffer(s.counts, layer * 4, 7);
        enc.setBuffer(s.tiles, 0, 8);
        enc.setBuffer(s.slots, 0, 9);
        const p: Router = .{ .rows = rows };
        enc.setBytes(std.mem.asBytes(&p), 10);
        enc.setBuffer(s.indirect, ind, 11);
        enc.dispatchGroups(.{ .width = 257 }, .{ .width = 256 });
        enc.barrier();
    } else {
        enc.setPipeline(pipe);
        inline for (.{ logits, picks, weights }, 0..) |t, i| bind(enc, t, i);
        enc.setBytes(std.mem.asBytes(&route), 3);
        const grid = dispatch.routeGrid(rows);
        const threads = dispatch.routeThreads();
        enc.dispatchThreads(.{ .width = grid.width, .height = grid.height, .depth = grid.depth }, .{ .width = threads.width, .height = threads.height, .depth = threads.depth });
        enc.barrier();
        enc.setPipeline(s.pipes[5]);
        bind(enc, picks, 0);
        enc.setBuffer(s.tiles, 0, 1);
        enc.setBuffer(s.slots, 0, 2);
        enc.setBuffer(s.indirect, ind, 3);
        enc.setBytes(std.mem.asBytes(&rows), 4);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
        enc.barrier();
    }
}

pub fn experts(comptime M: type, s: anytype, enc: M.ComputeEncoder, index: usize, layer: anytype, rows: usize, x: anytype, picks: anytype, out: anytype, shared: anytype, wb: anytype) bool {
    const p: Blocks = .{ .rows = @intCast(rows) };
    const scale = plan.scaleOffset(rows);
    const ind = index * 256;
    for ([_]usize{ 0, 128 * 16 }, [_]usize{ 144, 32 }) |tile, args| {
        enc.setPipeline(s.pipes[0]);
        enc.setBuffer(layer.sidecar, layer.words_offset, 0);
        enc.setBuffer(layer.sidecar, layer.scales_offset, 1);
        enc.setBuffer(layer.sidecar, layer.vectors_offset, 2);
        enc.setBuffer(layer.descs, layer.offset(.gate), 3);
        enc.setBuffer(layer.descs, layer.offset(.up), 4);
        bind(enc, x, 5);
        enc.setBuffer(s.tiles, tile, 6);
        enc.setBuffer(s.slots, 0, 7);
        enc.setBuffer(s.work[2], 0, 8);
        enc.setBuffer(s.work[1], 0, 9);
        enc.setBytes(std.mem.asBytes(&p), 10);
        enc.dispatchIndirect(s.indirect, ind + args, .{ .width = 256 });
    }
    enc.barrier();
    enc.setPipeline(s.pipes[1]);
    enc.setBuffer(layer.sidecar, layer.scales_offset, 0);
    enc.setBuffer(layer.sidecar, layer.vectors_offset, 1);
    enc.setBuffer(layer.descs, layer.offset(.gate), 2);
    enc.setBuffer(layer.descs, layer.offset(.up), 3);
    enc.setBuffer(layer.descs, layer.offset(.down), 4);
    bind(enc, picks, 5);
    enc.setBuffer(s.work[2], 0, 6);
    enc.setBuffer(s.work[1], 0, 7);
    enc.setBuffer(s.work[0], 0, 8);
    enc.setBuffer(s.work[0], scale, 9);
    enc.setBytes(std.mem.asBytes(&p), 10);
    enc.dispatchGroups(.{ .width = 4, .height = rows * 9 }, .{ .width = 64 });
    enc.barrier();
    for ([_]usize{ 0, 128 * 16 }, [_]usize{ 96, 112 }) |tile, args| {
        enc.setPipeline(s.pipes[2]);
        enc.setBuffer(layer.sidecar, layer.words_offset, 0);
        enc.setBuffer(layer.descs, layer.offset(.down), 1);
        enc.setBuffer(s.work[0], 0, 2);
        enc.setBuffer(s.tiles, tile, 3);
        enc.setBuffer(s.slots, 0, 4);
        enc.setBuffer(s.work[2], 0, 5);
        enc.setBytes(std.mem.asBytes(&p), 6);
        enc.dispatchIndirect(s.indirect, ind + args, .{ .width = 256 });
    }
    enc.barrier();
    enc.setPipeline(s.pipes[if (wb != null) @as(usize, 4) else 3]);
    enc.setBuffer(layer.sidecar, layer.scales_offset, 0);
    enc.setBuffer(layer.sidecar, layer.vectors_offset, 1);
    enc.setBuffer(layer.descs, layer.offset(.down), 2);
    bind(enc, picks, 3);
    enc.setBuffer(s.work[2], 0, 4);
    enc.setBuffer(s.work[0], scale, 5);
    if (wb) |w| {
        enc.setBuffer(w.w_route, w.w_route_off, 6);
        enc.setBuffer(w.sh_gate, w.sh_gate_off, 7);
        enc.setBuffer(w.h_buf, w.h_off, 8);
        enc.setBuffer(w.inj_buf, w.inj_off, 9);
        enc.setBuffer(w.nw_buf, 0, 10);
        enc.setBuffer(w.out_buf, w.out_off, 11);
        enc.setBuffer(w.ss_cur, 0, 12);
        enc.setBuffer(w.ss_next, 0, 13);
        var args = p;
        args.tiles = @intFromBool(w.round_mid);
        enc.setBytes(std.mem.asBytes(&args), 14);
        enc.dispatchGroups(.{ .width = 16, .height = rows }, .{ .width = 288 });
    } else {
        bind(enc, out, 6);
        bind(enc, shared, 7);
        enc.setBytes(std.mem.asBytes(&p), 8);
        enc.dispatchGroups(.{ .width = 16, .height = rows * 9 }, .{ .width = 32 });
    }
    enc.barrier();
    return wb != null;
}
