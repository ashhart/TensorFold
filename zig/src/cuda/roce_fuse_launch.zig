//! Optional whole-window RoCE epilogues; default gather and its ABI stay in roce_launch.zig.
const std = @import("std");
const abi = @import("abi.zig");
const launch = @import("launch.zig");
const Gather = @import("roce.zig").Gather;
const threads = 512;
const max_blocks = 8;
const spin_limit: u32 = 100_000_000;
pub const Post = union(enum) {
    hc_post: struct { x: u64, xout: u64, post: u64, comb: u64 },
    residual_add: struct { x: u64, xout: u64 },
};


pub fn run(g: *Gather, stream: abi.Stream, send: abi.DevicePtr, recv: abi.DevicePtr, bytes: usize, d: usize, epilogue: Post) !void {
        if (send % 16 != 0 or recv % 16 != 0) return error.Misaligned;
        const packs = bytes / 16;
        const need = @max(1, std.math.divCeil(usize, packs, 2 * threads) catch unreachable);
        const grid: u32 = @intCast(@min(std.math.ceilPowerOfTwo(usize, need) catch max_blocks, max_blocks));
        const klass: i32 = @intCast(std.math.log2_int(u32, grid));
        const base = g.region_dev;
        const slot = if (epilogue == .hc_post) &g.f_hc else &g.f_residual;
        if (slot.* == null) slot.* = try g.module.function(if (epilogue == .hc_post) "roce_gather_hc_post" else "roce_gather_residual_add");
        const f = slot.*.?;
        var a: launch.Args = .{};
        inline for (.{ send, recv }) |v| a.add(v);
        a.add(@as(i32, @intCast(packs)));
        a.add(@as(i32, g.rank));
        inline for (.{ g.layout.recv, g.layout.flags, g.layout.send, g.layout.ctrl }) |off| a.add(base + off);
        a.add(@as(i64, @intCast(g.layout.slot_bytes)));
        a.add(g.counters.ptr);
        a.add(klass);
        a.add(spin_limit);
        a.add(@as(i32, @intCast(g.plan.stripes)));
        a.add(@as(i32, g.world));
        {
            const p = epilogue;
            a.add(@as(i64, @intCast(d)));
            switch (p) {
                .hc_post => |v| inline for (.{ v.x, v.xout, v.post, v.comb }) |ptr| a.add(ptr),
                .residual_add => |v| inline for (.{ v.x, v.xout }) |ptr| a.add(ptr),
            }
        }
        try launch.launch(f, .{ .grid = .{ .x = grid }, .block = .{ .x = threads } }, .{ .handle = stream, .d = g.d }, &a);
        g.gathers += 1;
    }

