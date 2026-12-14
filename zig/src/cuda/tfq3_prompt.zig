//! Same-expert prompt members share decoding while preserving the one-row TFQ3 arithmetic.
const std = @import("std");
const grouped = @import("grouped.zig");
const launch = @import("launch.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;

pub const min_rows = 32;
pub const plan_tile = 32; // members a block takes: tfq3p::kRows
const expert_threads = 256;
pub const gate_up_shared = 78336; // tfq3p::kGuShared
pub const down_shared = 61952; // tfq3p::kDownShared

pub const Scratch = struct { xrot: u64, xrot_elems: usize, act_rot: u64, act_rot_elems: usize };
pub const Call = struct {
    x_bf16: u64, // the rotation kernel reads BF16 input only
    x_stride_bf16: usize, // in BF16 elements
    picks: u64,
    pick_stride: u32,
    out: u64,
    out_slot_stride: u32,
    rows: usize,
    top_k: u32,
    limit: f32,
    act_mode: u32,
    out_f32: bool,
};
pub const Geometry = struct { pairs: usize, items: usize };

/// The full prompt may take several passes through the same scratch.
fn rowCapacity(l: anytype, sc: Scratch, top_k: u32) usize {
    if (l.dims == 0 or l.inter == 0 or top_k == 0) return 0;
    const act_width = std.math.mul(usize, top_k, l.inter) catch return 0;
    return @min(sc.xrot_elems / l.dims, sc.act_rot_elems / act_width);
}

// The router's 32-member items fit the existing plan scratch.
pub fn geometry(l: anytype, sc: Scratch, c: Call) !Geometry {
    if (l.experts == 0 or l.experts > grouped.max_experts or l.dims == 0 or l.inter == 0 or
        l.dims % 128 != 0 or l.inter % 128 != 0 or c.rows == 0 or c.top_k == 0 or c.top_k > 32 or
        c.top_k > l.experts or c.pick_stride != c.top_k + 1 or c.out_slot_stride < c.top_k or
        c.x_stride_bf16 < l.dims or c.x_stride_bf16 > std.math.maxInt(u32) or
        c.x_bf16 == 0 or c.x_bf16 % @alignOf(u16) != 0) return error.Tfq3Shape;
    if (c.rows > rowCapacity(l, sc, c.top_k))
        return error.Tfq3ScratchNotReserved;
    const pairs = std.math.mul(usize, c.rows, c.pick_stride) catch return error.Tfq3Shape;
    if (pairs > std.math.maxInt(i32)) return error.Tfq3Shape;
    const items = grouped.maxItems(pairs, l.experts, plan_tile);
    if (items > std.math.maxInt(u16)) return error.Tfq3Shape;
    return .{ .pairs = pairs, .items = items };
}

fn go(f: Function, stream: Stream, grid: [3]usize, threads: u32, shared: u32, values: anytype) !void {
    var args: launch.Args = .{};
    inline for (values) |v| args.add(v);
    try launch.launch(f, .{
        .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) },
        .block = .{ .x = threads },
        .shared = shared,
    }, stream, &args);
}

pub const Kernels = struct {
    gate_up: Function,
    down: Function,

    pub fn resolve(mod: Module) !?Kernels {
        const k: Kernels = .{
            .gate_up = try mod.function("tf_tfq3_moe_prompt_gu"),
            .down = try mod.function("tf_tfq3_moe_prompt_down"),
        };
        // Check the loaded image on this device, independently of the offline nvcc records.
        for ([_]Function{ k.gate_up, k.down }, [_]u32{ gate_up_shared, down_shared }) |f, shared| {
            if (try f.attribute(.max_threads_per_block) < expert_threads) return null;
            f.allowDynamicShared(shared) catch return null;
        }
        return k;
    }

    // All storage is borrowed from existing owned buffers; no allocation, readback or synchronization is added.
    pub fn run(k: Kernels, rotate: Function, router: grouped.Router, stream: Stream, l: anytype, p: grouped.Plan, sc: Scratch, c: Call) !void {
        if (c.rows == 0) return error.Tfq3Shape;
        const capacity = rowCapacity(l, sc, c.top_k);
        if (capacity == 0) return error.Tfq3ScratchNotReserved;
        const out_elem_bytes: usize = if (c.out_f32) @sizeOf(f32) else @sizeOf(u16);
        var done: usize = 0;
        while (done < c.rows) {
            var part = c;
            part.rows = @min(c.rows - done, capacity);
            part.x_bf16 += done * c.x_stride_bf16 * @sizeOf(u16);
            part.picks += done * @as(usize, c.pick_stride) * @sizeOf(i32);
            part.out += done * @as(usize, c.out_slot_stride) * l.dims * out_elem_bytes;
            try k.chunk(rotate, router, stream, l, p, sc, part);
            done += part.rows;
        }
    }

    fn chunk(k: Kernels, rotate: Function, router: grouped.Router, stream: Stream, l: anytype, p: grouped.Plan, sc: Scratch, c: Call) !void {
        const g = try geometry(l, sc, c);
        try router.route(stream, c.picks, g.pairs, l.experts, plan_tile, p);
        // One block writes 128 elements; geometry bounds this grid by the reserved xrot capacity.
        try go(rotate, stream, .{ l.dims / 128, c.rows, 1 }, 32, 0, .{ c.x_bf16, sc.xrot, l.dims, @as(u32, @intCast(c.x_stride_bf16)) });
        try go(k.gate_up, stream, .{ l.inter / 128, g.items, 1 }, expert_threads, gate_up_shared, .{
            l.weights, l.scales, l.metas,   l.tables, sc.xrot,       p.items, p.counts,   p.members, sc.act_rot,
            l.dims,    l.inter,  l.experts, c.top_k,  c.pick_stride, c.limit, c.act_mode,
        });
        try go(k.down, stream, .{ l.dims / 128, g.items, 1 }, expert_threads, down_shared, .{
            l.weights, l.scales, l.metas,   l.tables, sc.act_rot,    p.items,           p.counts,                          p.members, c.out,
            l.dims,    l.inter,  l.experts, c.top_k,  c.pick_stride, c.out_slot_stride, @as(u32, @intFromBool(c.out_f32)),
        });
    }
};

test "CUDA TFQ3: prompt geometry fits the existing decode-sized plan and counts the shared slot" {
    const Layer = struct { experts: u32 = 256, dims: u32 = 4096, inter: u32 = 512 };
    const sc: Scratch = .{ .xrot = 1, .xrot_elems = 2048 * 4096, .act_rot = 2, .act_rot_elems = 2048 * 8 * 512 };
    const c: Call = .{ .x_bf16 = 2, .x_stride_bf16 = 4096, .picks = 4, .pick_stride = 9, .out = 5, .out_slot_stride = 9, .rows = 2048, .top_k = 8, .limit = 7, .act_mode = 0, .out_f32 = true };
    const g = try geometry(Layer{}, sc, c);
    try std.testing.expectEqual(@as(usize, 2048 * 9), g.pairs);
    try std.testing.expectEqual(grouped.maxItems(g.pairs, 256, plan_tile), g.items);
    try std.testing.expect(g.items <= std.math.maxInt(u16));
    var missing_shared = c;
    missing_shared.pick_stride = 8;
    try std.testing.expectError(error.Tfq3Shape, geometry(Layer{}, sc, missing_shared));
    var too_many_rows = c;
    too_many_rows.rows += 1;
    try std.testing.expectError(error.Tfq3ScratchNotReserved, geometry(Layer{}, sc, too_many_rows));
    var short_xrot = sc;
    short_xrot.xrot_elems -= 1;
    try std.testing.expectError(error.Tfq3ScratchNotReserved, geometry(Layer{}, short_xrot, c));
    var short_act_rot = sc;
    short_act_rot.act_rot_elems -= 1;
    try std.testing.expectError(error.Tfq3ScratchNotReserved, geometry(Layer{}, short_act_rot, c));
    var misaligned_bf16 = c;
    misaligned_bf16.x_bf16 += 1;
    try std.testing.expectError(error.Tfq3Shape, geometry(Layer{}, sc, misaligned_bf16));
    var no_slots = c;
    no_slots.top_k = 0;
    try std.testing.expectError(error.Tfq3Shape, geometry(Layer{}, sc, no_slots));
}

test {
    _ = @import("tfq3_prompt_test.zig");
}
