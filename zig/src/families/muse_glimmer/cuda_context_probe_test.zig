//! Fake CUDA launch boundary for real DFlash-2 encoding, with sparse FP32 group-sum cancellation witnesses.
const std = @import("std");
const cuda = @import("cuda");
const ref = @import("cuda_ref.zig");

pub const Id = enum(usize) { gemm = 1, gemm_m64, qkvg, qkvg_m64, reduce, qkvg_reduce, norm, ring };
pub const Selection = struct { id: Id, splits: u32, rows: u32 };
const Packet = struct { id: Id, rows: u32, args: [21]u64 = @splat(0) };
const Graph = struct { packets: [8]Packet = undefined, len: usize = 0 };

pub const Probe = struct {
    pub const hidden = 4096;
    pub const chunk = 4096;
    pub const taps_base = 0x100000;
    drv: cuda.Driver = undefined,
    positions: [chunk]i64 = undefined,
    raw: [chunk]u16 = undefined,
    norm: [chunk]u16 = undefined,
    keys: [chunk]u16 = undefined,
    values: [chunk]u16 = undefined,
    ring_k: [2 * chunk]u16 = @splat(0),
    ring_v: [2 * chunk]u16 = @splat(0),
    selections: [8]Selection = undefined,
    nsel: usize = 0,
    captured: Graph = .{},
    capturing: bool = false,
    live_graphs: usize = 0,
    var active: *Probe = undefined;

    pub fn init(p: *Probe) void {
        active = p;
        p.drv.func_name = null;
        p.drv.api.cuLaunchKernel = launch;
        p.drv.api.cuStreamBeginCapture_v2 = begin;
        p.drv.api.cuStreamEndCapture = end;
        p.drv.api.cuStreamIsCapturing = status;
        p.drv.api.cuGraphInstantiateWithFlags = instantiate;
        p.drv.api.cuGraphLaunch = replay;
        p.drv.api.cuGraphDestroy = destroy;
        p.drv.api.cuGraphExecDestroy = destroyExec;
    }

    pub fn function(p: *Probe, id: Id) cuda.Function {
        return .{ .d = &p.drv, .handle = @ptrFromInt(@backingInt(id)) };
    }

    fn val(comptime T: type, args: [*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(args[i].?))).*;
    }

    fn wide(id: Id, i: usize) bool {
        return switch (id) {
            .gemm, .gemm_m64 => i < 4,
            .qkvg, .qkvg_m64 => i < 4 or (i >= 5 and i <= 7) or (i >= 9 and i <= 11) or (i >= 13 and i <= 15) or (id == .qkvg and i == 17),
            .reduce => i < 3,
            .qkvg_reduce => i < 2 or i == 3 or i == 5 or i == 7,
            .norm => i == 0 or i == 2 or i == 3,
            .ring => i < 8,
        };
    }

    fn count(id: Id) usize {
        return switch (id) {
            .gemm, .gemm_m64 => 9,
            .qkvg => 21,
            .qkvg_m64 => 19,
            .reduce => 5,
            .qkvg_reduce => 11,
            .norm => 8,
            .ring => 16,
        };
    }

    fn launch(f: cuda.abi.Function, gx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const p = active;
        var packet: Packet = .{ .id = @fromBackingInt(@intCast(@intFromPtr(f))), .rows = gx };
        for (0..count(packet.id)) |i| packet.args[i] = if (wide(packet.id, i)) val(u64, args.?, i) else val(u32, args.?, i);
        if (p.capturing) {
            p.captured.packets[p.captured.len] = packet;
            p.captured.len += 1;
        } else p.execute(packet);
        return 0;
    }

    pub fn dot(scale: f32, splits: u32) f32 {
        // Six nonzero BF16 products in 256-wide K groups 0,1,2,4,5,6 of a 4096-wide projection.
        const groups = [_]usize{ 0, 1, 2, 4, 5, 6 };
        const products = [_]f32{ 1, 1, -1, -1, -0x1p-24, 0x1p-23 };
        var total: f32 = 0;
        for (0..splits) |s| {
            var partial: f32 = 0;
            for (groups, products) |g, v| if (g >= s * 16 / splits and g < (s + 1) * 16 / splits) {
                partial = @mulAdd(f32, scale, v, partial);
            };
            total += partial;
        }
        return total;
    }

    fn execute(p: *Probe, packet: Packet) void {
        const a = packet.args;
        const id = packet.id;
        const splits: u32 = @intCast(switch (id) {
            .gemm => a[8],
            .qkvg => a[20],
            .reduce => a[3],
            .qkvg_reduce => a[10],
            else => 1,
        });
        const rows: u32 = @intCast(switch (id) {
            .gemm, .gemm_m64 => a[4],
            .qkvg => a[18],
            .qkvg_m64 => a[17],
            .reduce => a[2] / hidden,
            .qkvg_reduce => a[9],
            .norm => packet.rows,
            .ring => a[8],
        });
        p.selections[p.nsel] = .{ .id = id, .splits = splits, .rows = rows };
        p.nsel += 1;
        switch (id) {
            .gemm, .gemm_m64 => {
                const off = (a[0] - taps_base) / (hidden * 2);
                for (0..@intCast(a[4])) |r| {
                    const scale: f32 = @floatFromInt(1 + (off + r) % 7);
                    p.raw[r] = ref.f32ToBf16(dot(scale, splits));
                }
            },
            .norm => {
                // FC columns are identical; the exact power-of-two width makes the square sum H*x*x.
                for (p.raw[0..packet.rows], 0..) |v, r| {
                    const x = ref.bf16ToF32(v);
                    p.norm[r] = ref.f32ToBf16(x * (1.0 / @sqrt(x * x + 1e-5)));
                }
            },
            .qkvg, .qkvg_m64 => {
                for (0..@intCast(rows)) |r| {
                    const v = ref.f32ToBf16(dot(ref.bf16ToF32(p.norm[r]), splits));
                    p.keys[r] = v;
                    p.values[r] = v;
                }
            },
            .ring => {
                const pos: [*]const i64 = @ptrFromInt(a[7]);
                const slot = a[11];
                for (0..@intCast(a[8])) |r| {
                    const ix = slot * chunk + @as(usize, @intCast(pos[r])) % chunk;
                    p.ring_k[ix] = p.keys[r];
                    p.ring_v[ix] = p.values[r];
                }
            },
            .reduce, .qkvg_reduce => {}, // dot already includes the same ordered FP32 partial reduction.
        }
    }

    fn begin(_: cuda.abi.Stream, _: cuda.abi.CaptureMode) callconv(.c) cuda.abi.Result {
        active.capturing = true;
        active.captured.len = 0;
        return 0;
    }
    fn end(_: cuda.abi.Stream, out: *cuda.abi.Graph) callconv(.c) cuda.abi.Result {
        active.capturing = false;
        const g = std.testing.allocator.create(Graph) catch return 2;
        g.* = active.captured;
        active.live_graphs += 1;
        out.* = @ptrCast(g);
        return 0;
    }
    fn status(_: cuda.abi.Stream, out: *cuda.abi.CaptureStatus) callconv(.c) cuda.abi.Result {
        out.* = if (active.capturing) .active else .none;
        return 0;
    }
    fn instantiate(out: *cuda.abi.GraphExec, src: cuda.abi.Graph, _: u64) callconv(.c) cuda.abi.Result {
        const g = std.testing.allocator.create(Graph) catch return 2;
        g.* = @as(*Graph, @ptrCast(@alignCast(src.?))).*;
        active.live_graphs += 1;
        out.* = @ptrCast(g);
        return 0;
    }
    fn replay(g: cuda.abi.GraphExec, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const graph: *Graph = @ptrCast(@alignCast(g.?));
        for (graph.packets[0..graph.len]) |packet| active.execute(packet);
        return 0;
    }
    fn destroyExec(g: cuda.abi.GraphExec) callconv(.c) cuda.abi.Result {
        return destroy(@ptrCast(g));
    }
    fn destroy(g: cuda.abi.Graph) callconv(.c) cuda.abi.Result {
        std.testing.allocator.destroy(@as(*Graph, @ptrCast(@alignCast(g.?))));
        active.live_graphs -= 1;
        return 0;
    }
};
