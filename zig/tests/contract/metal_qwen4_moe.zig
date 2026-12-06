//! Dispatch the serving router and gated mixer with guarded device buffers.
const std = @import("std");
const metal = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const common = family.moe_contract;
const rig = @import("rig.zig");
const Backend = struct {
    pub const name = "metal";
    pub const Rig = rig.Rig;
    pipe: metal.Pipeline,
    buffers: [5]rig.Ref = undefined,

    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture) !void {
        switch (f) {
            .route => |v| {
                b.buffers[0] = try r.input(std.mem.sliceAsBytes(v.logits));
                b.buffers[1] = try r.output(v.ids.len * 4);
                b.buffers[2] = try r.output(v.ids.len * 2);
            },
            .mix => |v| {
                for ([_][]const u16{ v.values, v.weights, v.shared, v.gate }, 0..) |input, i| b.buffers[i] = try r.input(std.mem.sliceAsBytes(input));
                b.buffers[4] = try r.output(v.shared.len * 2);
            },
        }
    }

    pub fn launch(b: *@This(), r: *Rig, kind: common.Kind, shape: ct.spec.Shape, control: common.Control, repeat: u32) !void {
        const grid = if (kind == .mix) family.metal_experts.dispatch.mixGrid(shape.n, shape.rows) else family.metal_experts.dispatch.routeGrid(shape.rows);
        try b.dispatch(r, kind, shape, control, repeat, .{ .width = grid.width, .height = grid.height, .depth = grid.depth });
    }

    fn elements(b: *@This(), index: usize, bytes: usize) u32 {
        const ref = b.buffers[index];
        return @intCast(@divExact(ref.buf.length() - ref.off - rig.guard, bytes));
    }

    fn dispatch(b: *@This(), r: *Rig, kind: common.Kind, shape: ct.spec.Shape, control: common.Control, repeat: u32, grid: metal.Size) !void {
        const pass = r.begin();
        const e = pass.e;
        e.setPipeline(b.pipe);
        for (b.buffers[0..if (kind == .mix) @as(usize, 5) else 3], 0..) |v, i| e.setBuffer(v.buf, v.off, i);
        if (control == .bad_repeat) family.metal_control.bind(e, repeat);
        const threads = if (kind == .mix) family.metal_experts.dispatch.mixThreads() else family.metal_experts.dispatch.routeThreads();
        if (kind == .mix) {
            const dims: family.metal_experts.Mix = .{
                .width = @intCast(shape.n),
                .rows = @intCast(shape.rows),
                .experts = b.elements(0, 2),
                .weights = b.elements(1, 2),
                .shared = b.elements(2, 2),
                .gate = b.elements(3, 2),
                .out = b.elements(4, 2),
            };
            e.setBytes(std.mem.asBytes(&dims), 5);
            e.dispatchThreads(grid, .{ .width = threads.width, .height = threads.height, .depth = threads.depth });
        } else {
            const dims: family.metal_experts.Route = .{
                .width = @intCast(shape.n),
                .top = @intCast(shape.k),
                .rows = @intCast(shape.rows),
                .logits = b.elements(0, 2),
                .picks = b.elements(1, 4),
                .weights = b.elements(2, 2),
            };
            e.setBytes(std.mem.asBytes(&dims), 3);
            e.dispatchThreads(grid, .{ .width = threads.width, .height = threads.height, .depth = threads.depth });
        }
        try r.finish(pass);
    }
};

/// Shorten each bound payload in turn, then oversize each grid axis with complete payloads.
fn rejectInvalidDispatches(r: *rig.Rig, pipe: metal.Pipeline, comptime kind: common.Kind) !void {
    const rows = 2;
    const width = if (kind == .route) common.experts else 3;
    const slots = rows * common.top;
    const sizes = if (kind == .route) [_]usize{ rows * width, slots, slots } else [_]usize{ slots * width, slots, rows * width, rows, rows * width };
    const zeros: [rows * common.experts * 2]u8 = @splat(0);
    for (0..sizes.len + 3) |fault| {
        defer r.reset();
        var b: Backend = .{ .pipe = pipe };
        for (sizes, 0..) |count, i| {
            const bytes: usize = if (kind == .route and i == 1) 4 else 2;
            const len = (count - @intFromBool(i == fault)) * bytes;
            const output = if (kind == .route) i > 0 else i == 4;
            b.buffers[i] = if (output) try r.output(len) else try r.input(zeros[0..len]);
        }
        const base_grid = if (kind == .mix) family.metal_experts.dispatch.mixGrid(width, rows) else family.metal_experts.dispatch.routeGrid(rows);
        var grid: metal.Size = .{ .width = base_grid.width, .height = base_grid.height, .depth = base_grid.depth };
        if (fault == sizes.len) grid.width += 1;
        if (fault == sizes.len + 1) grid.height += 1;
        if (fault == sizes.len + 2) grid.depth += 1;
        try b.dispatch(r, kind, .{ .n = width, .rows = rows, .k = common.top }, .production, 0, grid);
        for (try r.outputBytes()) |byte| if (byte != 0xff) return error.Qwen4InvalidDispatchWroteOutput;
        for (try r.inputBytes()) |byte| if (byte != 0) return error.Qwen4InvalidDispatchWroteInput;
        if (!try r.intact()) return error.Qwen4InvalidDispatchGuard;
    }
}
const Case = common.Case(ct, Backend);
pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [10]Case = undefined,
    made: usize = 0,
    pub fn create(a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, out: *std.ArrayList(ct.gates.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        inline for (std.enums.values(common.Control)) |control| {
            const source = try family.limits_sources.moe(a, @backingInt(control));
            defer a.free(source);
            const lib = try metal.Library.fromSource(device, source, metal.CompileOptions.mlx());
            defer lib.deinit();
            inline for (std.enums.values(common.Kind)) |kind| {
                const pipe = try metal.Pipeline.init(device, lib, "q4_" ++ @tagName(kind), false);
                const case = &s.cases[s.made];
                case.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .pipe = pipe }, .kind = kind, .control = control };
                s.made += 1;
                if (control == .production) try rejectInvalidDispatches(&case.rig, pipe, kind);
                const k = case.kernel();
                if (only == null or std.mem.indexOf(u8, k.spec.name, only.?) != null) try out.append(a, k);
            }
        }
        return s;
    }
    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*x| {
            x.deinit();
            x.backend.pipe.deinit();
        }
        s.a.destroy(s);
    }
};
