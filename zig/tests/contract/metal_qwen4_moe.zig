//! Dispatch the serving router, the one-threadgroup router and the gated mixer with guarded device buffers.
const std = @import("std");
const metal = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const common = family.moe_contract;
const rig = @import("rig.zig");
/// `group`: q4_route_group, one 1024-thread group a row, held to q4_route's contract.
fn Backend(comptime group: bool) type {
    return struct {
        pub const name = if (group) "metal group" else "metal";
        pub const Rig = rig.Rig;
        pipe: metal.Pipeline,
        expert_bytes: usize = 2,
        buffers: [5]rig.Ref = undefined,
        threads: usize = 1024,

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
            const grid: metal.Size = if (kind == .mix) blk: {
                const g = family.metal_experts.dispatch.mixGrid(shape.n, shape.rows);
                break :blk .{ .width = g.width, .height = g.height, .depth = g.depth };
            } else if (group) .{ .width = shape.rows } else blk: {
                const g = family.metal_experts.dispatch.routeGrid(shape.rows);
                break :blk .{ .width = g.width, .height = g.height, .depth = g.depth };
            };
            b.threads = 1024;
            try b.dispatch(r, kind, shape, control, repeat, grid);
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
            if (kind == .mix) {
                const dims: family.metal_experts.Mix = .{
                    .width = @intCast(shape.n),
                    .rows = @intCast(shape.rows),
                    .experts = b.elements(0, b.expert_bytes),
                    .weights = b.elements(1, 2),
                    .shared = b.elements(2, 2),
                    .gate = b.elements(3, 2),
                    .out = b.elements(4, 2),
                };
                e.setBytes(std.mem.asBytes(&dims), 5);
                const threads = family.metal_experts.dispatch.mixThreads();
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
                if (group) e.dispatchGroups(grid, .{ .width = b.threads }) else {
                    const threads = family.metal_experts.dispatch.routeThreads();
                    e.dispatchThreads(grid, .{ .width = threads.width, .height = threads.height, .depth = threads.depth });
                }
            }
            try r.finish(pass);
        }
    };
}

/// Shorten each bound payload in turn, then oversize each grid axis with complete payloads.
fn rejectInvalidDispatches(r: *rig.Rig, pipe: metal.Pipeline, comptime kind: common.Kind, comptime group: bool) !void {
    const rows = 2;
    const width = if (kind == .route) common.experts else 3;
    const slots = rows * common.top;
    const sizes = if (kind == .route) [_]usize{ rows * width, slots, slots } else [_]usize{ slots * width, slots, rows * width, rows, rows * width };
    const zeros: [rows * common.experts * 2]u8 = @splat(0);
    for (0..sizes.len + 3 + @intFromBool(group)) |fault| {
        defer r.reset();
        var b: Backend(group) = .{ .pipe = pipe };
        for (sizes, 0..) |count, i| {
            const bytes: usize = if (kind == .route and i == 1) 4 else 2;
            const len = (count - @intFromBool(i == fault)) * bytes;
            const output = if (kind == .route) i > 0 else i == 4;
            b.buffers[i] = if (output) try r.output(len) else try r.input(zeros[0..len]);
        }
        var grid: metal.Size = if (kind == .mix) blk: {
            const g = family.metal_experts.dispatch.mixGrid(width, rows);
            break :blk .{ .width = g.width, .height = g.height, .depth = g.depth };
        } else if (group) .{ .width = rows } else blk: {
            const g = family.metal_experts.dispatch.routeGrid(rows);
            break :blk .{ .width = g.width, .height = g.height, .depth = g.depth };
        };
        if (fault == sizes.len) grid.width += 1;
        if (fault == sizes.len + 1) grid.height += 1;
        if (fault == sizes.len + 2) grid.depth += 1;
        b.threads = if (fault == sizes.len + 3) 512 else 1024;
        try b.dispatch(r, kind, .{ .n = width, .rows = rows, .k = common.top }, .production, 0, grid);
        for (try r.outputBytes()) |byte| if (byte != 0xff) return error.Qwen4InvalidDispatchWroteOutput;
        for (try r.inputBytes()) |byte| if (byte != 0) return error.Qwen4InvalidDispatchWroteInput;
        if (!try r.intact()) return error.Qwen4InvalidDispatchGuard;
    }
}
const Case = common.Case(ct, Backend(false));
const GroupCase = common.Case(ct, Backend(true));
const Exl3Case = @import("metal_qwen4_exl3_mix.zig").Case(Backend(false));
pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [10]Case = undefined,
    made: usize = 0,
    groups: [5]GroupCase = undefined,
    grouped: usize = 0,
    exl3: [5]Exl3Case = undefined,
    exl3_made: usize = 0,
    pub fn create(a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, out: *std.ArrayList(ct.gates.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        inline for (std.enums.values(common.Control)) |control| {
            const source = try family.limits_sources.moe(a, @backingInt(control));
            defer a.free(source);
            const lib = try metal.Library.fromSource(device, source, metal.CompileOptions.mlx());
            defer lib.deinit();
            const label = "metal Qwen4 MoE q4_mix_exl3 " ++ @tagName(control);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const case = &s.exl3[s.exl3_made];
                const pipe = try metal.Pipeline.init(device, lib, "q4_mix_exl3", false);
                case.* = .{ .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .pipe = pipe, .expert_bytes = 4 }, .control = control };
                s.exl3_made += 1;
                try out.append(a, case.kernel(label));
            }
            inline for (std.enums.values(common.Kind)) |kind| {
                const pipe = try metal.Pipeline.init(device, lib, "q4_" ++ @tagName(kind), false);
                const case = &s.cases[s.made];
                case.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .pipe = pipe }, .kind = kind, .control = control };
                s.made += 1;
                if (control == .production) try rejectInvalidDispatches(&case.rig, pipe, kind, false);
                const k = case.kernel();
                if (only == null or std.mem.indexOf(u8, k.spec.name, only.?) != null) try out.append(a, k);
            }
            // The runtime group library: the same router source with q4_route_group and the check kernels after it.
            const text = try family.limits_sources.moeGroup(a, @backingInt(control));
            defer a.free(text);
            const group_lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer group_lib.deinit();
            const pipe = try metal.Pipeline.init(device, group_lib, "q4_route_group", false);
            const case = &s.groups[s.grouped];
            case.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .pipe = pipe }, .kind = .route, .control = control };
            s.grouped += 1;
            if (control == .production) try rejectInvalidDispatches(&case.rig, pipe, .route, true);
            const k = case.kernel();
            if (only == null or std.mem.indexOf(u8, k.spec.name, only.?) != null) try out.append(a, k);
        }
        return s;
    }
    pub fn destroy(s: *Suite) void {
        for (s.exl3[0..s.exl3_made]) |*x| x.deinit();
        for (s.cases[0..s.made]) |*x| {
            x.deinit();
            x.backend.pipe.deinit();
        }
        for (s.groups[0..s.grouped]) |*x| {
            x.deinit();
            x.backend.pipe.deinit();
        }
        s.a.destroy(s);
    }
};
