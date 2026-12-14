const std = @import("std");
const moe_quant = @import("moe_quant.zig");
const arena = @import("arena.zig");
/// Single source of truth for the route/mix Metal dispatch geometry, re-exported for contract tests.
pub const dispatch = @import("moe_route_dispatch.zig");

// These scalar fields mirror the constant buffers in moe_route.metal.
pub const Route = extern struct { width: u32, top: u32, rows: u32, logits: u32, picks: u32, weights: u32 };
pub const Mix = extern struct { width: u32, rows: u32, experts: u32, weights: u32, shared: u32, gate: u32, out: u32 };

pub fn checked(t: anytype, rows: usize, width: usize, kind: arena.Kind) !u32 {
    try moe_quant.shape(t, rows, width, kind);
    return t.allocatedElements(t.buffer.length());
}

pub fn Experts(comptime M: type, comptime T: type, comptime Store: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        tables: M.Buffer,
        moe: T.MoePipelines,
        route: M.Pipeline,
        mix: M.Pipeline,
        layers: std.ArrayList(Store.OwnedMoeLayer) = .empty,
        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, g: anytype, _: usize, problem: *@import("config.zig").Problem) !Self {
            try moe_quant.geometry(g.c);
            const device = g.backend.device;
            const lib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
            defer lib.deinit();
            const tables = Store.loadTables(a, io, device, dir) catch |err| return moe_quant.fileError(problem, "pw_v5_tables.bin", err);
            errdefer tables.deinit();
            var moe = try T.MoePipelines.load(device);
            errdefer moe.deinit();
            const route = try M.Pipeline.init(device, lib, "q4_route", false);
            errdefer route.deinit();
            const mix = try M.Pipeline.init(device, lib, "q4_mix", false);
            errdefer mix.deinit();
            // forward dispatches route one 32-lane group a row and mix 128
            if (route.maxThreads() < dispatch.routeThreads().width or mix.maxThreads() < dispatch.mixThreads().width) return error.Qwen4RouteThreadLimit;
            var out: Self = .{ .a = a, .tables = tables, .moe = moe, .route = route, .mix = mix };
            errdefer out.dropLayers();
            try out.layers.ensureTotalCapacity(a, g.c.layers);
            for (0..g.c.layers) |i| {
                var name_buf: [48]u8 = undefined;
                const name = try moe_quant.shardName(&name_buf, i);
                const path = try std.fs.path.join(a, &.{ dir, name });
                defer a.free(path);
                out.layers.appendAssumeCapacity(Store.loadMoeLayerRank(a, io, device, path, tables, @intCast(g.c.experts), @intCast(g.c.hidden), @intCast(g.c.intermediate), 1, 0) catch |err| return moe_quant.fileError(problem, name, err));
            }
            return out;
        }
        fn dropLayers(s: *Self) void {
            for (s.layers.items) |*l| l.deinit();
            s.layers.deinit(s.a);
        }
        pub fn deinit(s: *Self) void {
            s.dropLayers();
            s.route.deinit();
            s.mix.deinit();
            s.moe.deinit();
            s.tables.deinit();
        }
        fn ref(t: anytype) T.Ref {
            return .{ .buf = t.buffer, .off = t.offset };
        }
        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            const hidden = g.c.hidden;
            const top = g.c.top_k;
            if (layer >= s.layers.items.len) return error.Qwen4RouterShape;
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(acts, rows, try std.math.mul(usize, top, g.c.intermediate), .bf16);
            const route: Route = .{
                .width = @intCast(g.c.experts),
                .top = @intCast(top),
                .rows = @intCast(rows),
                .logits = try checked(logits, rows, g.c.experts, .bf16),
                .picks = try checked(picks, rows, top, .i32),
                .weights = try checked(weights, rows, top, .bf16),
            };
            const mix: Mix = .{
                .width = @intCast(hidden),
                .rows = route.rows,
                .experts = try checked(expert_out, rows, try std.math.mul(usize, top, hidden), .bf16),
                .weights = route.weights,
                .shared = try checked(shared, rows, hidden, .bf16),
                .gate = try checked(shared_gate, rows, 1, .bf16),
                .out = try checked(y, rows, hidden, .bf16),
            };
            const enc = try g.backend.commands.?.encoder();
            enc.setPipeline(s.route);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&route), 3);
            const route_grid = dispatch.routeGrid(rows);
            const route_threads = dispatch.routeThreads();
            enc.dispatchThreads(.{ .width = route_grid.width, .height = route_grid.height, .depth = route_grid.depth }, .{ .width = route_threads.width, .height = route_threads.height, .depth = route_threads.depth });
            enc.barrier();
            try T.encodeMoe(&s.moe, enc, s.layers.items[layer].layer, ref(x), @intCast(x.width), ref(picks), route.top, ref(acts), ref(expert_out), route.top, route.rows, route.top, .swiglu_plain, 0, 0, false, false, false);
            enc.barrier();
            enc.setPipeline(s.mix);
            inline for (.{ expert_out, weights, shared, shared_gate, y }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&mix), 5);
            const mix_grid = dispatch.mixGrid(x.width, rows);
            const mix_threads = dispatch.mixThreads();
            enc.dispatchThreads(.{ .width = mix_grid.width, .height = mix_grid.height, .depth = mix_grid.depth }, .{ .width = mix_threads.width, .height = mix_threads.height, .depth = mix_threads.depth });
            enc.barrier();
        }

        pub fn forwardRoutedOnly(s: *Self, g: anytype, layer: usize, x: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            const hidden = g.c.hidden;
            const top = g.c.top_k;
            if (layer >= s.layers.items.len or rows == 0) return error.Qwen4RouterShape;
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(picks, rows, top, .i32);
            _ = try checked(weights, rows, top, .bf16);
            _ = try checked(acts, rows, try std.math.mul(usize, top, g.c.intermediate), .bf16);
            _ = try checked(expert_out, rows, try std.math.mul(usize, top, hidden), .bf16);
            _ = try checked(y, rows, hidden, .bf16);
            const enc = try g.backend.commands.?.encoder();
            try T.encodeMoe(&s.moe, enc, s.layers.items[layer].layer, ref(x), @intCast(x.width), ref(picks), @intCast(top), ref(acts), ref(expert_out), @intCast(top), @intCast(rows), @intCast(top), .swiglu_plain, 0, 0, false, false, false);
            enc.barrier();
            try @import("metal_gpu_hc_cascade.zig").encodeRoutedMix(g, rows, hidden, top, expert_out, weights, y, false);
        }
    };
}
