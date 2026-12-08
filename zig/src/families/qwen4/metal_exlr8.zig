//! Metal binds the same core projection source and the same bounded schedule as CUDA.
const std = @import("std");
const ex = @import("core").exlr8;
const runtime = @import("exlr8_runtime.zig");
const routing = @import("metal_experts.zig");
pub const source = @embedFile("../../../kernels/metal/core/exlr8_codebooks.h") ++ @embedFile("../../../kernels/metal/core/exlr8_projection.metal");
pub const jobs_source = "#include <metal_stdlib>\nusing namespace metal;\n#define Q4_EXLR8_CONST device const\n#define Q4_EXLR8_WRITE device\n" ++ @embedFile("exlr8_jobs.h") ++ @embedFile("exlr8_jobs.metal");
pub fn Experts(comptime M: type) type {
    return runtime.Experts(@import("metal_storage.zig").Backend(M), Kernels(M));
}
fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        rotate_fn: M.Pipeline,
        project_fn: M.Pipeline,
        combine_fn: M.Pipeline,
        route_fn: M.Pipeline,
        mix_fn: M.Pipeline,
        jobs_fn: M.Pipeline,
        pub fn init(_: std.mem.Allocator, g: anytype) !Self {
            const lib = try M.Library.fromSource(g.backend.device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            const r = try M.Pipeline.init(g.backend.device, lib, "tf_exlr8_rotate", false);
            errdefer r.deinit();
            const p = try M.Pipeline.init(g.backend.device, lib, "tf_exlr8_project_1", false);
            errdefer p.deinit();
            const c = try M.Pipeline.init(g.backend.device, lib, "tf_exlr8_combine", false);
            errdefer c.deinit();
            if (r.simdWidth() != 32 or p.simdWidth() != 32 or c.simdWidth() != 32 or p.maxThreads() < 256) return error.UnsupportedExlr8Pipeline;
            const rl = try M.Library.fromSource(g.backend.device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
            defer rl.deinit();
            const rt = try M.Pipeline.init(g.backend.device, rl, "q4_route", false);
            errdefer rt.deinit();
            const mx = try M.Pipeline.init(g.backend.device, rl, "q4_mix", false);
            errdefer mx.deinit();
            const jl = try M.Library.fromSource(g.backend.device, jobs_source, M.CompileOptions.mlx());
            defer jl.deinit();
            const j = try M.Pipeline.init(g.backend.device, jl, "q4_exlr8_jobs", false);
            errdefer j.deinit();
            if (r.maxThreads() < 32 or c.maxThreads() < 32 or rt.maxThreads() < routing.dispatch.routeThreads().width or mx.maxThreads() < routing.dispatch.mixThreads().width or j.maxThreads() < 32) return error.Qwen4RouteThreadLimit;
            return .{ .rotate_fn = r, .project_fn = p, .combine_fn = c, .route_fn = rt, .mix_fn = mx, .jobs_fn = j };
        }
        pub fn deinit(s: *Self) void {
            inline for (.{ s.rotate_fn, s.project_fn, s.combine_fn, s.route_fn, s.mix_fn, s.jobs_fn }) |p| p.deinit();
        }
        fn checked(t: anytype, rows: usize, width: usize, kind: @import("arena.zig").Kind) !u32 {
            try @import("moe_quant.zig").shape(t, rows, width, kind);
            return t.allocatedElements(t.buffer.length());
        }
        pub fn route(s: *Self, g: anytype, logits: anytype, ids: anytype, w: anytype, rows: usize) !void {
            const a: routing.Route = .{ .width = 256, .top = 8, .rows = @intCast(rows), .logits = try checked(logits, rows, 256, .bf16), .picks = try checked(ids, rows, 8, .i32), .weights = try checked(w, rows, 8, .bf16) };
            const e = try g.backend.commands.?.encoder();
            e.setPipeline(s.route_fn);
            inline for (.{ logits, ids, w }, 0..) |t, i| e.setBuffer(t.buffer, t.offset, i);
            e.setValue(a, 3);
            const route_grid = routing.dispatch.routeGrid(rows);
            const route_threads = routing.dispatch.routeThreads();
            e.dispatchThreads(.{ .width = route_grid.width, .height = route_grid.height, .depth = route_grid.depth }, .{ .width = route_threads.width, .height = route_threads.height, .depth = route_threads.depth });
            e.barrier();
        }
        pub fn mix(s: *Self, g: anytype, experts: anytype, w: anytype, shared: anytype, gate: anytype, out: anytype, rows: usize) !void {
            const a: routing.Mix = .{ .width = 2048, .rows = @intCast(rows), .experts = try checked(experts, rows, 8 * 2048, .bf16), .weights = try checked(w, rows, 8, .bf16), .shared = try checked(shared, rows, 2048, .bf16), .gate = try checked(gate, rows, 1, .bf16), .out = try checked(out, rows, 2048, .bf16) };
            const e = try g.backend.commands.?.encoder();
            e.setPipeline(s.mix_fn);
            inline for (.{ experts, w, shared, gate, out }, 0..) |t, i| e.setBuffer(t.buffer, t.offset, i);
            e.setValue(a, 5);
            e.dispatchThreads(.{ .width = 2048, .height = rows }, .{ .width = 128 });
            e.barrier();
        }
        pub fn jobs(s: *Self, g: anytype, l: anytype, b: anytype, ids: anytype, slots: usize) !void {
            _ = try checked(ids, slots / 8, 8, .i32);
            const e = try g.backend.commands.?.encoder();
            e.setPipeline(s.jobs_fn);
            e.setBuffer(l.descriptors, 0, 0);
            e.setBuffer(ids.buffer, ids.offset, 1);
            inline for (.{ 4, 5, 6, 7, 8 }, 2..) |j, i| e.setBuffer(b[j], 0, i);
            e.setValue(@as(u32, @intCast(slots)), 7);
            e.dispatchThreads(.{ .width = slots }, .{ .width = 32 });
            e.barrier();
        }
        pub fn rotate(s: *Self, g: anytype, x: anytype, l: anytype, r: anytype, a: ex.job.Rotate, blocks: usize, slots: usize, scales: ?M.Buffer) !void {
            const e = try g.backend.commands.?.encoder();
            e.setPipeline(s.rotate_fn);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(l.signs, 0, 1);
            e.setBuffer(l.halves, 0, 2);
            e.setValue(a, 3);
            e.setBuffer(r.buffer, r.offset, 4);
            e.setBuffer(scales orelse r.buffer, 0, 5);
            e.dispatchGroups(.{ .width = blocks, .height = a.rows, .depth = slots }, .{ .width = 32 });
            e.barrier();
        }
        pub fn project(s: *Self, g: anytype, l: anytype, b: anytype, x: anytype, y: anytype, down: bool, f32_out: bool, count: usize, x_stride: usize, y_stride: usize) !void {
            const a: ex.job.Rows = .{ .rows = 1, .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(f32_out) };
            const e = try g.backend.commands.?.encoder();
            e.setPipeline(s.project_fn);
            e.setBuffer(x.buffer, x.offset, 0);
            inline for (.{ l.weights, l.bases, l.halves, l.signs, b[if (down) 5 else 4] }, 1..) |v, i| e.setBuffer(v, 0, i);
            e.setValue(a, 6);
            e.setBuffer(y.buffer, y.offset, 7);
            e.setBuffer(b[6], 0, 8);
            e.dispatchGroups(.{ .width = count }, .{ .width = 256 });
            e.barrier();
        }
        pub fn combine(s: *Self, g: anytype, l: anytype, b: anytype, y: anytype, a: ex.job.Combine) !void {
            const e = try g.backend.commands.?.encoder();
            e.setPipeline(s.combine_fn);
            inline for (.{ b[3], b[9], b[8], l.halves, l.signs }, 0..) |v, i| e.setBuffer(v, 0, i);
            e.setValue(a, 5);
            e.setBuffer(y.buffer, y.offset, 6);
            e.dispatchGroups(.{ .width = 16, .height = a.rows }, .{ .width = 32 });
            e.barrier();
        }
    };
}
