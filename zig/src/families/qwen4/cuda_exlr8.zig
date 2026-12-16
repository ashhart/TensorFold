//! CUDA binding for the core EXLR8 arithmetic and Qwen4's existing route/activation/mix nodes.
const std = @import("std");
const ex = @import("core").exlr8;
const runtime = @import("exlr8_runtime.zig");
const routing = @import("cuda_experts.zig");
pub fn Experts(comptime C: type) type {
    return runtime.Experts(@import("cuda_storage.zig").Backend(C), Kernels(C));
}
fn Kernels(comptime C: type) type {
    return struct {
        module: C.Module,
        core: C.exlr8.Kernels,
        route_fn: C.Function,
        mix_fn: C.Function,
        jobs_fn: C.Function,
        const Self = @This();
        pub fn init(_: std.mem.Allocator, g: anytype) !Self {
            var mod = try C.Module.load(g.backend.driver, C.kernels.exlr8);
            errdefer mod.unload();
            return .{ .module = mod, .core = try C.exlr8.Kernels.resolve(mod), .route_fn = try g.activation.?.module.function("q4_route_ranked"), .mix_fn = try g.activation.?.module.function("q4_mix"), .jobs_fn = try g.activation.?.module.function("q4_exlr8_jobs") };
        }
        pub fn deinit(s: *Self) void {
            s.module.unload();
        }
        pub fn route(s: *Self, g: anytype, logits: anytype, ids: anytype, w: anytype, rows: usize) !void {
            try routing.dispatchRoute(C, s.route_fn, g.backend.stream, try routing.bind(logits, rows, 256, .bf16), try routing.bind(ids, rows, 8, .i32), try routing.bind(w, rows, 8, .bf16), rows);
        }
        pub fn mix(s: *Self, g: anytype, e: anytype, w: anytype, shared: anytype, gate: anytype, out: anytype, rows: usize) !void {
            try routing.dispatchMix(C, s.mix_fn, g.backend.stream, try routing.bind(e, rows, 8 * 2048, .bf16), try routing.bind(w, rows, 8, .bf16), try routing.bind(shared, rows, 2048, .bf16), try routing.bind(gate, rows, 1, .bf16), try routing.bind(out, rows, 2048, .bf16), rows, 2048);
        }
        pub fn jobs(s: *Self, g: anytype, l: anytype, b: anytype, ids: anytype, slots: usize) !void {
            const id = try routing.bind(ids, slots / 8, 8, .i32);
            var args: C.Args = .{};
            args.add(try l.descriptors.at(0));
            args.add(id.addr);
            inline for (.{ 4, 5, 6, 7, 8 }) |i| args.add(try b[i].at(0));
            args.add(@as(u32, @intCast(slots)));
            try C.launch.launch(s.jobs_fn, .{ .grid = .{ .x = @intCast((slots + 31) / 32) }, .block = .{ .x = 32 } }, g.backend.stream, &args);
        }
        pub fn rotate(s: *Self, g: anytype, x: anytype, l: anytype, r: anytype, a: ex.job.Rotate, blocks: usize, slots: usize, scales: ?C.DeviceBuffer) !void {
            try s.core.rotate(g.backend.stream, try x.buffer.at(x.offset), try l.signs.at(0), try l.halves.at(0), try r.buffer.at(r.offset), if (scales) |b| try b.at(0) else 0, a, blocks, slots);
        }
        pub fn project(s: *Self, g: anytype, l: anytype, b: anytype, x: anytype, y: anytype, down: bool, f32_out: bool, count: usize, x_stride: usize, y_stride: usize) !void {
            const a: ex.job.Rows = .{ .rows = 1, .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .y_f32 = @intFromBool(f32_out) };
            try s.core.project(g.backend.stream, try x.buffer.at(x.offset), try l.weights.at(0), try l.bases.at(0), try l.halves.at(0), try l.signs.at(0), try b[if (down) 5 else 4].at(0), count, a, try y.buffer.at(y.offset), try b[6].at(0), 1);
        }
        pub fn combine(s: *Self, g: anytype, l: anytype, b: anytype, y: anytype, a: ex.job.Combine) !void {
            try s.core.combine(g.backend.stream, try b[3].at(0), try b[9].at(0), try b[8].at(0), try l.halves.at(0), try l.signs.at(0), a, 16, try y.buffer.at(y.offset));
        }
    };
}
