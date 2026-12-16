const std = @import("std");
const moe_quant = @import("moe_quant.zig");
const arena = @import("arena.zig");

pub const Binding = struct { addr: u64, elements: u32 };

pub fn bind(t: anytype, rows: usize, width: usize, kind: arena.Kind) !Binding {
    try moe_quant.shape(t, rows, width, kind);
    const elements = try t.allocatedElements(t.buffer.len);
    return .{ .addr = try t.buffer.at(t.offset), .elements = elements };
}

pub fn dispatchRoute(comptime C: type, f: C.Function, stream: C.Stream, scores: Binding, ids: Binding, weights: Binding, rows: usize) !void {
    var args: C.Args = .{};
    inline for (.{ scores, ids, weights }) |t| args.add(t.addr);
    try C.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &args);
}

pub fn dispatchMix(comptime C: type, f: C.Function, stream: C.Stream, experts: Binding, weights: Binding, shared: Binding, gate: Binding, out: Binding, rows: usize, width: usize) !void {
    var args: C.Args = .{};
    inline for (.{ experts, weights, shared, gate, out }) |t| args.add(t.addr);
    args.add(@as(u32, @intCast(width)));
    try C.launch.launch(f, .{ .grid = .{ .x = @intCast((width + 127) / 128), .y = @intCast(rows) }, .block = .{ .x = 128 } }, stream, &args);
}

pub fn Experts(comptime C: type) type {
    const T = C.tfq5;
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        tables: T.UploadedTables,
        kernels: T.Kernels,
        route: C.Function,
        mix: C.Function,
        layers: std.ArrayList(T.OwnedMoeLayer) = .empty,
        prompt: ?Prompt = null,

        const layout = @import("cuda_safetensors_experts.zig").planLayout;
        const Prompt = struct {
            kernels: C.tfq5_prompt.Grouped,
            module: C.Module,
            router: C.grouped.Router,
            buffer: C.DeviceBuffer,
            plan: C.grouped.Plan,
            scratch: u64,
            bytes: usize,
            rows: usize,
        };

        fn grouped(rows: usize) bool {
            return rows >= 32;
        }

        pub fn scratchBytes(c: *const @import("config.zig").Config, rows: usize) !usize {
            if (!grouped(rows)) return 0;
            const plan = try layout(rows, c.experts, C.grouped.small);
            const pairs = try std.math.mul(usize, rows, c.top_k);
            // Only the fp32 gate/up sums: the grouped pass writes its bf16 activations into the arena's expert acts.
            const bytes = try std.math.mul(usize, pairs, C.tfq5_prompt.sumFloats(@intCast(c.intermediate)) * 4);
            return std.math.add(usize, plan.total, bytes);
        }

        fn loadPrompt(s: *Self, d: anytype, c: anytype, rows: usize) !Prompt {
            const pl = try layout(rows, c.experts, C.grouped.small);
            const total = try scratchBytes(c, rows);
            var module = try C.Module.load(d, C.kernels.experts);
            errdefer module.unload();
            var buffer = try C.DeviceBuffer.alloc(d, total);
            errdefer buffer.free();
            return .{
                .kernels = try C.tfq5_prompt.Grouped.init(s.kernels.mod),
                .module = module,
                .router = try C.grouped.Router.resolve(module),
                .buffer = buffer,
                .plan = .{
                    .members = try buffer.at(pl.members),
                    .items = try buffer.at(pl.items),
                    .counts = try buffer.at(pl.counts),
                    .rank = if (pl.wide) try buffer.at(pl.rank) else 0,
                    .hist = if (pl.wide) try buffer.at(pl.hist) else 0,
                },
                .scratch = try buffer.at(pl.total),
                .bytes = total - pl.total,
                .rows = rows,
            };
        }

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, g: anytype, rows: usize, problem: *@import("config.zig").Problem) !Self {
            try moe_quant.geometry(g.c);
            const d = g.backend.driver;
            var tables = T.uploadTables(a, io, d, dir) catch |err| return moe_quant.fileError(problem, "pw_v5_tables.bin", err);
            errdefer tables.deinit();
            var kernels = try T.Kernels.load(d);
            errdefer kernels.unload();
            var out: Self = .{ .a = a, .tables = tables, .kernels = kernels, .route = try g.activation.?.module.function("q4_route_ranked"), .mix = try g.activation.?.module.function("q4_mix") };
            errdefer out.dropLayers();
            try out.layers.ensureTotalCapacity(a, g.c.layers);
            for (0..g.c.layers) |i| {
                var buf: [48]u8 = undefined;
                const name = try moe_quant.shardName(&buf, i);
                out.layers.appendAssumeCapacity(T.uploadMoeLayerSlice(a, io, d, tables, dir, i, @intCast(g.c.experts), @intCast(g.c.hidden), @intCast(g.c.intermediate), 1, 0) catch |err| return moe_quant.fileError(problem, name, err));
            }
            if (grouped(rows)) out.prompt = try out.loadPrompt(d, g.c, rows);
            return out;
        }
        fn dropLayers(s: *Self) void {
            for (s.layers.items) |*l| l.deinit();
            s.layers.deinit(s.a);
        }
        pub fn deinit(s: *Self) void {
            if (s.prompt) |*prompt| {
                prompt.buffer.free();
                prompt.module.unload();
            }
            s.dropLayers();
            s.kernels.unload();
            s.tables.deinit();
        }
        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            const width = g.c.hidden;
            const top: u32 = @intCast(g.c.top_k);
            if (layer >= s.layers.items.len) return error.Qwen4RouterShape;
            const in = try bind(x, rows, width, .bf16);
            const scores = try bind(logits, rows, moe_quant.experts, .bf16);
            const ids = try bind(picks, rows, top, .i32);
            const w = try bind(weights, rows, top, .bf16);
            const gate = try bind(shared_gate, rows, 1, .bf16);
            const residual = try bind(shared, rows, width, .bf16);
            const scratch = try bind(acts, rows, try std.math.mul(usize, top, g.c.intermediate), .bf16);
            const experts = try bind(expert_out, rows, try std.math.mul(usize, top, width), .bf16);
            const out = try bind(y, rows, width, .bf16);
            const stream = g.backend.stream;
            try dispatchRoute(C, s.route, stream, scores, ids, w, rows);
            if (s.prompt) |prompt| if (grouped(rows)) {
                if (rows > prompt.rows) return error.Qwen4RouterShape;
                const pass: C.tfq5_prompt.Pass = .{
                    .x = in.addr,
                    .x_stride = width,
                    .picks = ids.addr,
                    .pick_stride = top,
                    .ey = experts.addr,
                    .out_slot_stride = top,
                    .rows = rows,
                    .top_k = top,
                    .mode = .swiglu_plain,
                    .in_f32 = false,
                    .out_f32 = false,
                    .act_f32 = false,
                    .act = .{ .addr = scratch.addr, .bytes = @as(usize, scratch.elements) * 2 },
                };
                try C.tfq5_prompt.launch(prompt.kernels, prompt.router, prompt.plan, stream, s.layers.items[layer].layer, pass, prompt.scratch, prompt.bytes);
                return dispatchMix(C, s.mix, stream, experts, w, residual, gate, out, rows, width);
            };
            try T.moe_rt.launchMoeWithScratch(&s.kernels, stream, s.layers.items[layer].layer, in.addr, width, ids.addr, top, experts.addr, top, rows, top, .swiglu_plain, 0, 0, false, false, .{ .ptr = scratch.addr, .elements = scratch.elements, .fp32 = false });
            try dispatchMix(C, s.mix, stream, experts, w, residual, gate, out, rows, width);
        }
    };
}

test "Qwen4 CUDA routed bindings validate the suballocation, row layout and type before launch" {
    const Mock = struct {
        pub const Buffer = struct {
            len: usize,
            pub fn at(_: @This(), offset: usize) !u64 {
                return 1024 + offset;
            }
        };
    };
    const Tensor = arena.Arena(Mock).Tensor;
    const good: Tensor = .{ .buffer = .{ .len = 256 }, .offset = 16, .rows = 2, .width = 8, .kind = .i32, .allocation_bytes = 64 };
    const b = try bind(good, 2, 8, .i32);
    try std.testing.expectEqual(@as(u64, 1040), b.addr);
    try std.testing.expectEqual(@as(u32, 16), b.elements);
    try std.testing.expectError(error.Qwen4RouterShape, bind(good, 3, 8, .i32));
    try std.testing.expectError(error.Qwen4RouterShape, bind(good, 2, 8, .bf16));
    var short = good;
    short.allocation_bytes -= 4;
    try std.testing.expectError(error.Qwen4RouterExtent, bind(short, 2, 8, .i32));
    var truncated = good;
    truncated.buffer.len = 79;
    try std.testing.expectError(error.Qwen4RouterExtent, bind(truncated, 2, 8, .i32));
}
