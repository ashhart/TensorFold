//! Qwen4 TFP6 keeps native routing and mixing around the first-party E718 A8 projections.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const native = @import("cuda_experts.zig");
const decode = @import("cuda_tfq6_decode.zig");

pub fn Experts(comptime C: type) type {
    const T = C.tfq6;
    const Pack = @import("cuda_tfq6_pack.zig").Pack(C);
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        kernels: T.Kernels,
        direct: ?decode.Kernels(C),
        shared_picks: C.DeviceBuffer,
        route: C.Function,
        mix: C.Function,
        layers: []Pack,
        rows: usize,

        pub fn prepareLayer(driver: *const C.Driver, layer: *Pack, top: u32, requested: bool, direct: *?decode.Kernels(C)) !void {
            layer.plan = decode.Plan.load(layer.routed, layer.shared, top, requested);
            if (layer.plan.direct and direct.* == null)
                direct.* = try decode.Kernels(C).load(driver, C.kernels.qwen4_moe_decode);
        }

        fn workspaceBytes(rows: usize) !usize {
            const batch = try T.batchScratchBytes(try std.math.mul(usize, rows, moe.top));
            return std.math.add(usize, batch, try std.math.mul(usize, rows, @sizeOf(u32)));
        }

        pub fn bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            return std.math.add(usize, try Pack.bytes(a, io, dir, c, p), try workspaceBytes(rows));
        }

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, g: anytype, rows: usize, budget: usize, p: *cfg.Problem) !Self {
            try moe.geometry(g.c);
            if (rows == 0 or rows > 128 or g.c.hidden % 128 != 0 or g.c.intermediate % 128 != 0)
                return p.reject("TFP6 expert launch geometry");
            const workspace = try workspaceBytes(rows);
            if (workspace > budget) return error.Qwen4WeightsDoNotFit;
            var remaining = budget - workspace;
            try g.backend.enter();
            const driver = g.backend.driver;
            const route = try g.activation.?.module.function("q4_route");
            const mix = try g.activation.?.module.function("q4_mix");
            var kernels = try T.Kernels.load(driver);
            errdefer kernels.unload();
            try kernels.reserveMoeBatch(rows * moe.top);
            const requested = try decode.enabled();
            var direct: ?decode.Kernels(C) = null;
            errdefer if (direct) |*d| d.deinit();
            const zeroes: [128]u32 = @splat(0);
            var picks = try C.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(zeroes[0..rows]));
            errdefer picks.free();

            const layers = try a.alloc(Pack, g.c.layers);
            errdefer a.free(layers);
            var loaded: usize = 0;
            errdefer for (layers[0..loaded]) |*layer| layer.deinit();
            for (layers, 0..) |*layer, i| {
                layer.* = try Pack.load(a, io, driver, dir, i, g.c, &remaining, p);
                loaded += 1;
                try prepareLayer(driver, layer, @intCast(g.c.top_k), requested, &direct);
            }
            return .{ .a = a, .kernels = kernels, .direct = direct, .shared_picks = picks, .route = route, .mix = mix, .layers = layers, .rows = rows };
        }

        pub fn deinit(self: *Self) void {
            for (self.layers) |*layer| layer.deinit();
            self.a.free(self.layers);
            self.shared_picks.free();
            self.kernels.unload();
            if (self.direct) |*d| d.deinit();
        }

        pub fn shared(self: *const Self, g: anytype, layer: usize, x: anytype, act: anytype, out: anytype) !void {
            if (x.rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            const in = try native.bind(x, x.rows, g.c.hidden, .bf16);
            const scratch = try native.bind(act, x.rows, g.c.intermediate, .bf16);
            const y = try native.bind(out, x.rows, g.c.hidden, .bf16);
            if (self.layers[layer].plan.useDirect(x.rows)) {
                try self.direct.?.encode(g.backend.stream, self.layers[layer].shared, in.addr, self.shared_picks.ptr, scratch.addr, y.addr, 1);
            } else try self.kernels.moeBf16(g.backend.stream, self.layers[layer].shared, in.addr, self.shared_picks.ptr, y.addr, x.rows, 1, scratch.addr, scratch.elements);
        }

        pub fn forward(self: *const Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared_out: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            const width = g.c.hidden;
            if (rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            const top = self.layers[layer].plan.top;
            const in = try native.bind(x, rows, width, .bf16);
            const scores = try native.bind(logits, rows, moe.experts, .bf16);
            const ids = try native.bind(picks, rows, top, .i32);
            const w = try native.bind(weights, rows, top, .bf16);
            const gate = try native.bind(shared_gate, rows, 1, .bf16);
            const residual = try native.bind(shared_out, rows, width, .bf16);
            const scratch = try native.bind(acts, rows, top * g.c.intermediate, .bf16);
            const experts = try native.bind(expert_out, rows, top * width, .bf16);
            const out = try native.bind(y, rows, width, .bf16);
            const stream = g.backend.stream;
            try native.dispatchRoute(C, self.route, stream, scores, ids, w, rows);
            if (self.layers[layer].plan.useDirect(rows)) {
                try self.direct.?.encode(stream, self.layers[layer].routed, in.addr, ids.addr, scratch.addr, experts.addr, top);
            } else try self.kernels.moeBf16(stream, self.layers[layer].routed, in.addr, ids.addr, experts.addr, rows, top, scratch.addr, scratch.elements);
            try native.dispatchMix(C, self.mix, stream, experts, w, residual, gate, out, rows, width);
        }
    };
}
