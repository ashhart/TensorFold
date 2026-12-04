//! Inkling 2's routed experts in the XPU forward: the decode kernels over a window, `maxRows` rows at a time.
const std = @import("std");
const X = @import("xpu_experts.zig");
const modelopt = @import("modelopt.zig");
const config = @import("config.zig");
const fwd = @import("xpu_forward.zig");

fn ptr(a: u64) X.Ptr {
    return @ptrFromInt(a);
}

fn matrix(p: modelopt.Projection, nvfp4: bool) X.Matrix {
    return .{ .w = ptr(p.codes), .s = ptr(p.scales), .f = ptr(if (nvfp4) p.amax else p.scales) };
}

/// Dev as X.Experts takes it; `a.alloc(bytes) !Ptr` gives the scratch.
pub fn Run(comptime Dev: type) type {
    const E = X.Experts(Dev);
    return struct {
        const Self = @This();

        k: E.Kernels,
        s: Dev.Stream,
        layers: []X.Layer,
        sc: X.Scratch,
        gpa: std.mem.Allocator,

        pub fn init(gpa: std.mem.Allocator, ctx: *const Dev.Context, s: Dev.Stream, image: []const u8, t: config.Text, loaded: anytype, a: anytype) !Self {
            const g: X.Geometry = .{ .hidden = t.hidden, .inter = t.expert_inter, .experts = t.experts, .topk = t.topk };
            var k = try E.Kernels.load(ctx, image, g);
            errdefer k.unload();
            const layers = try gpa.alloc(X.Layer, t.layers);
            errdefer gpa.free(layers);
            for (layers, loaded.text.layers) |*l, w| {
                const nv = w.experts.format == .nvfp4;
                l.* = .{ .nvfp4 = nv, .gate_up = matrix(w.experts.w13, nv), .down = matrix(w.experts.w2, nv) };
            }
            const rows = g.maxRows();
            const sc: X.Scratch = .{
                .grp = try a.alloc(X.group_words * 4),
                .act = try a.alloc(X.actBytes(g, rows)),
                .down = try a.alloc(X.downBytes(g, rows)),
            };
            return .{ .k = k, .s = s, .layers = layers, .sc = sc, .gpa = gpa };
        }

        pub fn deinit(self: *Self) void {
            self.k.unload();
            self.gpa.free(self.layers);
        }

        pub fn experts(self: *Self) fwd.Experts {
            return .{ .ctx = self, .run = run };
        }

        fn run(ctx: *anyopaque, layer: u32, x: fwd.Ptr, pick: fwd.Ptr, rows: u32, eo: fwd.Ptr) anyerror!void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            const g = self.k.geometry;
            const step = g.maxRows();
            var r0: u32 = 0;
            while (r0 < rows) : (r0 += step) {
                const n = @min(step, rows - r0);
                const xs = X.at(x, @as(usize, r0) * g.hidden * 2);
                const ps = X.at(pick, @as(usize, r0) * g.topk * 4);
                const os = X.at(eo, @as(usize, r0) * g.topk * g.hidden * 2);
                try E.decode(&self.k, self.s, self.layers[layer], self.sc, ps, xs, os, n);
            }
        }
    };
}
