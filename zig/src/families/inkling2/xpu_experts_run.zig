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

/// Dev as X.Experts takes it, plus `readback` and `put`; `a.alloc(bytes) !Ptr` gives the scratch.
pub fn Run(comptime Dev: type) type {
    const E = X.Experts(Dev);
    const PX = X.prompt.Prompt(Dev);
    return struct {
        const Self = @This();

        k: E.Kernels,
        s: Dev.Stream,
        layers: []X.Layer,
        sc: X.Scratch,
        gpa: std.mem.Allocator,
        prompt: ?Window = null,

        /// The prompt path: its kernels, the sort's tables on the card and the host's picks.
        const Window = struct {
            k: PX.Kernels,
            plan: X.prompt.Plan,
            picks: []i32,
            idx: X.Ptr,
            inv: X.Ptr,
            seg_p: X.Ptr,
            seg_s: X.Ptr,
            xs: X.Ptr,
            act: X.Ptr,
            down: X.Ptr,
        };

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

        /// Device bytes of the prompt path's buffers for windows of up to `rows` rows (its kernels aside).
        pub fn promptBytes(t: config.Text, rows: u32) u64 {
            const n = @as(u64, rows) * t.topk;
            const segs = 3 * 4 * (n + t.experts);
            return 2 * @max(4 * n, 256) + 2 * @max(segs, 256) + @max(n * t.hidden * 2, 256) + @max(n * t.expert_inter * 2, 256) + @max(n * t.hidden * 2, 256);
        }

        /// Opens the prompt path for windows of up to `rows` rows; those above the decode limit then use it.
        pub fn openPrompt(self: *Self, ctx: *const Dev.Context, images: [PX.image_count][]const u8, rows: u32, a: anytype) !void {
            const g = self.k.geometry;
            const n: usize = @as(usize, rows) * g.topk;
            var k = try PX.Kernels.load(ctx, images, g);
            errdefer k.unload();
            var plan = try X.prompt.Plan.init(self.gpa, n, g.experts);
            errdefer plan.deinit(self.gpa);
            const picks = try self.gpa.alloc(i32, n);
            errdefer self.gpa.free(picks);
            const segs = 3 * 4 * (n + g.experts);
            self.prompt = .{
                .k = k,
                .plan = plan,
                .picks = picks,
                .idx = try a.alloc(4 * n),
                .inv = try a.alloc(4 * n),
                .seg_p = try a.alloc(segs),
                .seg_s = try a.alloc(segs),
                .xs = try a.alloc(n * g.hidden * 2),
                .act = try a.alloc(n * g.inter * 2),
                .down = try a.alloc(n * g.hidden * 2),
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.prompt) |*w| {
                w.k.unload();
                w.plan.deinit(self.gpa);
                self.gpa.free(w.picks);
            }
            self.k.unload();
            self.gpa.free(self.layers);
        }

        pub fn experts(self: *Self) fwd.Experts {
            return .{ .ctx = self, .run = run, .decode_rows = self.k.geometry.maxRows() };
        }

        fn run(ctx: *anyopaque, layer: u32, x: fwd.Ptr, pick: fwd.Ptr, rows: u32, eo: fwd.Ptr) anyerror!void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            const g = self.k.geometry;
            const step = g.maxRows();
            if (rows > step and self.prompt != null) return self.window(layer, x, pick, rows, eo);
            var r0: u32 = 0;
            while (r0 < rows) : (r0 += step) {
                const n = @min(step, rows - r0);
                const xs = X.at(x, @as(usize, r0) * g.hidden * 2);
                const ps = X.at(pick, @as(usize, r0) * g.topk * 4);
                const os = X.at(eo, @as(usize, r0) * g.topk * g.hidden * 2);
                try E.decode(&self.k, self.s, self.layers[layer], self.sc, ps, xs, os, n);
            }
        }

        /// A window's rows sorted by expert, the GEMMs a row tile at a time, the rows back in pick order.
        fn window(self: *Self, layer: u32, x: fwd.Ptr, pick: fwd.Ptr, rows: u32, eo: fwd.Ptr) !void {
            const g = self.k.geometry;
            const w = &self.prompt.?;
            const n: u32 = rows * g.topk;
            if (n > w.picks.len) return error.Inkling2Window;
            const l = self.layers[layer];
            try Dev.readback(self.s, w.picks.ptr, pick, 4 * n);
            try X.prompt.plan(self.gpa, &w.plan, w.picks[0..n], g.experts, g.topk, l.nvfp4);
            try Dev.put(self.s, w.idx, std.mem.sliceAsBytes(w.plan.idx[0..n]));
            try Dev.put(self.s, w.inv, std.mem.sliceAsBytes(w.plan.inv[0..n]));
            if (w.plan.np > 0) try Dev.put(self.s, w.seg_p, std.mem.sliceAsBytes(w.plan.seg_p[0 .. 3 * w.plan.np]));
            if (w.plan.ns > 0) try Dev.put(self.s, w.seg_s, std.mem.sliceAsBytes(w.plan.seg_s[0 .. 3 * w.plan.ns]));
            try E.gather(&self.k, self.s, x, w.idx, w.xs, n, g.hidden);
            const sc: PX.Scratch = .{ .xs = w.xs, .act = w.act, .down = w.down, .seg_p = w.seg_p, .seg_s = w.seg_s };
            try PX.run(&w.k, self.s, l, sc, &w.plan, n);
            try E.gather(&self.k, self.s, w.down, w.inv, eo, n, g.hidden);
        }
    };
}
