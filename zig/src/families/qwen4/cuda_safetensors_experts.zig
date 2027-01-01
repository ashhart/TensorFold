//! CUDA safetensors routed experts for Qwen4 MoE: ModelOpt NVFP4, Block-FP8 [128,128], and BF16.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const sf = @import("safetensors_moe.zig");
const routing = @import("cuda_experts.zig");
const Reader = @import("reader.zig").Reader;
const st = @import("core").safetensors;

pub const tile: usize = 16;
pub const prompt_tile: usize = 64;
pub const fact_min_rows: usize = 128;

/// Wide last-only NVFP4 prompt passes stage 64-pair FACT gate-up tiles (bit-exact to decode).
pub fn useFactUp(is_nvfp4: bool, last_only: bool, rows: usize) bool {
    return is_nvfp4 and last_only and rows >= fact_min_rows;
}

pub const prompt_rows: usize = 64;

pub fn selectTile(rows: usize, format: anytype, prompt_kernel_tile: usize) usize {
    // Only FP8 and BF16 prompt kernels preserve the decode accumulation and rounding sequence.
    if ((format == .fp8g or format == .bf16) and rows >= prompt_rows) return prompt_kernel_tile;
    return tile;
}

// Clef reads the original matrices directly. Grouped generation requires tiled weights.
pub fn useRowMajor(fmt: sf.Format, decision_only: bool) bool {
    return decision_only and fmt == .bf16_stacked;
}

pub const PlanLayout = struct {
    members: usize,
    items: usize,
    counts: usize,
    rank: usize,
    hist: usize,
    total: usize,
    wide: bool,
};

fn align16(n: usize) !usize {
    const padded = try std.math.add(usize, n, 15);
    return padded & ~@as(usize, 15);
}

pub fn planLayout(rows: usize, experts: usize, small: usize) !PlanLayout {
    if (rows == 0 or experts == 0) return error.Qwen4RouterShape;
    const pairs = try std.math.mul(usize, rows, moe.top);
    const items_n = @min(pairs, experts) + pairs / tile;
    var at: usize = 0;
    const members = at;
    at = try align16(try std.math.add(usize, at, try std.math.mul(usize, pairs, 4)));
    const items = at;
    at = try align16(try std.math.add(usize, at, try std.math.mul(usize, try std.math.mul(usize, items_n, 3), 4)));
    const counts = at;
    at = try align16(try std.math.add(usize, at, 8));
    const wide = pairs > small;
    var rank: usize = 0;
    var hist: usize = 0;
    if (wide) {
        rank = at;
        at = try align16(try std.math.add(usize, at, try std.math.mul(usize, pairs, 4)));
        hist = at;
        const nblk = (pairs + 1023) / 1024;
        const hist_bytes = try std.math.mul(usize, try std.math.mul(usize, nblk, experts), 4);
        at = try align16(try std.math.add(usize, at, hist_bytes));
    }
    return .{ .members = members, .items = items, .counts = counts, .rank = rank, .hist = hist, .total = at, .wide = wide };
}

fn nvfp4LayerBytes(c: *const cfg.Config) !struct { up: usize, down: usize, up_scale: usize, down_scale: usize } {
    if (c.hidden % 32 != 0 or c.intermediate % 32 != 0) return error.Qwen4RouterGeometry;
    const up_b = try std.math.mul(usize, try std.math.mul(usize, c.experts, (c.intermediate / 32) * (c.hidden / 32)), 2 * 144 * 4);
    const dn_b = try std.math.mul(usize, try std.math.mul(usize, c.experts, (c.hidden / 32) * (c.intermediate / 32)), 144 * 4);
    const us_b = try std.math.mul(usize, try std.math.mul(usize, c.experts, 2), 4);
    const ds_b = try std.math.mul(usize, c.experts, 4);
    return .{ .up = up_b, .down = dn_b, .up_scale = us_b, .down_scale = ds_b };
}

fn fp8LayerBytes(c: *const cfg.Config) !struct { up: usize, down: usize, up_scale: usize, down_scale: usize } {
    if (c.hidden % 128 != 0 or c.intermediate % 128 != 0) return error.Qwen4RouterGeometry;
    const one = try std.math.mul(usize, c.hidden, c.intermediate);
    const up_b = try std.math.mul(usize, c.experts, try std.math.mul(usize, 2, one));
    const dn_b = try std.math.mul(usize, c.experts, one);
    const blks = (c.hidden / 128) * (c.intermediate / 128);
    const us_b = try std.math.mul(usize, try std.math.mul(usize, c.experts, 2 * blks), 4);
    const ds_b = try std.math.mul(usize, try std.math.mul(usize, c.experts, blks), 4);
    return .{ .up = up_b, .down = dn_b, .up_scale = us_b, .down_scale = ds_b };
}

/// One resident FP8 layer, including widened scales. MTP borrows the target's routing plan.
pub fn mtpFp8Bytes(c: *const cfg.Config) !usize {
    try moe.geometry(c);
    if (c.hidden == 0 or c.intermediate == 0) return error.Qwen4RouterGeometry;
    const l = try fp8LayerBytes(c);
    return std.math.add(usize, try std.math.add(usize, l.up, l.down), try std.math.add(usize, l.up_scale, l.down_scale));
}

fn bf16LayerBytes(c: *const cfg.Config) !struct { up: usize, down: usize } {
    if (c.hidden % 32 != 0 or c.intermediate % 32 != 0) return error.Qwen4RouterGeometry;
    const one = try std.math.mul(usize, try std.math.mul(usize, c.hidden, c.intermediate), 2);
    const up_b = try std.math.mul(usize, c.experts, try std.math.mul(usize, 2, one));
    const dn_b = try std.math.mul(usize, c.experts, one);
    return .{ .up = up_b, .down = dn_b };
}

/// Exact device bytes required for packed weights, scales, routing plan, and peak load staging.
pub fn deviceBytes(fmt: sf.Format, c: *const cfg.Config, rows: usize, small: usize) !usize {
    try moe.geometry(c);
    const plan = try planLayout(rows, c.experts, small);
    return switch (fmt) {
        .none, .mlx4_stacked => error.Qwen4RoutedLayer,
        .nvfp4 => blk: {
            const l = try nvfp4LayerBytes(c);
            const per = try std.math.add(usize, try std.math.add(usize, l.up, l.down), try std.math.add(usize, l.up_scale, l.down_scale));
            const all = try std.math.mul(usize, c.layers, per);
            const batch = @min(@as(usize, 32), c.experts);
            const codes_one = try std.math.mul(usize, c.intermediate, c.hidden / 2);
            const scales_one = try std.math.mul(usize, c.intermediate, c.hidden / 16);
            const stage = try std.math.mul(usize, batch, try std.math.add(usize, codes_one, scales_one));
            break :blk try std.math.add(usize, try std.math.add(usize, all, plan.total), stage);
        },
        .fp8_block128 => blk: {
            const l = try fp8LayerBytes(c);
            const per = try std.math.add(usize, try std.math.add(usize, l.up, l.down), try std.math.add(usize, l.up_scale, l.down_scale));
            const all = try std.math.mul(usize, c.layers, per);
            break :blk try std.math.add(usize, all, plan.total);
        },
        .bf16_stacked, .bf16_stacked_weight, .bf16_per_expert => blk: {
            const l = try bf16LayerBytes(c);
            const per = try std.math.add(usize, l.up, l.down);
            const all = try std.math.mul(usize, c.layers, per);
            const batch = @min(@as(usize, 16), c.experts);
            const one_up = try std.math.mul(usize, try std.math.mul(usize, 2 * c.intermediate, c.hidden), 2);
            const stage = try std.math.mul(usize, batch, one_up);
            break :blk try std.math.add(usize, try std.math.add(usize, all, plan.total), stage);
        },
    };
}

fn readScalarF32(t: st.Tensor, name: []const u8, positive: bool, p: *cfg.Problem) !f32 {
    if (t.dtype != .f32 or t.bytes.len != 4) return p.reject(name);
    const v: f32 = @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
    if (!std.math.isFinite(v) or (positive and v <= 0)) return p.reject(name);
    return v;
}

fn readFp8Scales(t: st.Tensor, dst: []f32, name: []const u8, p: *cfg.Problem) !void {
    switch (t.dtype) {
        .f32 => {
            if (t.bytes.len != dst.len * 4) return p.reject(name);
            for (dst, 0..) |*out, i| {
                const v: f32 = @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
                if (!std.math.isFinite(v)) return p.reject(name);
                out.* = v;
            }
        },
        .bf16 => {
            if (t.bytes.len != dst.len * 2) return p.reject(name);
            for (dst, 0..) |*out, i| {
                const v: f32 = @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16);
                if (!std.math.isFinite(v)) return p.reject(name);
                out.* = v;
            }
        },
        else => return p.reject(name),
    }
}

fn fp8Projection(r: *Reader, pre: []const u8, expert: usize, comptime proj: []const u8, n: usize, k: usize, scales: []f32, p: *cfg.Problem) ![]const u8 {
    var buf: [320]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}.{d}." ++ proj ++ ".weight", .{ pre, expert });
    const w = try r.get(name);
    if (!w.is(.f8_e4m3, &.{ n, k }) or w.bytes.len != n * k) return p.reject(name);
    const scale_name = try std.fmt.bufPrint(&buf, "{s}.{d}." ++ proj ++ ".weight_scale_inv", .{ pre, expert });
    const scale = try r.get(scale_name);
    if (scale.rank != 2 or scale.shape[0] != n / 128 or scale.shape[1] != k / 128) return p.reject(scale_name);
    try readFp8Scales(scale, scales, scale_name, p);
    return w.bytes;
}

pub fn Experts(comptime C: type) type {
    return struct {
        const Self = @This();
        pub const LayerBuffers = struct {
            up: C.DeviceBuffer,
            down: C.DeviceBuffer,
            up_scale: C.DeviceBuffer,
            down_scale: C.DeviceBuffer,
            view: C.experts.Layer,

            pub fn deinit(self: *LayerBuffers) void {
                self.down_scale.free();
                self.up_scale.free();
                self.down.free();
                self.up.free();
                self.* = undefined;
            }
        };
        const Kernels = union(enum) {
            nvfp4: C.experts.Nvfp4Experts,
            fp8g: C.experts.Fp8Experts,
            bf16: C.experts.Bf16Experts,

            fn unload(self: *Kernels) void {
                switch (self.*) {
                    .nvfp4 => |*k| k.unload(),
                    .fp8g => |*k| k.unload(),
                    .bf16 => |*k| k.unload(),
                }
            }
        };

        a: std.mem.Allocator,
        router_mod: C.Module,
        router: C.grouped.Router,
        kernels: Kernels,
        plan_buf: C.DeviceBuffer,
        plan: C.grouped.Plan,
        route_fn: C.Function,
        mix_fn: C.Function,
        layers: []LayerBuffers,
        max_rows: usize,
        experts: usize,
        hidden: usize,
        intermediate: usize,
        row_major: bool,

        pub fn matches(r: *const Reader, c: *const cfg.Config) bool {
            return c.experts > 0 and c.quant.mode != .exl3 and c.quant.mode != .utq and r.stats.routed != .none and r.stats.routed != .mlx4_stacked;
        }

        pub fn bytes(r: *const Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            if (r.stats.routed == .none or r.stats.routed == .mlx4_stacked) return p.reject("safetensors routed experts");
            return deviceBytes(r.stats.routed, c, rows, C.grouped.small);
        }

        pub fn load(a: std.mem.Allocator, r: *Reader, g: anytype, rows: usize, decision_only: bool, p: *cfg.Problem) !Self {
            const c = g.c;
            const fmt = r.stats.routed;
            const row_major = useRowMajor(fmt, decision_only);
            if (fmt == .none or fmt == .mlx4_stacked) return p.reject("safetensors routed experts");
            try moe.geometry(c);
            if (!C.kernels.available) return error.BuiltWithoutKernels;
            try g.backend.enter();
            const driver = g.backend.driver;
            const stream = g.backend.stream;
            const ctx = g.backend.context orelse return error.Qwen4ContextMissing;
            const sms: usize = @max(1, @as(usize, @intCast(try ctx.attribute(.multiprocessor_count))));
            var router_mod = try C.Module.load(driver, C.kernels.experts);
            errdefer router_mod.unload();
            const router = try C.grouped.Router.resolve(router_mod);
            var kernels: Kernels = switch (fmt) {
                .none, .mlx4_stacked => unreachable,
                .nvfp4 => .{ .nvfp4 = try C.experts.Nvfp4Experts.load(driver, sms) },
                .fp8_block128 => .{ .fp8g = try C.experts.Fp8Experts.load(driver, sms) },
                .bf16_stacked, .bf16_stacked_weight, .bf16_per_expert => .{ .bf16 = try C.experts.Bf16Experts.load(driver, sms) },
            };
            errdefer kernels.unload();
            const pl = try planLayout(rows, c.experts, C.grouped.small);
            var plan_buf = try C.DeviceBuffer.alloc(driver, pl.total);
            errdefer plan_buf.free();
            const plan: C.grouped.Plan = .{ .members = try plan_buf.at(pl.members), .items = try plan_buf.at(pl.items), .counts = try plan_buf.at(pl.counts), .rank = if (pl.wide) try plan_buf.at(pl.rank) else 0, .hist = if (pl.wide) try plan_buf.at(pl.hist) else 0 };
            const layers = try a.alloc(LayerBuffers, c.layers);
            errdefer a.free(layers);
            var loaded: usize = 0;
            errdefer {
                g.backend.drain() catch {};
                for (layers[0..loaded]) |*l| l.deinit();
            }
            switch (fmt) {
                .none, .mlx4_stacked => unreachable,
                .nvfp4 => try loadNvfp4Layers(a, driver, stream, r, c, layers, &loaded, p),
                .fp8_block128 => try loadFp8Layers(a, driver, r, c, r.namespace.prefix(), layers, &loaded, p),
                .bf16_stacked, .bf16_stacked_weight, .bf16_per_expert => try loadBf16Layers(a, driver, stream, &kernels.bf16, r, c, fmt, layers, &loaded, row_major),
            }
            try g.backend.drain();
            return .{ .a = a, .router_mod = router_mod, .row_major = row_major, .router = router, .kernels = kernels, .plan_buf = plan_buf, .plan = plan, .route_fn = try g.activation.?.module.function("q4_route_ranked"), .mix_fn = try g.activation.?.module.function("q4_mix"), .layers = layers, .max_rows = rows, .experts = c.experts, .hidden = c.hidden, .intermediate = c.intermediate };
        }

        fn loadNvfp4Layers(a: std.mem.Allocator, driver: *const C.Driver, stream: C.Stream, r: *Reader, c: *const cfg.Config, layers: []LayerBuffers, loaded: *usize, p: *cfg.Problem) !void {
            const lb = try nvfp4LayerBytes(c);
            const up_one = lb.up / c.experts;
            const dn_one = lb.down / c.experts;
            const batch = @min(@as(usize, 32), c.experts);
            const codes_one = c.intermediate * (c.hidden / 2);
            const scales_one = c.intermediate * (c.hidden / 16);

            var packer = try C.modelopt.Packer.load(driver);
            defer packer.unload();
            var dev_codes = try C.DeviceBuffer.alloc(driver, batch * codes_one);
            defer dev_codes.free();
            var dev_scales = try C.DeviceBuffer.alloc(driver, batch * scales_one);
            defer dev_scales.free();
            errdefer stream.synchronize() catch {};
            const host_codes = try a.alloc(u8, batch * codes_one);
            defer a.free(host_codes);
            const host_scales = try a.alloc(u8, batch * scales_one);
            defer a.free(host_scales);
            const up_scales = try a.alloc(f32, c.experts * 2);
            defer a.free(up_scales);
            const dn_scales = try a.alloc(f32, c.experts);
            defer a.free(dn_scales);

            var lb_buf: [256]u8 = undefined;
            var name_buf: [320]u8 = undefined;
            for (layers, 0..) |*slot, layer| {
                const pre = try std.fmt.bufPrint(&lb_buf, "{s}layers.{d}.mlp.experts", .{ r.namespace.prefix(), layer });
                var up = try C.DeviceBuffer.alloc(driver, lb.up);
                errdefer {
                    stream.synchronize() catch {};
                    up.free();
                }
                var down = try C.DeviceBuffer.alloc(driver, lb.down);
                errdefer {
                    stream.synchronize() catch {};
                    down.free();
                }

                var from: usize = 0;
                while (from < c.experts) {
                    const count = @min(batch, c.experts - from);
                    inline for (.{ "gate_proj", "up_proj" }, 0..) |proj, m| {
                        for (0..count) |i| {
                            const ei = from + i;
                            const w_name = try std.fmt.bufPrint(&name_buf, "{s}.{d}.{s}.weight", .{ pre, ei, proj });
                            const wt = try r.get(w_name);
                            @memcpy(host_codes[i * codes_one ..][0..codes_one], wt.bytes);
                            const s_name = try std.fmt.bufPrint(&name_buf, "{s}.{d}.{s}.weight_scale", .{ pre, ei, proj });
                            const st_s = try r.get(s_name);
                            @memcpy(host_scales[i * scales_one ..][0..scales_one], st_s.bytes);
                            const g_name = try std.fmt.bufPrint(&name_buf, "{s}.{d}.{s}.weight_scale_2", .{ pre, ei, proj });
                            up_scales[ei * 2 + m] = try readScalarF32(try r.get(g_name), g_name, true, p);
                        }
                        try dev_codes.upload(0, host_codes[0 .. count * codes_one]);
                        try dev_scales.upload(0, host_scales[0 .. count * scales_one]);
                        try packer.fp4Experts(stream, dev_codes.ptr, dev_scales.ptr, try up.at(from * up_one), count, c.intermediate, c.hidden, 0, c.hidden, 2, m);
                        try stream.synchronize();
                    }
                    for (0..count) |i| {
                        const ei = from + i;
                        const w_name = try std.fmt.bufPrint(&name_buf, "{s}.{d}.down_proj.weight", .{ pre, ei });
                        const wt = try r.get(w_name);
                        @memcpy(host_codes[i * codes_one ..][0..codes_one], wt.bytes);
                        const s_name = try std.fmt.bufPrint(&name_buf, "{s}.{d}.down_proj.weight_scale", .{ pre, ei });
                        const st_s = try r.get(s_name);
                        @memcpy(host_scales[i * scales_one ..][0..scales_one], st_s.bytes);
                        const g_name = try std.fmt.bufPrint(&name_buf, "{s}.{d}.down_proj.weight_scale_2", .{ pre, ei });
                        dn_scales[ei] = try readScalarF32(try r.get(g_name), g_name, true, p);
                    }
                    try dev_codes.upload(0, host_codes[0 .. count * codes_one]);
                    try dev_scales.upload(0, host_scales[0 .. count * scales_one]);
                    try packer.fp4Experts(stream, dev_codes.ptr, dev_scales.ptr, try down.at(from * dn_one), count, c.hidden, c.intermediate, 0, c.intermediate, 1, 0);
                    try stream.synchronize();
                    from += count;
                }

                var us = try C.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(up_scales));
                errdefer us.free();
                const ds = try C.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(dn_scales));
                slot.* = .{
                    .up = up,
                    .down = down,
                    .up_scale = us,
                    .down_scale = ds,
                    .view = .{ .format = .nvfp4, .up = up.ptr, .down = down.ptr, .up_scale = us.ptr, .down_scale = ds.ptr, .width = c.intermediate, .dims = c.hidden, .experts = c.experts },
                };
                loaded.* += 1;
            }
        }

        pub fn loadMtpFp8(self: *const Self, a: std.mem.Allocator, driver: *const C.Driver, r: *Reader, c: *const cfg.Config, p: *cfg.Problem) !LayerBuffers {
            if (self.kernels != .fp8g) return error.Qwen4RoutedLayer;
            if (self.experts != c.experts or self.hidden != c.hidden or self.intermediate != c.intermediate)
                return error.Qwen4RouterGeometry;
            _ = try mtpFp8Bytes(c);
            var layer: [1]LayerBuffers = undefined;
            var loaded: usize = 0;
            try loadFp8Layers(a, driver, r, c, "mtp.", &layer, &loaded, p);
            return layer[0];
        }

        fn loadFp8Layers(a: std.mem.Allocator, driver: *const C.Driver, r: *Reader, c: *const cfg.Config, prefix: []const u8, layers: []LayerBuffers, loaded: *usize, p: *cfg.Problem) !void {
            const lb = try fp8LayerBytes(c);
            const up_words_one = (c.intermediate * c.hidden) / 2;
            const dn_words_one = (c.intermediate * c.hidden) / 4;
            const blks = (c.hidden / 128) * (c.intermediate / 128);
            const up_words = try a.alloc(u32, up_words_one);
            defer a.free(up_words);
            const dn_words = try a.alloc(u32, dn_words_one);
            defer a.free(dn_words);
            const up_scales = try a.alloc(f32, c.experts * 2 * blks);
            defer a.free(up_scales);
            const dn_scales = try a.alloc(f32, c.experts * blks);
            defer a.free(dn_scales);

            var lb_buf: [256]u8 = undefined;
            for (layers, 0..) |*slot, layer| {
                const pre = try std.fmt.bufPrint(&lb_buf, "{s}layers.{d}.mlp.experts", .{ prefix, layer });
                var up = try C.DeviceBuffer.alloc(driver, lb.up);
                errdefer up.free();
                var down = try C.DeviceBuffer.alloc(driver, lb.down);
                errdefer down.free();

                for (0..c.experts) |ei| {
                    // Release each expert's lazy mappings after synchronous uploads, including on error.
                    const mark = if (r.lazy) r.checkpoint.lazyMark() else 0;
                    defer if (r.lazy) r.checkpoint.unmapLazy(mark);
                    const gate = try fp8Projection(r, pre, ei, "gate_proj", c.intermediate, c.hidden, up_scales[ei * 2 * blks ..][0..blks], p);
                    const value = try fp8Projection(r, pre, ei, "up_proj", c.intermediate, c.hidden, up_scales[(ei * 2 + 1) * blks ..][0..blks], p);
                    try C.experts.Fp8Experts.packGateUp(a, up_words, gate, value, c.intermediate, c.hidden);
                    try up.upload(ei * up_words_one * 4, std.mem.sliceAsBytes(up_words));

                    const down_weight = try fp8Projection(r, pre, ei, "down_proj", c.hidden, c.intermediate, dn_scales[ei * blks ..][0..blks], p);
                    C.experts.Fp8Experts.packOne(dn_words, down_weight, c.hidden, c.intermediate);
                    try down.upload(ei * dn_words_one * 4, std.mem.sliceAsBytes(dn_words));
                }

                var us = try C.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(up_scales));
                errdefer us.free();
                const ds = try C.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(dn_scales));
                slot.* = .{
                    .up = up,
                    .down = down,
                    .up_scale = us,
                    .down_scale = ds,
                    .view = .{ .format = .fp8g, .up = up.ptr, .down = down.ptr, .up_scale = us.ptr, .down_scale = ds.ptr, .width = c.intermediate, .dims = c.hidden, .experts = c.experts },
                };
                loaded.* += 1;
            }
        }

        fn loadBf16Layers(a: std.mem.Allocator, driver: *const C.Driver, stream: C.Stream, packer: *const C.experts.Bf16Experts, r: *Reader, c: *const cfg.Config, fmt: sf.Format, layers: []LayerBuffers, loaded: *usize, row_major: bool) !void {
            const lb = try bf16LayerBytes(c);
            const up_one = lb.up / c.experts;
            const dn_one = lb.down / c.experts;
            const half_up = up_one / 2;
            const batch = @min(@as(usize, 16), c.experts);

            var stage = try C.DeviceBuffer.alloc(driver, if (row_major) 0 else batch * @max(up_one, dn_one));
            defer stage.free();
            errdefer stream.synchronize() catch {};
            const host_stage: []u8 = if (fmt == .bf16_per_expert) try a.alloc(u8, batch * @max(up_one, dn_one)) else &.{};
            defer if (fmt == .bf16_per_expert) a.free(host_stage);

            var lb_buf: [256]u8 = undefined;
            var name_buf: [320]u8 = undefined;
            for (layers, 0..) |*slot, layer| {
                const pre = try std.fmt.bufPrint(&lb_buf, "{s}layers.{d}.mlp.experts", .{ r.namespace.prefix(), layer });
                var up = try C.DeviceBuffer.alloc(driver, lb.up);
                errdefer {
                    stream.synchronize() catch {};
                    up.free();
                }
                var down = try C.DeviceBuffer.alloc(driver, lb.down);
                errdefer {
                    stream.synchronize() catch {};
                    down.free();
                }

                if (fmt == .bf16_per_expert) {
                    var from: usize = 0;
                    while (from < c.experts) {
                        const count = @min(batch, c.experts - from);
                        for (0..count) |i| {
                            const ei = from + i;
                            const gt = try r.get(try std.fmt.bufPrint(&name_buf, "{s}.{d}.gate_proj.weight", .{ pre, ei }));
                            const ut = try r.get(try std.fmt.bufPrint(&name_buf, "{s}.{d}.up_proj.weight", .{ pre, ei }));
                            @memcpy(host_stage[i * up_one ..][0..half_up], gt.bytes);
                            @memcpy(host_stage[i * up_one + half_up ..][0..half_up], ut.bytes);
                        }
                        try stage.upload(0, host_stage[0 .. count * up_one]);
                        try packer.pack(stream, stage.ptr, .{ .stride = (2 * c.intermediate) * c.hidden, .ld = c.hidden, .in_out = false }, try up.at(from * up_one), count, 2 * c.intermediate, c.hidden);
                        try stream.synchronize();

                        for (0..count) |i| {
                            const ei = from + i;
                            const dt = try r.get(try std.fmt.bufPrint(&name_buf, "{s}.{d}.down_proj.weight", .{ pre, ei }));
                            @memcpy(host_stage[i * dn_one ..][0..dn_one], dt.bytes);
                        }
                        try stage.upload(0, host_stage[0 .. count * dn_one]);
                        try packer.pack(stream, stage.ptr, .{ .stride = c.hidden * c.intermediate, .ld = c.intermediate, .in_out = false }, try down.at(from * dn_one), count, c.hidden, c.intermediate);
                        try stream.synchronize();
                        from += count;
                    }
                } else {
                    const sfx: []const u8 = if (fmt == .bf16_stacked) "" else ".weight";
                    const gu = try r.get(try std.fmt.bufPrint(&name_buf, "{s}.gate_up_proj{s}", .{ pre, sfx }));
                    const dn = try r.get(try std.fmt.bufPrint(&name_buf, "{s}.down_proj{s}", .{ pre, sfx }));
                    const matrices = .{
                        .{ gu.bytes, up, up_one, 2 * c.intermediate, c.hidden },
                        .{ dn.bytes, down, dn_one, c.hidden, c.intermediate },
                    };
                    inline for (matrices) |m| {
                        const source, const destination, const per, const n, const k = m;
                        if (row_major) {
                            try destination.upload(0, source);
                        } else {
                            var from: usize = 0;
                            while (from < c.experts) {
                                const count = @min(batch, c.experts - from);
                                try stage.upload(0, source[from * per ..][0 .. count * per]);
                                try packer.pack(stream, stage.ptr, .{ .stride = n * k, .ld = k, .in_out = false }, try destination.at(from * per), count, n, k);
                                try stream.synchronize();
                                from += count;
                            }
                        }
                    }
                }

                var up_scale = try C.DeviceBuffer.alloc(driver, 0);
                errdefer up_scale.free();
                const down_scale = try C.DeviceBuffer.alloc(driver, 0);
                slot.* = .{
                    .up = up,
                    .down = down,
                    .up_scale = up_scale,
                    .down_scale = down_scale,
                    .view = .{ .format = .bf16, .up = up.ptr, .down = down.ptr, .width = c.intermediate, .dims = c.hidden, .experts = c.experts, .swiglu = true },
                };
                loaded.* += 1;
            }
        }

        pub fn deinit(self: *Self) void {
            for (self.layers) |*l| l.deinit();
            self.a.free(self.layers);
            self.plan_buf.free();
            self.kernels.unload();
            self.router_mod.unload();
            self.* = undefined;
        }

        fn grouped(self: *const Self) C.experts.Grouped {
            return switch (self.kernels) {
                .nvfp4 => |*k| .{ .nvfp4 = k },
                .fp8g => |*k| .{ .fp8g = k },
                .bf16 => |*k| .{ .bf16 = k },
            };
        }

        pub fn forward(self: *const Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            if (self.row_major) return error.Qwen4GroupedLayoutRequired;
            if (layer >= self.layers.len) return error.Qwen4RouterShape;
            return self.forwardLayer(g, self.layers[layer].view, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
        }

        pub fn forwardMtp(self: *const Self, g: anytype, buffers: *const LayerBuffers, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            if (x.rows != 1) return error.Qwen4RouterShape;
            const view = buffers.view;
            if (self.kernels != .fp8g or view.format != .fp8g) return error.Qwen4RoutedLayer;
            if (view.experts != self.experts or view.dims != self.hidden or view.width != self.intermediate)
                return error.Qwen4RouterGeometry;
            return self.forwardLayer(g, view, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
        }

        fn forwardLayer(self: *const Self, g: anytype, view: C.experts.Layer, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            if (rows == 0 or rows > self.max_rows) return error.Qwen4RouterShape;
            const width = self.hidden;
            const top = moe.top;
            const pairs = try std.math.mul(usize, rows, top);
            const in = try routing.bind(x, rows, width, .bf16);
            const scores = try routing.bind(logits, rows, self.experts, .bf16);
            const ids = try routing.bind(picks, rows, top, .i32);
            const w = try routing.bind(weights, rows, top, .bf16);
            const gate = try routing.bind(shared_gate, rows, 1, .bf16);
            const residual = try routing.bind(shared, rows, width, .bf16);
            const scratch = try routing.bind(acts, rows, try std.math.mul(usize, top, self.intermediate), .bf16);
            const out_experts = try routing.bind(expert_out, rows, try std.math.mul(usize, top, width), .bf16);
            const out = try routing.bind(y, rows, width, .bf16);
            const stream = g.backend.stream;
            const last_only = (@hasField(@TypeOf(g.*), "last_state_only")) and g.last_state_only;
            const wide = if (comptime @hasField(@TypeOf(g.*), "prompt_active")) g.prompt_active else false;
            if (wide and view.format != .fp8g) return error.Qwen4PromptFormat;
            const has_fact = comptime @typeInfo(C.experts.Nvfp4Experts) == .@"struct" and @hasDecl(C.experts.Nvfp4Experts, "runFact");
            const fact_up = has_fact and useFactUp(self.kernels == .nvfp4, last_only, rows);
            const prompt_k = if (comptime @hasDecl(C.experts, "promptTile")) C.experts.promptTile(view.format) else tile;
            const active_tile = if (wide) @as(usize, 64) else selectTile(rows, view.format, prompt_k);
            const use_prompt = active_tile != tile;
            const route_tile: usize = if (fact_up) prompt_tile else active_tile;
            const items = C.grouped.maxItems(pairs, self.experts, route_tile);
            const up_in: C.experts.Rows = .{ .x = in.addr, .stride = width, .slots = top };
            const dn_in: C.experts.Rows = .{ .x = scratch.addr, .stride = self.intermediate, .slots = 0 };
            try routing.dispatchRoute(C, self.route_fn, stream, scores, ids, w, rows);
            try self.router.route(stream, ids.addr, pairs, self.experts, route_tile, self.plan);
            const has_prompt = comptime @hasDecl(C.experts.Grouped, "prompt");
            var group = self.grouped();
            if (comptime @hasField(@TypeOf(g.*), "prompt_active")) {
                if (wide) group.fp8g = &g.prompt.?.fp8;
            }
            if (has_prompt and use_prompt) try group.prompt(stream, .up, up_in, view, self.plan, scratch.addr, items, pairs, route_tile, -1) else if (has_fact and fact_up) try self.kernels.nvfp4.runFact(stream, .up, up_in, view, self.plan, scratch.addr, items, -1) else try group.decode(stream, .up, up_in, view, self.plan, scratch.addr, items, pairs, route_tile, -1);
            if (has_prompt and use_prompt) try group.prompt(stream, .down_bf16, dn_in, view, self.plan, out_experts.addr, items, pairs, route_tile, -1) else try group.decode(stream, .down_bf16, dn_in, view, self.plan, out_experts.addr, items, pairs, route_tile, -1);
            try routing.dispatchMix(C, self.mix_fn, stream, out_experts, w, residual, gate, out, rows, width);
        }
    };
}
