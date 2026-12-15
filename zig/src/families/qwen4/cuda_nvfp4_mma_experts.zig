//! Opt-in Qwen4 NVFP4 routed experts on the block-scaled FP4 mma: checkpoint tensors packed, two launches a layer.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const mma = @import("cuda_nvfp4_mma.zig");
const Reader = @import("reader.zig").Reader;
const retire = @import("cuda_nvfp4_mma_retire.zig").retire;
const st = @import("core").safetensors;

fn scalar(t: st.Tensor, name: []const u8, p: *cfg.Problem) !f32 {
    if (t.dtype != .f32 or t.bytes.len != 4) return p.reject(name);
    const v: f32 = @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
    if (!std.math.isFinite(v) or v <= 0) return p.reject(name);
    return v;
}

/// The unit's image, from the import the CUDA build gives the family; read only when the build embeds kernels.
const Image = struct {
    const bytes align(16) = @embedFile("fatbin_nvfp4_experts_mma").*;
};

pub fn Experts(comptime C: type) type {
    return struct {
        const Self = @This();
        const image: []const u8 = if (C.kernels.available) &Image.bytes else &.{};
        /// One layer's packed planes in one buffer: gate and up words, their scale tiles, down's, then fp32 alphas.
        const Layer = struct { buf: C.DeviceBuffer, up_act: f32, down_act: f32 };
        /// Byte offsets inside a layer's buffer, each 256-aligned.
        const At = struct { up_s: usize, down: usize, down_s: usize, alpha: usize, total: usize };

        a: std.mem.Allocator,
        mod: C.Module,
        packer: C.Module,
        up_fn: C.Function,
        down_fn: C.Function,
        quant_fn: C.Function,
        layers: []Layer,
        rows_buf: C.DeviceBuffer,
        shape: mma.Shape,
        at: At,
        scratch: mma.Scratch,
        sms: usize,

        fn offsets(b: mma.LayerBytes) !At {
            var at: At = undefined;
            var end: usize = 0;
            inline for (.{ .{ "up_s", b.up }, .{ "down", b.up_scales }, .{ "down_s", b.down }, .{ "alpha", b.down_scales }, .{ "total", b.alpha } }) |f| {
                end = try std.math.mul(usize, try std.math.divCeil(usize, try std.math.add(usize, end, f[1]), 256), 256);
                @field(at, f[0]) = end;
            }
            return at;
        }

        pub fn load(a: std.mem.Allocator, driver: *const C.Driver, stream: C.Stream, r: *Reader, c: *const cfg.Config, capability: u32, sms: usize, rows: usize, tile: usize, p: *cfg.Problem) !Self {
            const shape: mma.Shape = .{ .hidden = c.hidden, .intermediate = c.intermediate, .experts = c.experts, .tile = tile };
            const at = try offsets(try mma.admit(capability, image.len, C.kernels.ck_experts.len, shape));
            const sc = try mma.scratch(rows, moe.top, shape);
            var mod = try C.Module.load(driver, image);
            errdefer mod.unload();
            var packer = try C.Module.load(driver, C.kernels.ck_experts);
            errdefer packer.unload();
            var rows_buf = try C.DeviceBuffer.alloc(driver, sc.total);
            errdefer rows_buf.free();
            var self: Self = .{ .a = a, .mod = mod, .packer = packer, .up_fn = try mod.function("tf_nvfp4_mma_up"), .down_fn = try mod.function("tf_nvfp4_mma_down"), .quant_fn = try packer.function("tf_ck_quant4"), .layers = try a.alloc(Layer, c.layers), .rows_buf = rows_buf, .shape = shape, .at = at, .scratch = sc, .sms = sms };
            var loaded: usize = 0;
            errdefer {
                stream.synchronize() catch {};
                for (self.layers[0..loaded]) |*l| l.buf.free();
                a.free(self.layers);
            }
            for (self.layers, 0..) |*slot, layer| {
                slot.* = try self.loadLayer(driver, stream, r, layer, p);
                loaded += 1;
            }
            return self;
        }

        fn loadLayer(self: *const Self, driver: *const C.Driver, stream: C.Stream, r: *Reader, layer: usize, p: *cfg.Problem) !Layer {
            const s = self.shape;
            const a = self.a;
            const batch = @min(@as(usize, 32), s.experts);
            const plane_one = s.intermediate * s.hidden;
            var buf = try C.DeviceBuffer.alloc(driver, self.at.total);
            errdefer retire(C, driver, stream, &buf);
            var dev = try C.DeviceBuffer.alloc(driver, batch * plane_one / 2 + batch * plane_one / 16);
            var staged = true;
            errdefer if (staged) retire(C, driver, stream, &dev);
            const host = try a.alloc(u8, batch * plane_one / 2 + batch * plane_one / 16);
            defer a.free(host);
            const alpha = try a.alloc(f32, 3 * s.experts);
            defer a.free(alpha);
            const acts = try a.alloc(f32, 3 * s.experts);
            defer a.free(acts);
            var lb: [256]u8 = undefined;
            var nb: [320]u8 = undefined;
            const pre = try std.fmt.bufPrint(&lb, "{s}layers.{d}.mlp.experts", .{ r.namespace.prefix(), layer });
            inline for (.{ "gate_proj", "up_proj", "down_proj" }, 0..) |proj, m| {
                const n = if (m == 2) s.hidden else s.intermediate;
                const k = if (m == 2) s.intermediate else s.hidden;
                const codes_one = n * k / 2;
                const scales_one = n * k / 16;
                var from: usize = 0;
                while (from < s.experts) : (from += batch) {
                    const count = @min(batch, s.experts - from);
                    for (0..count) |i| {
                        const e = from + i;
                        const w_name = try std.fmt.bufPrint(&nb, "{s}.{d}.{s}.weight", .{ pre, e, proj });
                        const w = try r.get(w_name);
                        if (w.bytes.len != codes_one) return p.reject(w_name);
                        @memcpy(host[i * codes_one ..][0..codes_one], w.bytes);
                        const s_name = try std.fmt.bufPrint(&nb, "{s}.{d}.{s}.weight_scale", .{ pre, e, proj });
                        const ws = try r.get(s_name);
                        if (ws.bytes.len != scales_one) return p.reject(s_name);
                        @memcpy(host[count * codes_one + i * scales_one ..][0..scales_one], ws.bytes);
                        const g_name = try std.fmt.bufPrint(&nb, "{s}.{d}.{s}.weight_scale_2", .{ pre, e, proj });
                        alpha[m * s.experts + e] = try scalar(try r.get(g_name), g_name, p);
                        const i_name = try std.fmt.bufPrint(&nb, "{s}.{d}.{s}.input_scale", .{ pre, e, proj });
                        acts[m * s.experts + e] = try scalar(try r.get(i_name), i_name, p);
                    }
                    const used = count * (codes_one + scales_one);
                    try dev.upload(0, host[0..used]);
                    const plane = mma.planeAt(if (m == 2) 0 else m, s.experts, from, n, k);
                    const words = if (m == 2) self.at.down else 0;
                    const tiles = if (m == 2) self.at.down_s else self.at.up_s;
                    try self.pack(stream, dev.ptr, dev.ptr + count * codes_one, count, n, k, try buf.at(words + plane[0]), try buf.at(tiles + plane[1]));
                    try stream.synchronize();
                }
            }
            // Every upload and the last packing wait completed: staging is free, and a failed alpha upload retires buf.
            dev.free();
            staged = false;
            const up_act = mma.activationScale(acts[0 .. 2 * s.experts]);
            const down_act = mma.activationScale(acts[2 * s.experts ..]);
            for (alpha[0 .. 2 * s.experts]) |*v| v.* *= up_act;
            for (alpha[2 * s.experts ..]) |*v| v.* *= down_act;
            try buf.upload(self.at.alpha, std.mem.sliceAsBytes(alpha));
            return .{ .buf = buf, .up_act = up_act, .down_act = down_act };
        }

        fn go(f: C.Function, s: C.Stream, blocks: usize, threads: u32, args: *C.Args) !void {
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = threads } }, s, args);
        }

        /// tf_ck_pack4 and tf_ck_pack4_scales: `count` experts' bytes [n][k/2] and scales [n][k/16] to the mma's tiles.
        fn pack(self: *const Self, s: C.Stream, codes: u64, scales: u64, count: usize, n: usize, k: usize, words: u64, tiles: u64) !void {
            var a: C.Args = .{};
            a.add(codes);
            for ([_]usize{ n, k, 0, k }) |v| a.add(@as(i32, @intCast(v)));
            a.add(words);
            try C.launch.launch(try self.packer.function("tf_ck_pack4"), .{ .grid = .{ .x = @intCast(n / 64), .y = @intCast(k / 64), .z = @intCast(count) }, .block = .{ .x = 256 } }, s, &a);
            const total = count * n * (k / 16);
            var b: C.Args = .{};
            b.add(scales);
            for ([_]usize{ n, k, 0, k }) |v| b.add(@as(i32, @intCast(v)));
            b.add(tiles);
            b.add(@as(i64, @intCast(total)));
            try go(try self.packer.function("tf_ck_pack4_scales"), s, (total + 255) / 256, 256, &b);
        }

        /// tf_ck_quant4: bf16 rows [m][k] to NVFP4 under input scale `act`, codes then scales at `out`.
        fn quant(self: *const Self, s: C.Stream, x: u64, m: usize, k: usize, act: f32, out: u64) !void {
            var a: C.Args = .{};
            a.add(x);
            for ([_]usize{ k, m, k }) |v| a.add(@as(i32, @intCast(v)));
            a.add(1.0 / act);
            a.add(out);
            a.add(out + m * k / 2);
            try go(self.quant_fn, s, (m * (k / 16) + 127) / 128, 128, &a);
        }

        fn expert(self: *const Self, f: C.Function, s: C.Stream, rows: u64, nrows: usize, slots: usize, w: u64, ws: u64, alpha: u64, k: usize, n: usize, plan: C.grouped.Plan, out: u64, items: usize) !void {
            var a: C.Args = .{};
            a.add(rows);
            a.add(rows + nrows * k / 2);
            a.add(@as(i32, @intCast(slots)));
            for ([_]u64{ w, ws, alpha }) |v| a.add(v);
            for ([_]usize{ k, n, self.shape.experts }) |v| a.add(@as(i32, @intCast(v)));
            for ([_]u64{ plan.items, plan.counts, plan.members, out }) |v| a.add(v);
            try go(f, s, mma.grid(items, n, self.sms), mma.block_threads, &a);
        }

        /// One layer: bf16 token rows `x` [rows][hidden] to SwiGLU rows `mid` [pairs][intermediate], then bf16 `out`.
        pub fn run(self: *const Self, s: C.Stream, layer: usize, x: u64, rows: usize, mid: u64, out: u64, plan: C.grouped.Plan, items: usize, pairs: usize) !void {
            const l = self.layers[layer];
            const h = self.shape.hidden;
            const i = self.shape.intermediate;
            const tokens = self.rows_buf.ptr;
            const pair_rows = tokens + self.scratch.pairs_at;
            const alpha = try l.buf.at(self.at.alpha);
            try self.quant(s, x, rows, h, l.up_act, tokens);
            try self.expert(self.up_fn, s, tokens, rows, moe.top, l.buf.ptr, try l.buf.at(self.at.up_s), alpha, h, i, plan, mid, items);
            try self.quant(s, mid, pairs, i, l.down_act, pair_rows);
            try self.expert(self.down_fn, s, pair_rows, pairs, 0, try l.buf.at(self.at.down), try l.buf.at(self.at.down_s), alpha + 8 * self.shape.experts, i, h, plan, out, items);
        }

        pub fn deinit(self: *Self) void {
            for (self.layers) |*l| l.buf.free();
            self.a.free(self.layers);
            self.rows_buf.free();
            self.packer.unload();
            self.mod.unload();
            self.* = undefined;
        }
    };
}
