//! CUDA SiOQ v0.9.8 routed MoE backends (NVFP4 grouped and HSQ4_GAUSS_G16) for Qwen4.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const routing = @import("cuda_experts.zig");
const sf_moe = @import("cuda_safetensors_experts.zig");
const sioq_reader = @import("sioq_reader.zig");
const sioq_gpu = @import("sioq_gpu.zig");

pub const moe_tile: usize = sf_moe.tile;
pub const SignKey = struct { seed: u64, cols: u32 };

fn readScalarF32Le(bytes: []const u8, off: usize, name: []const u8, p: *cfg.Problem) !f32 {
    if (off + 4 > bytes.len) return p.reject(name);
    const v: f32 = @bitCast(std.mem.readInt(u32, bytes[off..][0..4], .little));
    if (!std.math.isFinite(v) or v <= 0) return p.reject(name);
    return v;
}

pub fn MoeTypes(comptime C: type) type {
    return struct {
        pub const Nvfp4Layer = struct {
            up: C.DeviceBuffer,
            down: C.DeviceBuffer,
            up_scale: C.DeviceBuffer,
            down_scale: C.DeviceBuffer,
            view: C.experts.Layer,

            pub fn deinit(self: *Nvfp4Layer) void {
                self.down_scale.free();
                self.up_scale.free();
                self.down.free();
                self.up.free();
                self.* = undefined;
            }
        };

        pub const Nvfp4Moe = struct {
            a: std.mem.Allocator,
            router_mod: C.Module,
            router: C.grouped.Router,
            kernels: C.experts.Nvfp4Experts,
            plan_buf: C.DeviceBuffer,
            plan: C.grouped.Plan,
            route_fn: C.Function,
            mix_fn: C.Function,
            layers: []Nvfp4Layer,
            max_rows: usize,
            experts: usize,
            hidden: usize,
            intermediate: usize,
            moe_prompt: bool,

            pub fn deinit(self: *Nvfp4Moe) void {
                for (self.layers) |*l| l.deinit();
                self.a.free(self.layers);
                self.plan_buf.free();
                self.kernels.unload();
                self.router_mod.unload();
                self.* = undefined;
            }
        };

        pub const Hsq4Layer = struct {
            gu_desc: sioq_gpu.Desc,
            gu_codes: u64,
            gu_super: u64,
            gu_sub: u64,
            gu_sign_ptr: u64,
            dn_desc: sioq_gpu.Desc,
            dn_codes: u64,
            dn_super: u64,
            dn_sub: u64,
            dn_sign_ptr: u64,
        };

        pub const Hsq4Moe = struct {
            route_fn: C.Function,
            mix_fn: C.Function,
            layers: []Hsq4Layer,
            signs_buf: ?C.DeviceBuffer = null,
            experts: usize,
            hidden: usize,
            intermediate: usize,
        };

        pub fn loadNvfp4(
            a: std.mem.Allocator,
            g: anytype,
            sms: usize,
            store: *const sioq_reader.Store,
            idx: *const sioq_gpu.Index,
            rows: usize,
            p: *cfg.Problem,
        ) !Nvfp4Moe {
            const c = g.c;
            try moe.geometry(c);
            const moe_prompt = try @import("sys").environment.read(bool, "TF_QWEN4_CUDA_MOE_PROMPT", true);
            const driver = g.backend.driver;
            const stream = g.backend.stream;

            var router_mod = try C.Module.load(driver, C.kernels.experts);
            errdefer router_mod.unload();
            const router = try C.grouped.Router.resolve(router_mod);

            var kernels = try C.experts.Nvfp4Experts.load(driver, sms);
            errdefer kernels.unload();

            const pl = try sf_moe.planLayout(rows, c.experts, C.grouped.small);
            var plan_buf = try C.DeviceBuffer.alloc(driver, pl.total);
            errdefer plan_buf.free();
            const plan: C.grouped.Plan = .{
                .members = try plan_buf.at(pl.members),
                .items = try plan_buf.at(pl.items),
                .counts = try plan_buf.at(pl.counts),
                .rank = if (pl.wide) try plan_buf.at(pl.rank) else 0,
                .hist = if (pl.wide) try plan_buf.at(pl.hist) else 0,
            };

            const E = c.experts;
            const H = c.hidden;
            const I = c.intermediate;
            const up_layer_bytes = try std.math.mul(usize, try std.math.mul(usize, E, (I / 32) * (H / 32)), 2 * 144 * 4);
            const dn_layer_bytes = try std.math.mul(usize, try std.math.mul(usize, E, (H / 32) * (I / 32)), 144 * 4);
            const up_one = up_layer_bytes / E;
            const dn_one = dn_layer_bytes / E;
            const batch = @min(@as(usize, 32), E);
            const codes_one = I * (H / 2);
            const scales_one = I * (H / 16);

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
            const up_scales = try a.alloc(f32, E * 2);
            defer a.free(up_scales);
            const dn_scales = try a.alloc(f32, E);
            defer a.free(dn_scales);

            const layers = try a.alloc(Nvfp4Layer, c.layers);
            errdefer a.free(layers);
            var loaded: usize = 0;
            errdefer {
                stream.synchronize() catch {};
                for (layers[0..loaded]) |*l| l.deinit();
            }

            const gu_rpe = 2 * I;
            const gu_code_exp = gu_rpe * (H / 2);
            const gu_scale_exp = gu_rpe * (H / 16);
            const gu_code_half = I * (H / 2);
            const gu_scale_half = I * (H / 16);
            const dn_code_exp = H * (I / 2);
            const dn_scale_exp = H * (I / 16);

            var name_buf: [256]u8 = undefined;
            for (layers, 0..) |*slot, layer| {
                const gu_key = try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.gate_up_proj", .{layer});
                const gu_d = idx.moe_by_stem.get(gu_key) orelse return p.reject(gu_key);
                if (!gu_d.isNvfp4() or gu_d.num_experts != E or gu_d.cols != H or gu_d.rows != E * gu_rpe) return p.reject(gu_key);
                const gu_s = try sioq_gpu.resolveSlices(store, gu_d);

                const dn_key = try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.down_proj", .{layer});
                const dn_d = idx.moe_by_stem.get(dn_key) orelse return p.reject(dn_key);
                if (!dn_d.isNvfp4() or dn_d.num_experts != E or dn_d.cols != I or dn_d.rows != E * H) return p.reject(dn_key);
                const dn_s = try sioq_gpu.resolveSlices(store, dn_d);

                const gu_has_aux = gu_s.aux.len >= E * 4;
                const gu_ws2 = if (gu_has_aux) gu_s.aux else gu_s.scales;
                const gu_e4m3 = if (gu_has_aux) gu_s.scales else gu_s.scales[E * 4 ..];
                if (gu_e4m3.len < E * gu_scale_exp or gu_s.data.len < E * gu_code_exp) return p.reject(gu_key);

                const dn_has_aux = dn_s.aux.len >= E * 4;
                const dn_ws2 = if (dn_has_aux) dn_s.aux else dn_s.scales;
                const dn_e4m3 = if (dn_has_aux) dn_s.scales else dn_s.scales[E * 4 ..];
                if (dn_e4m3.len < E * dn_scale_exp or dn_s.data.len < E * dn_code_exp) return p.reject(dn_key);

                for (0..E) |ei| {
                    const gws = try readScalarF32Le(gu_ws2, ei * 4, gu_key, p);
                    up_scales[ei * 2 + 0] = gws;
                    up_scales[ei * 2 + 1] = gws;
                    dn_scales[ei] = try readScalarF32Le(dn_ws2, ei * 4, dn_key, p);
                }

                var up = try C.DeviceBuffer.alloc(driver, up_layer_bytes);
                errdefer {
                    stream.synchronize() catch {};
                    up.free();
                }
                var down = try C.DeviceBuffer.alloc(driver, dn_layer_bytes);
                errdefer {
                    stream.synchronize() catch {};
                    down.free();
                }

                var from: usize = 0;
                while (from < E) {
                    const count = @min(batch, E - from);
                    inline for (0..2) |m| {
                        for (0..count) |i| {
                            const ei = from + i;
                            @memcpy(host_codes[i * codes_one ..][0..codes_one], gu_s.data[ei * gu_code_exp + m * gu_code_half ..][0..codes_one]);
                            @memcpy(host_scales[i * scales_one ..][0..scales_one], gu_e4m3[ei * gu_scale_exp + m * gu_scale_half ..][0..scales_one]);
                        }
                        try dev_codes.upload(0, host_codes[0 .. count * codes_one]);
                        try dev_scales.upload(0, host_scales[0 .. count * scales_one]);
                        try packer.fp4Experts(stream, dev_codes.ptr, dev_scales.ptr, try up.at(from * up_one), count, I, H, 0, H, 2, m);
                        try stream.synchronize();
                    }
                    for (0..count) |i| {
                        const ei = from + i;
                        @memcpy(host_codes[i * codes_one ..][0..codes_one], dn_s.data[ei * dn_code_exp ..][0..codes_one]);
                        @memcpy(host_scales[i * scales_one ..][0..scales_one], dn_e4m3[ei * dn_scale_exp ..][0..scales_one]);
                    }
                    try dev_codes.upload(0, host_codes[0 .. count * codes_one]);
                    try dev_scales.upload(0, host_scales[0 .. count * scales_one]);
                    try packer.fp4Experts(stream, dev_codes.ptr, dev_scales.ptr, try down.at(from * dn_one), count, H, I, 0, I, 1, 0);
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
                    .view = .{ .format = .nvfp4, .up = up.ptr, .down = down.ptr, .up_scale = us.ptr, .down_scale = ds.ptr, .width = I, .dims = H, .experts = E },
                };
                loaded += 1;
            }
            try stream.synchronize();

            return .{
                .a = a,
                .router_mod = router_mod,
                .router = router,
                .kernels = kernels,
                .plan_buf = plan_buf,
                .plan = plan,
                .route_fn = try g.activation.?.module.function("q4_route_ranked"),
                .mix_fn = try g.activation.?.module.function("q4_mix"),
                .layers = layers,
                .max_rows = rows,
                .experts = E,
                .hidden = H,
                .intermediate = I,
                .moe_prompt = moe_prompt,
            };
        }

        pub fn loadHsq4(
            a: std.mem.Allocator,
            g: anytype,
            store: *const sioq_reader.Store,
            idx: *const sioq_gpu.Index,
            self: anytype,
            uploadDescFn: anytype,
            uploadChunkedFn: anytype,
            fillSignsFn: anytype,
            p: *cfg.Problem,
        ) !Hsq4Moe {
            const driver = g.backend.driver;
            var mit = idx.moe_by_stem.iterator();
            while (mit.next()) |kv| {
                const key = try a.dupe(u8, kv.key_ptr.*);
                errdefer a.free(key);
                var tb = try uploadDescFn(driver, store, kv.value_ptr.*);
                errdefer tb.deinit();
                try self.moe.put(a, key, tb);
                try self.owned_keys.append(a, key);
            }
            const c = g.c;
            try moe.geometry(c);
            var moe_sign_offs: std.AutoHashMapUnmanaged(SignKey, usize) = .empty;
            defer moe_sign_offs.deinit(a);
            var moe_sign_floats: usize = 0;
            const layers = try a.alloc(Hsq4Layer, c.layers);
            errdefer a.free(layers);
            var nbuf: [256]u8 = undefined;
            for (layers, 0..) |*slot, li| {
                const gu_k = try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.gate_up_proj", .{li});
                const gu_tb = self.moe.get(gu_k) orelse return p.reject(gu_k);
                const dn_k = try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.experts.down_proj", .{li});
                const dn_tb = self.moe.get(dn_k) orelse return p.reject(dn_k);
                if (!gu_tb.desc.isHsq4G16() or !dn_tb.desc.isHsq4G16()) return p.reject(gu_k);
                inline for (.{ gu_tb.desc, dn_tb.desc }) |dd| {
                    if (dd.usesRotation() and dd.rot_seed_right != 0) {
                        const sk: SignKey = .{ .seed = dd.rot_seed_right, .cols = dd.cols };
                        const gop = try moe_sign_offs.getOrPut(a, sk);
                        if (!gop.found_existing) {
                            gop.value_ptr.* = moe_sign_floats;
                            moe_sign_floats += dd.cols;
                        }
                    }
                }
                slot.* = .{
                    .gu_desc = gu_tb.desc,
                    .gu_codes = gu_tb.data.ptr,
                    .gu_super = gu_tb.scales.ptr,
                    .gu_sub = gu_tb.scales.ptr + @as(u64, gu_tb.desc.rows) * 2,
                    .gu_sign_ptr = 0,
                    .dn_desc = dn_tb.desc,
                    .dn_codes = dn_tb.data.ptr,
                    .dn_super = dn_tb.scales.ptr,
                    .dn_sub = dn_tb.scales.ptr + @as(u64, dn_tb.desc.rows) * 2,
                    .dn_sign_ptr = 0,
                };
            }
            var msbuf: ?C.DeviceBuffer = null;
            errdefer if (msbuf) |*b| b.free();
            if (moe_sign_floats > 0) {
                const hs = try a.alloc(f32, moe_sign_floats);
                defer a.free(hs);
                var sit = moe_sign_offs.iterator();
                while (sit.next()) |kv| fillSignsFn(kv.key_ptr.seed, hs[kv.value_ptr.*..][0..kv.key_ptr.cols]);
                msbuf = try uploadChunkedFn(driver, std.mem.sliceAsBytes(hs));
                for (layers) |*slot| {
                    if (slot.gu_desc.usesRotation() and slot.gu_desc.rot_seed_right != 0) {
                        slot.gu_sign_ptr = msbuf.?.ptr + @as(u64, moe_sign_offs.get(.{ .seed = slot.gu_desc.rot_seed_right, .cols = slot.gu_desc.cols }).?) * @sizeOf(f32);
                    }
                    if (slot.dn_desc.usesRotation() and slot.dn_desc.rot_seed_right != 0) {
                        slot.dn_sign_ptr = msbuf.?.ptr + @as(u64, moe_sign_offs.get(.{ .seed = slot.dn_desc.rot_seed_right, .cols = slot.dn_desc.cols }).?) * @sizeOf(f32);
                    }
                }
            }
            return .{
                .route_fn = try g.activation.?.module.function("q4_route_ranked"),
                .mix_fn = try g.activation.?.module.function("q4_mix"),
                .layers = layers,
                .signs_buf = msbuf,
                .experts = c.experts,
                .hidden = c.hidden,
                .intermediate = c.intermediate,
            };
        }

        pub fn forwardHsq4(self: anytype, hm: *Hsq4Moe, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const hk = self.hsq4_kernels orelse return error.UnsupportedSioqTier;
            const rows = x.rows;
            if (rows == 0 or layer >= hm.layers.len) return error.Qwen4RouterShape;
            const width = hm.hidden;
            const top = moe.top;
            const pairs = try std.math.mul(usize, rows, top);
            const in = try routing.bind(x, rows, width, .bf16);
            const scores = try routing.bind(logits, rows, hm.experts, .bf16);
            const ids = try routing.bind(picks, rows, top, .i32);
            const w = try routing.bind(weights, rows, top, .bf16);
            const gate = try routing.bind(shared_gate, rows, 1, .bf16);
            const residual = try routing.bind(shared, rows, width, .bf16);
            const scratch = try routing.bind(acts, rows, try std.math.mul(usize, top, hm.intermediate), .bf16);
            const out_experts = try routing.bind(expert_out, rows, try std.math.mul(usize, top, width), .bf16);
            const out = try routing.bind(y, rows, width, .bf16);
            const stream = g.backend.stream;
            const lv = &hm.layers[layer];
            try routing.dispatchRoute(C, hm.route_fn, stream, scores, ids, w, rows);
            try self.ensureScratch(stream, rows, width);
            try hk.quantize(stream, in.addr, lv.gu_sign_ptr, self.act_i8.?.ptr, self.act_scales.?.ptr, @intCast(rows), @intCast(width), @intCast(width), lv.gu_desc.usesRotation(), true, false, false);
            try hk.moeGateUpSwiglu(stream, self.act_i8.?.ptr, self.act_scales.?.ptr, lv.gu_codes, lv.gu_super, lv.gu_sub, ids.addr, scratch.addr, @intCast(rows), @intCast(top), @intCast(hm.intermediate), @intCast(width));
            try self.ensureScratch(stream, pairs, hm.intermediate);
            try hk.quantize(stream, scratch.addr, lv.dn_sign_ptr, self.act_i8.?.ptr, self.act_scales.?.ptr, @intCast(pairs), @intCast(hm.intermediate), @intCast(hm.intermediate), lv.dn_desc.usesRotation(), true, false, false);
            try hk.moeDown(stream, self.act_i8.?.ptr, self.act_scales.?.ptr, lv.dn_codes, lv.dn_super, lv.dn_sub, ids.addr, out_experts.addr, @intCast(pairs), @intCast(width), @intCast(hm.intermediate));
            try routing.dispatchMix(C, hm.mix_fn, stream, out_experts, w, residual, gate, out, rows, width);
        }

        pub fn forwardNvfp4(m: *Nvfp4Moe, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            if (rows == 0 or rows > m.max_rows or layer >= m.layers.len) return error.Qwen4RouterShape;
            const width = m.hidden;
            const top = moe.top;
            const pairs = try std.math.mul(usize, rows, top);
            const in = try routing.bind(x, rows, width, .bf16);
            const scores = try routing.bind(logits, rows, m.experts, .bf16);
            const ids = try routing.bind(picks, rows, top, .i32);
            const w = try routing.bind(weights, rows, top, .bf16);
            const gate = try routing.bind(shared_gate, rows, 1, .bf16);
            const residual = try routing.bind(shared, rows, width, .bf16);
            const scratch = try routing.bind(acts, rows, try std.math.mul(usize, top, m.intermediate), .bf16);
            const out_experts = try routing.bind(expert_out, rows, try std.math.mul(usize, top, width), .bf16);
            const out = try routing.bind(y, rows, width, .bf16);
            const stream = g.backend.stream;
            const view = m.layers[layer].view;
            const use_prompt = m.moe_prompt and rows > 16;
            const tile: usize = if (use_prompt) 64 else moe_tile;
            const items = C.grouped.maxItems(pairs, m.experts, tile);
            const up_in: C.experts.Rows = .{ .x = in.addr, .stride = width, .slots = top };
            const dn_in: C.experts.Rows = .{ .x = scratch.addr, .stride = m.intermediate, .slots = 0 };
            const grouped: C.experts.Grouped = .{ .nvfp4 = &m.kernels };
            try routing.dispatchRoute(C, m.route_fn, stream, scores, ids, w, rows);
            try m.router.route(stream, ids.addr, pairs, m.experts, tile, m.plan);
            if (use_prompt) {
                try grouped.prompt(stream, .up, up_in, view, m.plan, scratch.addr, items, pairs, tile, -1);
                try grouped.prompt(stream, .down_bf16, dn_in, view, m.plan, out_experts.addr, items, pairs, tile, -1);
            } else {
                try grouped.decode(stream, .up, up_in, view, m.plan, scratch.addr, items, pairs, tile, -1);
                try grouped.decode(stream, .down_bf16, dn_in, view, m.plan, out_experts.addr, items, pairs, tile, -1);
            }
            try routing.dispatchMix(C, m.mix_fn, stream, out_experts, w, residual, gate, out, rows, width);
        }
    };
}
