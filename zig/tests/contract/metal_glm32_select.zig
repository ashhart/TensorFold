//! Kernel contract probes & planted red controls for GLM float32 router, route select, grammar mask and argmax.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const bits = @import("metal_glm_bits.zig");
const rig_ = @import("rig.zig");
const m32 = @import("metal_glm32.zig");
const c = contract.spec;
const g = contract.gates;
const lin32 = tf.glm.linear32;

const router_shapes = [_]c.Shape{ .{ .rows = 4, .n = 16, .k = 128 }, .{ .rows = 1, .n = 32, .k = 64 }, .{ .rows = 6, .n = 16, .k = 256 } };
const sel_shapes = [_]c.Shape{ .{ .rows = 4, .n = 16, .k = 4 }, .{ .rows = 1, .n = 32, .k = 8 }, .{ .rows = 6, .n = 288, .k = 8 } };
const draw_shapes = [_]c.Shape{ .{ .rows = 4, .n = 256, .k = 1 }, .{ .rows = 1, .n = 192, .k = 1 }, .{ .rows = 6, .n = 512, .k = 1 } };

const RouterCase = struct {
    pipe: mtl.Pipeline,
    ctrl: ?g.Gate = null,
    label: []const u8,

    fn init(s: *bits.Suite, ctrl: ?g.Gate) !RouterCase {
        const raw = try m32.requireSource(s, sources.glm32_draw);
        const text = if (ctrl == null)
            try s.a.dupe(u8, raw)
        else
            try bits.edited(s.a, raw, "glm32_router_logits_f32", "acc += xr[k0 + tm] * float(rp[base + tm * 4u + tn]);", "acc = float(bfloat(acc + xr[k0 + tm] * float(rp[base + tm * 4u + tn])));");
        defer s.a.free(text);
        return .{ .pipe = try m32.pipePrecise(s.device, text, "glm32_router_logits_f32"), .ctrl = ctrl, .label = nameOf(ctrl) };
    }

    fn nameOf(ctrl: ?g.Gate) []const u8 {
        return if (ctrl != null)
            "control: glm launch act32 draw glm32_router_logits_f32 bf16 accumulator"
        else
            "glm launch act32 draw glm32_router_logits_f32";
    }

    pub fn deinit(x: *RouterCase) void {
        x.pipe.deinit();
    }
    pub fn controlGate(x: *const RouterCase) ?g.Gate {
        return x.ctrl;
    }
    pub fn spec(x: *const RouterCase) c.Spec {
        return .{ .name = x.label, .accum = .f32, .depth = m32.depthK, .ops = 2, .out = .f32, .served = &router_shapes };
    }
    pub fn plan(_: *const RouterCase, s: c.Shape) ?m32.Plan {
        var p: m32.Plan = .{};
        _ = p.add(.input, s.rows * s.k * 4);
        _ = p.add(.input, s.n * s.k * 2);
        _ = p.add(.output, s.rows * s.n * 4);
        p.out_count = s.rows * s.n;
        return p;
    }
    pub fn fill(_: *const RouterCase, s: c.Shape, f: g.Fill, seed: u64, data: [][]u8) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const xs = std.mem.bytesAsSlice(f32, data[0]);
        const rp = std.mem.bytesAsSlice(u16, data[1]);
        if (f == .stress) {
            for (0..s.rows) |r| m32.fillStressPair(xs[r * s.k ..][0..s.k], seed + r);
            @memset(rp, bits.bf(1.0));
        } else {
            m32.fillRandF32(xs, seed, 2.0);
            for (rp) |*w| w.* = bits.bf((rnd.float(f32) - 0.5) * 0.5);
            if (f == .nonfinite) {
                xs[0] = std.math.nan(f32);
                if (s.rows > 1) xs[s.k] = std.math.inf(f32);
                if (s.rows > 2) xs[2 * s.k] = -std.math.inf(f32);
            }
        }
    }
    pub fn encode(x: *const RouterCase, e: mtl.ComputeEncoder, r: []const rig_.Ref, s: c.Shape) void {
        e.setPipeline(x.pipe);
        for (r, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        const rows: u32 = @intCast(s.rows);
        const n: u32 = @intCast(s.n);
        const k: u32 = @intCast(s.k);
        e.setValue(lin32.RouterArgs{ .rows = rows, .e_out = n, .k = k }, 3);
        e.dispatchGroups(mtl.Size.of((n + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
    }
    pub fn reference(_: *const RouterCase, s: c.Shape, data: [][]u8, want: []f64, mag: []f64) !void {
        const xs = std.mem.bytesAsSlice(f32, data[0]);
        const rp = std.mem.bytesAsSlice(u16, data[1]);
        const iters = s.k / 32;
        for (0..s.rows) |r| for (0..s.n) |e_i| {
            const q = e_i / 4;
            const tn = e_i % 4;
            var acc: f64 = 0;
            var mg: f64 = 0;
            for (0..iters) |i| for (0..8) |thr| for (0..4) |tm| {
                const idx = ((q * 8 + thr) * iters + i) * 16 + tm * 4 + tn;
                const t = @as(f64, xs[r * s.k + 32 * i + 4 * thr + tm]) * c.fromBf16(rp[idx]);
                acc += t;
                mg += @abs(t);
            };
            want[r * s.n + e_i] = acc;
            mag[r * s.n + e_i] = mg;
        };
    }
    pub fn simulate(_: *const RouterCase, s: c.Shape, data: [][]u8, acc: c.Accum, order: g.Order, out: []f64) !void {
        const xs = std.mem.bytesAsSlice(f32, data[0]);
        const rp = std.mem.bytesAsSlice(u16, data[1]);
        const iters = s.k / 32;
        var terms: [256]f64 = undefined;
        for (0..s.rows) |r| for (0..s.n) |e_i| {
            const q = e_i / 4;
            const tn = e_i % 4;
            var ti: usize = 0;
            for (0..iters) |i| for (0..8) |thr| for (0..4) |tm| {
                const idx = ((q * 8 + thr) * iters + i) * 16 + tm * 4 + tn;
                terms[ti] = @as(f64, xs[r * s.k + 32 * i + 4 * thr + tm]) * c.fromBf16(rp[idx]);
                ti += 1;
            };
            out[r * s.n + e_i] = m32.sumOrder(acc, order, terms[0..s.k]);
        };
    }
};

const RuleOp = enum { route_select, grammar_mask, argmax };

const RuleCase = struct {
    op: RuleOp,
    pipe: mtl.Pipeline,
    ctrl: ?g.Gate = null,
    label: []const u8,

    fn init(s: *bits.Suite, op: RuleOp, ctrl: ?g.Gate) !RuleCase {
        const raw = try m32.requireSource(s, sources.glm32_draw);
        const fn_name: [:0]const u8 = switch (op) {
            .route_select => "glm32_route_select_f32",
            .grammar_mask => "glm32_grammar_mask_f32",
            .argmax => "glm32_argmax_f32",
        };
        const text = if (ctrl == null) try s.a.dupe(u8, raw) else switch (op) {
            .route_select => try bits.edited(s.a, raw, "glm32_route_select_f32", "* a.routed_scale;", ";"),
            .grammar_mask => try bits.edited(s.a, raw, "glm32_grammar_mask_f32", "row[t] = -INFINITY;", "row[t] = 0.0f;"),
            .argmax => try bits.edited(s.a, raw, "glm32_argmax_f32", "const float v = x[i];", "const float v = float(bfloat(x[i]));"),
        };
        defer s.a.free(text);
        return .{ .op = op, .pipe = try m32.pipePrecise(s.device, text, fn_name), .ctrl = ctrl, .label = nameOf(op, ctrl) };
    }

    fn nameOf(op: RuleOp, ctrl: ?g.Gate) []const u8 {
        if (ctrl != null) return switch (op) {
            .route_select => "control: glm launch act32 draw glm32_route_select_f32 drops routed_scale",
            .grammar_mask => "control: glm launch act32 draw glm32_grammar_mask_f32 masks to zero",
            .argmax => "control: glm launch act32 draw glm32_argmax_f32 bf16 truncation",
        };
        return switch (op) {
            .route_select => "glm launch act32 draw glm32_route_select_f32",
            .grammar_mask => "glm launch act32 draw glm32_grammar_mask_f32",
            .argmax => "glm launch act32 draw glm32_argmax_f32",
        };
    }

    pub fn deinit(x: *RuleCase) void {
        x.pipe.deinit();
    }
    pub fn controlGate(x: *const RuleCase) ?g.Gate {
        return x.ctrl;
    }
    pub fn spec(x: *const RuleCase) c.Spec {
        return switch (x.op) {
            .route_select => .{ .name = x.label, .accum = .none, .depth = m32.depthOne, .out = .raw, .nan = .{ .stated = "NaN logits never beat finite experts; ties pick lower expert id" }, .served = &sel_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "top-k selection" } },
            .grammar_mask => .{ .name = x.label, .accum = .none, .depth = m32.depthOne, .out = .raw, .in_place = true, .nan = .{ .stated = "disallowed logits become -inf; allowed logits preserve exact bits including NaN/Inf" }, .served = &draw_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "bitwise mask" } },
            .argmax => .{ .name = x.label, .accum = .none, .depth = m32.depthOne, .out = .raw, .nan = .{ .stated = "NaN never wins over finite/-inf; ties pick lower token id; distinguishes f32 near-ties" }, .served = &draw_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = "comparison reduction" } },
        };
    }
    pub fn plan(x: *const RuleCase, s: c.Shape) ?m32.Plan {
        var p: m32.Plan = .{};
        switch (x.op) {
            .route_select => {
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.input, s.n * 4);
                _ = p.add(.output, s.rows * s.k * 4);
                _ = p.add(.output, s.rows * s.k * 4);
                p.out_count = s.rows * s.k * 8;
            },
            .grammar_mask => {
                const words = (s.n + 31) / 32;
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.input, s.rows * words * 4);
                _ = p.add(.output, s.rows * s.n * 4);
                p.out_count = s.rows * s.n * 4;
            },
            .argmax => {
                _ = p.add(.input, s.rows * s.n * 4);
                _ = p.add(.output, s.rows * 4);
                p.out_count = s.rows * 4;
            },
        }
        return p;
    }
    pub fn fill(x: *const RuleCase, s: c.Shape, f: g.Fill, seed: u64, data: [][]u8) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        switch (x.op) {
            .route_select => {
                const lg = std.mem.bytesAsSlice(f32, data[0]);
                const bi = std.mem.bytesAsSlice(f32, data[1]);
                m32.fillRandF32(lg, seed, 3.0);
                m32.fillRandF32(bi, seed + 1, 0.5);
                if (f == .nonfinite) {
                    lg[0] = std.math.nan(f32);
                    if (s.rows > 1) lg[s.n + 2] = std.math.inf(f32);
                    if (s.rows > 2) lg[2 * s.n + 3] = -std.math.inf(f32);
                }
            },
            .grammar_mask => {
                const lg = std.mem.bytesAsSlice(f32, data[0]);
                const bm = std.mem.bytesAsSlice(u32, data[1]);
                m32.fillRandF32(lg, seed, 4.0);
                for (bm) |*w| w.* = rnd.int(u32) | 1;
                if (f == .nonfinite) {
                    lg[0] = std.math.nan(f32);
                    lg[1] = std.math.inf(f32);
                    if (s.rows > 1) lg[s.n] = -std.math.inf(f32);
                }
            },
            .argmax => {
                const lg = std.mem.bytesAsSlice(f32, data[0]);
                m32.fillRandF32(lg, seed, 1.0);
                for (0..s.rows) |r| {
                    lg[r * s.n + 5] = 2.0;
                    lg[r * s.n + 7] = 2.0 + @as(f32, 0x1p-16);
                }
                if (f == .nonfinite) {
                    lg[0] = std.math.nan(f32);
                    if (s.rows > 1) lg[s.n + 3] = std.math.inf(f32);
                    if (s.rows > 2) for (lg[2 * s.n ..][0..s.n]) |*v| {
                        v.* = std.math.nan(f32);
                    };
                }
            },
        }
    }
    pub fn encode(x: *const RuleCase, e: mtl.ComputeEncoder, r: []const rig_.Ref, s: c.Shape) void {
        const rows: u32 = @intCast(s.rows);
        const n: u32 = @intCast(s.n);
        const k: u32 = @intCast(s.k);
        switch (x.op) {
            .route_select => {
                e.setPipeline(x.pipe);
                for (r, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
                e.setValue(lin32.RouteSelArgs{ .rows = rows, .experts = n, .topk = k, .norm_topk = 1, .routed_scale = 2.5 }, 4);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(32, 1, 1));
            },
            .grammar_mask => {
                @memcpy(r[2].buf.contents()[r[2].off..][0 .. s.rows * s.n * 4], r[0].buf.contents()[r[0].off..][0 .. s.rows * s.n * 4]);
                e.setPipeline(x.pipe);
                e.setBuffer(r[2].buf, r[2].off, 0);
                e.setBuffer(r[1].buf, r[1].off, 1);
                const words: u32 = (n + 31) / 32;
                e.setValue([4]u32{ n, words, rows, 0 }, 2);
                e.dispatchGroups(mtl.Size.of((words + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
            },
            .argmax => {
                e.setPipeline(x.pipe);
                e.setBuffer(r[0].buf, r[0].off, 0);
                e.setBuffer(r[1].buf, r[1].off, 1);
                e.setValue(n, 2);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            },
        }
    }
    pub fn reference(_: *const RuleCase, _: c.Shape, _: [][]u8, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn check(x: *const RuleCase, _: g.Gate, s: c.Shape, data: [][]u8, out: []const u8) !?[]const u8 {
        switch (x.op) {
            .route_select => {
                const lg = std.mem.bytesAsSlice(f32, data[0]);
                const bi = std.mem.bytesAsSlice(f32, data[1]);
                const n_pk = s.rows * s.k;
                const got_p = std.mem.bytesAsSlice(i32, out[0 .. n_pk * 4]);
                const got_w = std.mem.bytesAsSlice(f32, out[n_pk * 4 ..][0 .. n_pk * 4]);
                for (0..s.rows) |r| {
                    var used: [512]bool = @splat(false);
                    var ww: [16]f64 = undefined;
                    var tot: f64 = 0;
                    for (0..s.k) |kk| {
                        var best: f64 = -std.math.inf(f64);
                        var bid: usize = s.n;
                        var bsc: f64 = 0;
                        for (0..s.n) |id| {
                            if (used[id]) continue;
                            const sc = m32.sigF64(lg[r * s.n + id]);
                            const cr = sc + @as(f64, bi[id]);
                            if (cr > best or (cr == best and id < bid)) {
                                best = cr;
                                bid = id;
                                bsc = sc;
                            }
                        }
                        if (got_p[r * s.k + kk] != @as(i32, @intCast(bid))) return "route_select pick mismatch";
                        if (bid < s.n) used[bid] = true;
                        ww[kk] = if (bid < s.n) bsc else 0;
                        tot += ww[kk];
                    }
                    for (0..s.k) |kk| {
                        const exp_w = (ww[kk] / tot) * 2.5;
                        if (@abs(@as(f64, got_w[r * s.k + kk]) - exp_w) > 1e-4) return "route_select weight mismatch";
                    }
                }
                return null;
            },
            .grammar_mask => {
                const src = std.mem.bytesAsSlice(u32, data[0]);
                const bm = std.mem.bytesAsSlice(u32, data[1]);
                const dst = std.mem.bytesAsSlice(u32, out);
                const words = (s.n + 31) / 32;
                for (0..s.rows) |r| for (0..s.n) |t| {
                    const ok = ((bm[r * words + t / 32] >> @intCast(t % 32)) & 1) != 0;
                    const want_bits: u32 = if (ok) src[r * s.n + t] else @bitCast(-std.math.inf(f32));
                    if (dst[r * s.n + t] != want_bits) return "grammar_mask bit mismatch";
                };
                return null;
            },
            .argmax => {
                const lg = std.mem.bytesAsSlice(f32, data[0]);
                const picks = std.mem.bytesAsSlice(u32, out);
                for (0..s.rows) |r| {
                    var best: f32 = -std.math.inf(f32);
                    var at: u32 = std.math.maxInt(u32);
                    for (0..s.n) |i| {
                        const v = lg[r * s.n + i];
                        if (!std.math.isNan(v) and (at == std.math.maxInt(u32) or v > best or (v == best and i < at))) {
                            best = v;
                            at = @intCast(i);
                        }
                    }
                    const want_id = if (at == std.math.maxInt(u32)) 0 else at;
                    if (picks[r] != want_id) return "argmax pick mismatch";
                }
                return null;
            },
        }
    }
};

pub fn collect(s: *bits.Suite, only: ?[]const u8) !void {
    if (s.wanted(only, RouterCase.nameOf(null))) try m32.addCase(s, RouterCase, try RouterCase.init(s, null));
    if (s.wanted(only, RouterCase.nameOf(.sums))) try m32.addCase(s, RouterCase, try RouterCase.init(s, .sums));
    for ([_]RuleOp{ .route_select, .grammar_mask, .argmax }) |op| {
        if (s.wanted(only, RuleCase.nameOf(op, null))) try m32.addCase(s, RuleCase, try RuleCase.init(s, op, null));
    }
    for ([_]RuleOp{ .route_select, .grammar_mask, .argmax }) |op| {
        if (s.wanted(only, RuleCase.nameOf(op, .shapes))) try m32.addCase(s, RuleCase, try RuleCase.init(s, op, .shapes));
    }
}
