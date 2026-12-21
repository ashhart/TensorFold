//! Contract suite and Gate 5 limits for Inkling 2 Small Metal 4 NAX logits, router, AR+norm, and prefill GEMM.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const rows_mod = contract.rows;
const bf = contract.bf16_round.bf16;
const rig_ = @import("rig.zig");
const controls = @import("metal_inkling2_small_nax_controls.zig");
const exl3_src = @import("inkling2_exl3_metal");
const small_plan = @import("inkling2_small_ops_plan");
const tf = @import("tensorfold");
const ink_host = tf.inkling2_metal_host;

const H: usize = 4608;
const E: usize = 384;
const TOPK: usize = 8;
const BLOCKS: usize = 8;

const DenseArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
const TopkArgs = extern struct { rows: u32 };
const ArNormArgs = extern struct { sources: u32, rows: u32, blocks_stride: u32, partial_stride: u32 };

pub const Kind = enum {
    logits_1,
    logits_16,
    router_decode,
    router_f32_64,
    ar_norm,
    dense_prefill,
};

fn depthOf(s: c.Shape) usize {
    return s.k + 64;
}

fn roundSlice(vals: []f32) void {
    for (vals) |*v| v.* = c.fromBf16(c.toBf16(v.*));
}

fn checkLimitSet(a: std.mem.Allocator, device: mtl.Device, text: []const u8, specs: []const controls.LimitSpec, only: ?[]const u8) !usize {
    var any = false;
    for (specs) |lim| {
        const full = try std.fmt.allocPrint(a, "metal inkling2 small_nax {s}", .{lim.name});
        defer a.free(full);
        if (only == null or std.mem.indexOf(u8, full, only.?) != null) {
            any = true;
            break;
        }
    }
    if (!any) return 0;
    const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const cap = mtl.objc.msg(usize, device.id, "maxThreadgroupMemoryLength", .{});
    var problems: usize = 0;
    for (specs) |lim| {
        const full = try std.fmt.allocPrint(a, "metal inkling2 small_nax {s}", .{lim.name});
        defer a.free(full);
        if (only) |needle| if (std.mem.indexOf(u8, full, needle) == null) continue;
        const p = mtl.Pipeline.init(device, lib, lim.name, false) catch |err| {
            std.debug.print("FAIL limits here {s}: pipeline error ({t})\n", .{ full, err });
            problems += 1;
            continue;
        };
        defer p.deinit();
        const tg = rig_.tgMemory(p);
        const bad = p.simdWidth() != 32 or p.maxThreads() < lim.threads or tg > lim.tg_memory or lim.tg_memory > cap or tg > cap;
        if (bad) problems += 1;
        std.debug.print("{s} limits here {s}: simd {d}, {d} threads (max {d}), {d} tg bytes (decl {d}, cap {d})\n", .{
            if (bad) "FAIL" else "PASS", full, p.simdWidth(), lim.threads, p.maxThreads(), tg, lim.tg_memory, cap,
        });
    }
    return problems;
}

/// Gate 5 launch limits across all 41 Inkling 2 Small Metal 4 NAX kernels (skipped cleanly pre-M5).
pub fn limits(a: std.mem.Allocator, device: mtl.Device, only: ?[]const u8) !usize {
    if (!device.tensorUnits()) return 0;
    const f32_text = try std.mem.concat(a, u8, &.{ exl3_src.dense_units, ink_host.small_f32_kernels.dense_f32_suffix });
    defer a.free(f32_text);
    const exl3_text = try std.mem.concat(a, u8, &.{
        ink_host.small_exl3_kernels.exl3_prefix,
        exl3_src.experts_exl3_units,
        ink_host.small_exl3_kernels.exl3_small_suffix,
        ink_host.small_exl3_prefill.exl3_prefill_suffix,
    });
    defer a.free(exl3_text);
    const q8_text = try std.mem.concat(a, u8, &.{ exl3_src.dense_units, ink_host.small_q8_dense.q8_metal_source });
    defer a.free(q8_text);
    var problems = try checkLimitSet(a, device, f32_text, &controls.f32_limits, only);
    problems += try checkLimitSet(a, device, exl3_text, &controls.exl3_limits, only);
    problems += try checkLimitSet(a, device, q8_text, &controls.q8_limits, only);
    return problems;
}

pub const Probe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: rig_.Rig,
    kind: Kind,
    ctl: ?controls.F32Control,
    pipe: mtl.Pipeline,
    aux_pipe: ?mtl.Pipeline = null,
    shape: c.Shape = undefined,
    served: [3]c.Shape = undefined,
    served_len: usize = 0,
    f: [4][]f32 = @splat(&.{}),
    refs: [4]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    aux_out: rig_.Ref = undefined,
    nan_keys_run: bool = false,

    fn setServed(self: *Probe, list: []const c.Shape) void {
        @memcpy(self.served[0..list.len], list);
        self.served_len = list.len;
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, ctl: ?controls.F32Control) !Probe {
        const suffix = if (ctl) |ct|
            try controls.f32Source(a, ink_host.small_f32_kernels.dense_f32_suffix, ct)
        else
            try a.dupe(u8, ink_host.small_f32_kernels.dense_f32_suffix);
        defer a.free(suffix);
        const text = try std.mem.concat(a, u8, &.{ exl3_src.dense_units, suffix });
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const sym: [:0]const u8 = switch (kind) {
            .logits_1 => "tf_ink2_small_logits_units_1",
            .logits_16 => "tf_ink2_small_logits_units_16",
            .router_decode => "tf_ink2_small_router_decode",
            .router_f32_64 => "tf_ink2_small_router_f32_64",
            .ar_norm => "tf_ink2_small_ar_norm",
            .dense_prefill => "tf_ink2_small_dense_prefill",
        };
        const pipe = try mtl.Pipeline.init(device, lib, sym, false);
        errdefer pipe.deinit();
        const aux: ?mtl.Pipeline = if (kind == .router_decode or kind == .router_f32_64)
            try mtl.Pipeline.init(device, lib, "tf_ink2_small_router_topk", false)
        else
            null;
        var self: Probe = .{ .a = a, .arena = .init(a), .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .ctl = ctl, .pipe = pipe, .aux_pipe = aux };
        switch (kind) {
            .logits_1 => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 1, .n = 90, .k = 512 } }),
            .logits_16 => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 5, .n = 90, .k = 512 }, .{ .rows = 17, .n = 64, .k = 512 } }),
            .router_decode => self.setServed(&.{ .{ .rows = 1, .n = TOPK, .k = H }, .{ .rows = 5, .n = TOPK, .k = H } }),
            .router_f32_64 => self.setServed(&.{ .{ .rows = 1, .n = TOPK, .k = H }, .{ .rows = 17, .n = TOPK, .k = H }, .{ .rows = 65, .n = TOPK, .k = H } }),
            .ar_norm => self.setServed(&.{ .{ .rows = 1, .n = H, .k = 2 }, .{ .rows = 3, .n = H, .k = 5 }, .{ .rows = 5, .n = H, .k = 9 } }),
            .dense_prefill => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 17, .n = 160, .k = 256 }, .{ .rows = 65, .n = 128, .k = 256 } }),
        }
        return self;
    }

    pub fn deinit(self: *Probe) void {
        self.rig.deinit();
        self.arena.deinit();
        if (self.aux_pipe) |p| p.deinit();
        self.pipe.deinit();
    }

    const vt_checked = g.hooks(Probe);
    const vt_plain = blk: {
        var vt = g.hooks(Probe);
        vt.check = null;
        break :blk vt;
    };

    pub fn label(kind: Kind) []const u8 {
        return switch (kind) {
            .logits_1 => "metal inkling2 small_nax tf_ink2_small_logits_units_1",
            .logits_16 => "metal inkling2 small_nax tf_ink2_small_logits_units_16",
            .router_decode => "metal inkling2 small_nax tf_ink2_small_router_decode",
            .router_f32_64 => "metal inkling2 small_nax tf_ink2_small_router_f32_64",
            .ar_norm => "metal inkling2 small_nax tf_ink2_small_ar_norm",
            .dense_prefill => "metal inkling2 small_nax tf_ink2_small_dense_prefill",
        };
    }

    pub fn kernel(self: *Probe) g.Kernel {
        const is_router = self.kind == .router_decode or self.kind == .router_f32_64;
        const out_elem: c.Elem = if (self.kind == .ar_norm or self.kind == .dense_prefill) .bf16 else .f32;
        return .{
            .ctx = self,
            .vt = if (is_router) &vt_checked else &vt_plain,
            .control = if (self.ctl != null) .shapes else null,
            .spec = .{
                .name = if (self.ctl) |ct| controls.f32Name(ct) else label(self.kind),
                .accum = .f32,
                .depth = depthOf,
                .ops = if (self.kind == .ar_norm) 96 else 16,
                .mids = if (self.kind == .dense_prefill) 0 else 2,
                .out = out_elem,
                .served = self.served[0..self.served_len],
                .nan = if (is_router)
                    .{ .stated = "a NaN key runs the serial fallback and propagates NaN to normalized weights" }
                else
                    .propagate,
                .sums = if (self.kind == .dense_prefill) .{} else .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "nonlinear ops, BF16 nodes or direct FP64 reference check" },
            },
        };
    }

    pub fn count(self: *Probe) usize {
        return self.shape.rows * self.shape.n;
    }

    fn floats(self: *Probe, n: usize, rng: std.Random, scale: f32) ![]f32 {
        const out = try self.arena.allocator().alloc(f32, n);
        for (out) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
        return out;
    }

    fn inBuf(self: *Probe, vals: []const f32, as_bf: bool) !rig_.Ref {
        if (!as_bf) return self.rig.input(std.mem.sliceAsBytes(vals));
        const bits = try self.arena.allocator().alloc(u16, vals.len);
        for (bits, vals) |*b, v| b.* = c.toBf16(v);
        return self.rig.input(std.mem.sliceAsBytes(bits));
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 80) return false;
        var ok = false;
        for (self.served[0..self.served_len]) |s| if (s.n == shape.n and s.k == shape.k) {
            ok = true;
            break;
        };
        if (!ok) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.f = @splat(&.{});
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const r = shape.rows;
        const n = shape.n;
        const k = shape.k;
        const nf = fill == .nonfinite;
        switch (self.kind) {
            .logits_1, .logits_16, .dense_prefill => {
                self.f[0] = try self.floats(r * k, rng, 0.5);
                self.f[1] = try self.floats(n * k, rng, 0.5);
                if (fill == .stress and self.kind == .dense_prefill) {
                    @memset(self.f[0], 0);
                    @memset(self.f[1], 1);
                    for (0..r) |row| {
                        self.f[0][row * k + 0] = 32768.0;
                        self.f[0][row * k + 32] = -4.0;
                        self.f[0][row * k + 64] = -4.0;
                        self.f[0][row * k + 128] = -32768.0;
                        self.f[0][row * k + 192] = 2.0;
                    }
                }
                roundSlice(self.f[0]);
                roundSlice(self.f[1]);
                if (nf) self.f[0][0] = std.math.nan(f32);
                self.refs[0] = try self.inBuf(self.f[0], true);
                self.refs[1] = try self.inBuf(self.f[1], true);
                self.out = try self.rig.output(self.count() * (if (self.kind == .dense_prefill) @as(usize, 2) else 4));
            },
            .router_decode, .router_f32_64 => {
                self.f[0] = try self.floats(r * H, rng, 0.25);
                self.f[1] = try self.floats(E * H, rng, 0.25);
                self.f[2] = try self.floats(E, rng, 0.25);
                roundSlice(self.f[0]);
                roundSlice(self.f[1]);
                if (nf) self.f[0][0] = std.math.nan(f32);
                self.refs[0] = try self.inBuf(self.f[0], true);
                self.refs[1] = try self.inBuf(self.f[1], true);
                self.refs[2] = try self.inBuf(self.f[2], false);
                self.refs[3] = try self.rig.scratch(r * E * 4);
                self.aux_out = try self.rig.scratch(r * TOPK * 4);
                self.out = try self.rig.output(r * TOPK * 4);
            },
            .ar_norm => {
                self.f[0] = try self.floats(r * BLOCKS * H, rng, 0.25);
                self.f[1] = try self.floats(r * H, rng, 0.25);
                self.f[2] = try self.floats(H, rng, 0.25);
                self.f[3] = try self.floats(H, rng, 0.5);
                roundSlice(self.f[0]);
                roundSlice(self.f[3]);
                if (nf) self.f[1][0] = std.math.nan(f32);
                self.refs[0] = try self.inBuf(self.f[0], true);
                self.refs[1] = try self.inBuf(self.f[1], false);
                self.refs[2] = try self.inBuf(self.f[2], false);
                self.refs[3] = try self.inBuf(self.f[3], true);
                self.out = try self.rig.output(r * H * 2);
            },
        }
        return true;
    }

    pub fn run(self: *Probe) !void {
        const pass = self.rig.begin();
        const e = pass.e;
        const r: u32 = @intCast(self.shape.rows);
        const n: u32 = @intCast(self.shape.n);
        const k: u32 = @intCast(self.shape.k);
        switch (self.kind) {
            .logits_1, .logits_16 => {
                e.setPipeline(self.pipe);
                e.setBuffer(self.refs[0].buf, self.refs[0].off, 0);
                e.setBuffer(self.refs[1].buf, self.refs[1].off, 1);
                e.setBuffer(self.out.buf, self.out.off, 2);
                e.setValue(DenseArgs{ .rows = r, .n = n, .k = k, .ldy = n }, 3);
                const br: u32 = if (self.kind == .logits_1) 1 else 16;
                e.dispatchGroups(mtl.Size.of((n + 31) / 32, (r + br - 1) / br, 1), mtl.Size.of(256, 1, 1));
            },
            .router_decode, .router_f32_64 => {
                e.setPipeline(self.pipe);
                e.setBuffer(self.refs[0].buf, self.refs[0].off, 0);
                e.setBuffer(self.refs[1].buf, self.refs[1].off, 1);
                e.setBuffer(self.refs[3].buf, self.refs[3].off, 2);
                e.setValue(DenseArgs{ .rows = r, .n = E, .k = H, .ldy = E }, 3);
                if (self.kind == .router_decode) {
                    e.dispatchGroups(mtl.Size.of((E + 7) / 8, r, 1), mtl.Size.of(256, 1, 1));
                } else {
                    e.dispatchGroups(mtl.Size.of((E + 31) / 32, (r + 63) / 64, 1), mtl.Size.of(256, 1, 1));
                }
                e.barrier();
                e.setPipeline(self.aux_pipe.?);
                e.setBuffer(self.refs[3].buf, self.refs[3].off, 0);
                e.setBuffer(self.refs[2].buf, self.refs[2].off, 1);
                e.setBuffer(self.aux_out.buf, self.aux_out.off, 2);
                e.setBuffer(self.out.buf, self.out.off, 3);
                e.setValue(TopkArgs{ .rows = r }, 4);
                e.dispatchGroups(mtl.Size.of(r, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .ar_norm => {
                e.setPipeline(self.pipe);
                for (0..4) |i| e.setBuffer(self.refs[i].buf, self.refs[i].off, i);
                e.setBuffer(self.out.buf, self.out.off, 4);
                e.setValue(ArNormArgs{ .sources = k, .rows = r, .blocks_stride = BLOCKS * H, .partial_stride = H }, 5);
                e.dispatchGroups(mtl.Size.of(r, 1, 1), mtl.Size.of(192, 1, 1));
            },
            .dense_prefill => {
                e.setPipeline(self.pipe);
                e.setBuffer(self.refs[0].buf, self.refs[0].off, 0);
                e.setBuffer(self.refs[1].buf, self.refs[1].off, 1);
                e.setBuffer(self.out.buf, self.out.off, 2);
                e.setValue(DenseArgs{ .rows = r, .n = n, .k = k, .ldy = n }, 3);
                e.dispatchGroups(mtl.Size.of((n + 127) / 128, (r + 63) / 64, 1), mtl.Size.of(256, 1, 1));
            },
        }
        try self.rig.finish(pass);
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        const r = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        switch (self.kind) {
            .logits_1, .logits_16, .dense_prefill => {
                for (0..r) |row| for (0..n) |col| {
                    var sum: f64 = 0;
                    var mg: f64 = 0;
                    for (0..k) |d| {
                        const term = @as(f64, self.f[0][row * k + d]) * @as(f64, self.f[1][col * k + d]);
                        sum += term;
                        mg += @abs(term);
                    }
                    const idx = row * n + col;
                    want[idx] = if (self.kind == .dense_prefill) bf(sum) else 30.0 * std.math.tanh(bf(sum) / 30.0);
                    mag[idx] = mg;
                };
            },
            .router_decode, .router_f32_64 => {
                const ids_tmp = try self.a.alloc(u32, r * TOPK);
                defer self.a.free(ids_tmp);
                small_plan.routerRef(self.f[0], self.f[1], self.f[2], r, ids_tmp, want);
                for (mag, want) |*m, w| m.* = 10 * @abs(w) + 1e-5;
            },
            .ar_norm => {
                const ar_tmp = try self.a.alloc(f64, H);
                defer self.a.free(ar_tmp);
                for (0..r) |row| {
                    small_plan.arRef(self.f[0][row * BLOCKS * H ..][0 .. BLOCKS * H], self.f[1][row * H ..][0..H], self.f[2], k, 1, ar_tmp);
                    var ss: f64 = 0;
                    for (ar_tmp) |v| ss += v * v;
                    const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + 1e-6);
                    for (0..H) |d| {
                        const out_v = bf(@as(f64, self.f[3][d]) * (ar_tmp[d] * inv));
                        want[row * H + d] = out_v;
                        mag[row * H + d] = 10 * @abs(out_v) + 1e-5;
                    }
                }
            },
        }
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (self.kind == .dense_prefill) {
            const terms = try self.a.alloc(f64, self.shape.k);
            defer self.a.free(terms);
            for (0..self.shape.rows) |row| for (0..self.shape.n) |col| {
                for (0..self.shape.k) |d| terms[d] = @as(f64, self.f[0][row * self.shape.k + d]) * @as(f64, self.f[1][col * self.shape.k + d]);
                out[row * self.shape.n + col] = bf(rows_mod.sumIn(acc, order, terms));
            };
            return;
        }
        const mag = try self.a.alloc(f64, out.len);
        defer self.a.free(mag);
        return self.reference(out, mag);
    }

    pub fn check(self: *Probe, gate: g.Gate) !?[]const u8 {
        const bytes = try self.rig.outputBytes();
        const want = try self.a.alloc(f64, self.count());
        defer self.a.free(want);
        const ids_want = try self.a.alloc(u32, self.count());
        defer self.a.free(ids_want);
        small_plan.routerRef(self.f[0], self.f[1], self.f[2], self.shape.rows, ids_want, want);
        const got_ids = std.mem.bytesAsSlice(u32, self.rig.bytes(self.aux_out, self.count() * 4));
        if (gate == .nonfinite) {
            for (want, 0..) |w, i| {
                if (got_ids[i] != ids_want[i]) return "NaN-key selected IDs differ";
                if (std.math.isNan(c.read(.f32, bytes, i)) != std.math.isNan(w)) return "NaN weight class differs";
            }
            return null;
        }
        for (0..self.count()) |i| {
            if (got_ids[i] != ids_want[i]) return "selected IDs differ";
            const got = c.read(.f32, bytes, i);
            if (@abs(got - want[i]) > 1e-4 * @max(1, @abs(want[i]))) return "router weight differs";
        }
        if (!self.nan_keys_run and self.kind == .router_decode) {
            self.nan_keys_run = true;
            return self.checkRouterNanKeys();
        }
        return null;
    }

    fn checkRouterNanKeys(self: *Probe) !?[]const u8 {
        const sets = [_][]const u16{ &.{0}, &.{47}, &.{200}, &.{ 3, 383 } };
        const r = sets.len;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        var prng = std.Random.DefaultPrng.init(0xA419);
        const rng = prng.random();
        const x = try self.floats(r * H, rng, 0.25);
        const w = try self.floats(E * H, rng, 0.25);
        const bias = try self.floats(E, rng, 0.125);
        roundSlice(x);
        roundSlice(w);
        for (sets, 0..) |set, row| {
            x[row * H + row] = std.math.inf(f32);
            for (0..E) |e| if (w[e * H + row] == 0) {
                w[e * H + row] = 0.125;
            };
            for (set) |e| w[@as(usize, e) * H + row] = 0;
        }
        const xr = try self.inBuf(x, true);
        const wr = try self.inBuf(w, true);
        const br = try self.inBuf(bias, false);
        const lr = try self.rig.scratch(r * E * 4);
        const idr = try self.rig.scratch(r * TOPK * 4);
        const wtr = try self.rig.scratch(r * TOPK * 4);
        var want_ids: [r * TOPK]u32 = undefined;
        var want_w: [r * TOPK]f64 = undefined;
        small_plan.routerRef(x, w, bias, r, &want_ids, &want_w);
        const pass = self.rig.begin();
        pass.e.setPipeline(self.pipe);
        pass.e.setBuffer(xr.buf, xr.off, 0);
        pass.e.setBuffer(wr.buf, wr.off, 1);
        pass.e.setBuffer(lr.buf, lr.off, 2);
        pass.e.setValue(DenseArgs{ .rows = r, .n = E, .k = H, .ldy = E }, 3);
        pass.e.dispatchGroups(mtl.Size.of((E + 7) / 8, r, 1), mtl.Size.of(256, 1, 1));
        pass.e.barrier();
        pass.e.setPipeline(self.aux_pipe.?);
        pass.e.setBuffer(lr.buf, lr.off, 0);
        pass.e.setBuffer(br.buf, br.off, 1);
        pass.e.setBuffer(idr.buf, idr.off, 2);
        pass.e.setBuffer(wtr.buf, wtr.off, 3);
        pass.e.setValue(TopkArgs{ .rows = r }, 4);
        pass.e.dispatchGroups(mtl.Size.of(r, 1, 1), mtl.Size.of(256, 1, 1));
        try self.rig.finish(pass);
        const got_ids = std.mem.bytesAsSlice(u32, self.rig.bytes(idr, r * TOPK * 4));
        const got_w = self.rig.bytes(wtr, r * TOPK * 4);
        for (0..r * TOPK) |i| {
            if (got_ids[i] != want_ids[i]) return "NaN-key selected IDs differ";
            const v = c.read(.f32, got_w, i);
            if (std.math.isNan(v) != std.math.isNan(want_w[i])) return "NaN-key weight class differs";
            if (!std.math.isNan(want_w[i]) and @abs(v - want_w[i]) > 1e-4 * @max(1, @abs(want_w[i]))) return "NaN-key weight differs";
        }
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,

    fn add(s: *Suite, kind: Kind, ctl: ?controls.F32Control, only: ?[]const u8) !void {
        const name = if (ctl) |ct| controls.f32Name(ct) else Probe.label(kind);
        if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) return;
        const p = try s.a.create(Probe);
        errdefer s.a.destroy(p);
        p.* = try Probe.init(s.a, s.device, s.queue, kind, ctl);
        errdefer p.deinit();
        try s.probes.append(s.a, p);
        try s.kernels.append(s.a, p.kernel());
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        if (!s.device.tensorUnits()) return;
        for (std.enums.values(Kind)) |kind| try s.add(kind, null, only);
        try s.add(.logits_1, .logits_cap, only);
        try s.add(.router_decode, .router_bias, only);
        try s.add(.router_decode, .router_nan_fallback, only);
        try s.add(.ar_norm, .ar_norm_scale, only);
        try s.add(.dense_prefill, .dense_prefill_drop, only);
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
