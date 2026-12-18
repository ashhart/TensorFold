//! Contract suite for Qwen4 Metal 4 MR/M1 TFQ MoE and NAX16 fused router kernels.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");
pub const ref = @import("metal_qwen4_nax_mr_ref.zig");
const exp = @import("metal_qwen4_nax_mr_experts.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;
const sources = family.metal_tfq6_sources;
const hc_mod = family.metal_nax_q8;

pub const RouteControlSpec = struct { label: []const u8, variant: ref.RouteVariant, control: ref.RouteControl, fn_name: [:0]const u8 };
pub const ExpertControlSpec = struct { label: []const u8, variant: ref.ExpertVariant, control: ref.ExpertControl, fn_name: [:0]const u8 };

pub const route_controls = [_]RouteControlSpec{
    .{ .label = "metal Qwen4 nax_mr q4_router_route_fused_32tg_bf16 bad_nan", .variant = .router_m1, .control = .bad_nan, .fn_name = "q4_router_route_fused_32tg_bf16" },
    .{ .label = "metal Qwen4 nax_mr q4_router_route_fused_32tg_bf16 bad_repeat", .variant = .router_m1, .control = .bad_repeat, .fn_name = "q4_router_route_fused_32tg_bf16" },
    .{ .label = "metal Qwen4 nax_mr q4_router_bucket_fused_nax16_rt_m8_bf16 bad_shapes", .variant = .router_rt_m8, .control = .bad_shapes, .fn_name = "q4_router_bucket_fused_nax16_rt_m8_bf16" },
    .{ .label = "metal Qwen4 nax_mr q4_router_bucket_fused_nax16_rt_m8_bf16 bad_sums", .variant = .router_rt_m8, .control = .bad_sums, .fn_name = "q4_router_bucket_fused_nax16_rt_m8_bf16" },
};

pub const mr_controls = [_]ExpertControlSpec{
    .{ .label = "metal Qwen4 nax_mr tfq6_mr_down_reduce_k4 bad_shapes", .variant = .dn_red_k4, .control = .bad_shapes, .fn_name = "tfq6_mr_down_reduce_k4" },
    .{ .label = "metal Qwen4 nax_mr tfq6_mr_gu_nax_i8_rb2 bad_nan_xsc", .variant = .gu_rb2, .control = .bad_nan_xsc, .fn_name = "tfq6_mr_gu_nax_i8_rb2" },
    .{ .label = "metal Qwen4 nax_mr tfq6_mr_gu_reduce_preq_i8_64 bad_nan_sxs", .variant = .gu_red_i8, .control = .bad_nan_sxs, .fn_name = "tfq6_mr_gu_reduce_preq_i8_64" },
    .{ .label = "metal Qwen4 nax_mr tfq6_mr_gu_reduce_preq_64 bad_nan_h16", .variant = .m1_red_h16, .control = .bad_nan_h16, .fn_name = "tfq6_mr_gu_reduce_preq_64" },
    .{ .label = "metal Qwen4 nax_mr tfq6_mr_gu_reduce_preq_i8_64 bad_sums", .variant = .gu_red_i8, .control = .bad_sums_gu, .fn_name = "tfq6_mr_gu_reduce_preq_i8_64" },
    .{ .label = "metal Qwen4 nax_mr tfq6_m1_down_preq_1024_w14 bad_sums", .variant = .m1_dn, .control = .bad_sums_m1, .fn_name = "tfq6_m1_down_preq_1024_w14" },
};

const router_m1_shapes = [_]spec.Shape{.{ .rows = 1, .n = 256, .k = 2048 }};
const router_m8_shapes = [_]spec.Shape{ .{ .rows = 5, .n = 256, .k = 2048 }, .{ .rows = 2, .n = 256, .k = 2048 }, .{ .rows = 3, .n = 256, .k = 2048 }, .{ .rows = 8, .n = 256, .k = 2048 } };
const router_m16_shapes = [_]spec.Shape{ .{ .rows = 8, .n = 256, .k = 2048 }, .{ .rows = 2, .n = 256, .k = 2048 }, .{ .rows = 9, .n = 256, .k = 2048 }, .{ .rows = 13, .n = 256, .k = 2048 }, .{ .rows = 16, .n = 256, .k = 2048 } };

fn depthK(s: spec.Shape) usize {
    return s.k;
}

/// Gate 5 launch-resource qualification kept distinct from numerical gate registration.
pub fn limits(device: mtl.Device, only: ?[]const u8) !usize {
    if (!hc_mod.available(device)) return 0;
    const opts = mtl.CompileOptions{ .language = mtl.types.languageVersion(4, 0) };
    const cap = mtl.objc.msg(usize, device.id, "maxThreadgroupMemoryLength", .{});
    var problems: usize = 0;
    const mr_lib = try mtl.Library.fromSource(device, sources.nax_mr_source, opts);
    defer mr_lib.deinit();
    for (ref.mr_specs) |lim| problems += checkPipeLimit(device, mr_lib, lim.name, lim.threads, lim.tg_memory, cap, only);
    const rt_lib = try mtl.Library.fromSource(device, sources.nax16_route_source, opts);
    defer rt_lib.deinit();
    for (ref.route_specs) |lim| problems += checkPipeLimit(device, rt_lib, lim.name, lim.threads, lim.tg_memory, cap, only);
    return problems;
}

fn checkPipeLimit(device: mtl.Device, lib: mtl.Library, name: [:0]const u8, threads: usize, tg_limit: usize, cap: usize, only: ?[]const u8) usize {
    if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) return 0;
    const p = mtl.Pipeline.init(device, lib, name, false) catch |err| {
        std.debug.print("FAIL limits here {s}: pipeline error ({t})\n", .{ name, err });
        return 1;
    };
    defer p.deinit();
    const tg = rig.tgMemory(p);
    const bad = p.simdWidth() != 32 or p.maxThreads() < threads or tg > tg_limit or tg_limit > cap or tg > cap;
    std.debug.print("{s} limits here {s}: simd {d}, {d} threads (max {d}), {d} tg bytes (decl {d}, cap {d})\n", .{ if (bad) "FAIL" else "PASS", name, p.simdWidth(), threads, p.maxThreads(), tg, tg_limit, cap });
    return if (bad) 1 else 0;
}

const RouterCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    variant: ref.RouteVariant,
    control: ref.RouteControl,
    shape: spec.Shape = router_m1_shapes[0],
    x_host: std.ArrayList(u16) = .empty,
    wr_host: std.ArrayList(u16) = .empty,
    ws_host: std.ArrayList(u16) = .empty,
    x_ref: rig.Ref = undefined,
    wr_ref: rig.Ref = undefined,
    ws_ref: rig.Ref = undefined,
    logits_ref: rig.Ref = undefined,
    sh_gate_ref: rig.Ref = undefined,
    picks_ref: rig.Ref = undefined,
    wts_ref: rig.Ref = undefined,
    cnt_ref: rig.Ref = undefined,
    tiles_ref: rig.Ref = undefined,
    slots_ref: rig.Ref = undefined,
    ind_ref: rig.Ref = undefined,

    fn deinit(c: *RouterCase) void {
        c.ws_host.deinit(c.a);
        c.wr_host.deinit(c.a);
        c.x_host.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    fn isBucketed(v: ref.RouteVariant) bool {
        return v != .router_m1;
    }

    fn incShared(v: ref.RouteVariant) bool {
        return v == .router_m8 or v == .router_m16;
    }

    pub fn prepare(c: *RouterCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.n != 256 or s.k == 0 or (s.k % 64) != 0) return false;
        switch (c.variant) {
            .router_m1 => if (fill != .nonfinite and s.rows != 1) return false,
            .router_rt_m8, .router_m8 => if (s.rows < 2 or s.rows > 8) return false,
            .router_rt_m16, .router_m16 => if (s.rows < 2 or s.rows > 16) return false,
        }
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const k = s.k;
        c.x_host.clearRetainingCapacity();
        c.wr_host.clearRetainingCapacity();
        c.ws_host.clearRetainingCapacity();
        try c.x_host.resize(c.a, rows * k);
        try c.wr_host.resize(c.a, 256 * k);
        try c.ws_host.resize(c.a, k);
        if (fill == .stress) {
            ref.fillRouterStress(rows, k, c.x_host.items, c.wr_host.items, c.ws_host.items);
        } else {
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (c.x_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
            for (c.wr_host.items) |*v| v.* = spec.toBf16(if (fill == .nonfinite) (0.125 + rng.float(f32) * 0.25) else (rng.float(f32) * 2.0 - 1.0) * 0.25);
            for (c.ws_host.items) |*v| v.* = spec.toBf16(if (fill == .nonfinite) (0.125 + rng.float(f32) * 0.25) else (rng.float(f32) * 2.0 - 1.0) * 0.25);
            if (fill == .nonfinite) {
                if (rows > 0) c.x_host.items[0] = spec.toBf16(std.math.nan(f32));
                if (rows > 1) c.x_host.items[k] = spec.toBf16(std.math.inf(f32));
                if (rows > 2) c.x_host.items[2 * k] = spec.toBf16(-std.math.inf(f32));
                if (rows > 3) {
                    c.x_host.items[3 * k] = spec.toBf16(std.math.inf(f32));
                    c.x_host.items[3 * k + 1] = spec.toBf16(-std.math.inf(f32));
                }
            }
        }
        c.x_ref = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
        c.wr_ref = try c.rig.input(std.mem.sliceAsBytes(c.wr_host.items));
        c.ws_ref = try c.rig.input(std.mem.sliceAsBytes(c.ws_host.items));
        // Allocate logits and shared_gate first so Gate 4 reads them directly from outputBytes().
        c.logits_ref = try c.rig.output(rows * 256 * 2);
        c.sh_gate_ref = try c.rig.output(rows * 2);
        c.picks_ref = try c.rig.output(rows * 8 * 4);
        c.wts_ref = try c.rig.output(rows * 8 * 2);
        c.cnt_ref = try c.rig.scratch(64);
        @memset(c.rig.bytes(c.cnt_ref, 64), 0);
        if (isBucketed(c.variant)) {
            c.tiles_ref = try c.rig.output(256 * @sizeOf(ref.Tile));
            c.slots_ref = try c.rig.output(rows * 8 * 4);
            c.ind_ref = try c.rig.output(40 * 4);
        }
        return true;
    }

    pub fn run(c: *RouterCase) !void {
        // Keep cnt[1] intact across repeats so bad_repeat accumulates across calls.
        @memset(c.rig.bytes(c.cnt_ref, 4), 0);
        if (c.variant == .router_m1) {
            const fp: ref.FusedRouterP = .{ .rows = 1, .k = @intCast(c.shape.k), .width = 256, .top = 8 };
            for (0..c.shape.rows) |r| {
                @memset(c.rig.bytes(c.cnt_ref, 4), 0);
                const pass = c.rig.begin();
                const e = pass.e;
                e.setPipeline(c.pipe);
                e.setBuffer(c.x_ref.buf, c.x_ref.off + r * c.shape.k * 2, 0);
                e.setBuffer(c.wr_ref.buf, c.wr_ref.off, 1);
                e.setBuffer(c.ws_ref.buf, c.ws_ref.off, 2);
                e.setBuffer(c.logits_ref.buf, c.logits_ref.off + r * 256 * 2, 3);
                e.setBuffer(c.sh_gate_ref.buf, c.sh_gate_ref.off + r * 2, 4);
                e.setBuffer(c.picks_ref.buf, c.picks_ref.off + r * 8 * 4, 5);
                e.setBuffer(c.wts_ref.buf, c.wts_ref.off + r * 8 * 2, 6);
                e.setBuffer(c.cnt_ref.buf, c.cnt_ref.off, 7);
                e.setBytes(std.mem.asBytes(&fp), 8);
                e.dispatchGroups(.{ .width = 32, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                try c.rig.finish(pass);
            }
            return;
        }
        const fp: ref.FusedRouterP = .{ .rows = @intCast(c.shape.rows), .k = @intCast(c.shape.k), .width = 256, .top = 8 };
        const pass = c.rig.begin();
        const e = pass.e;
        e.setPipeline(c.pipe);
        e.setBuffer(c.x_ref.buf, c.x_ref.off, 0);
        e.setBuffer(c.wr_ref.buf, c.wr_ref.off, 1);
        e.setBuffer(c.ws_ref.buf, c.ws_ref.off, 2);
        e.setBuffer(c.logits_ref.buf, c.logits_ref.off, 3);
        e.setBuffer(c.sh_gate_ref.buf, c.sh_gate_ref.off, 4);
        e.setBuffer(c.picks_ref.buf, c.picks_ref.off, 5);
        e.setBuffer(c.wts_ref.buf, c.wts_ref.off, 6);
        e.setBuffer(c.cnt_ref.buf, c.cnt_ref.off, 7);
        e.setBuffer(c.tiles_ref.buf, c.tiles_ref.off, 8);
        e.setBuffer(c.slots_ref.buf, c.slots_ref.off, 9);
        e.setBytes(std.mem.asBytes(&fp), 10);
        e.setBuffer(c.ind_ref.buf, c.ind_ref.off, 11);
        e.dispatchGroups(.{ .width = 257, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *RouterCase) usize {
        return c.shape.rows * 256 + c.shape.rows;
    }

    pub fn reference(c: *RouterCase, want: []f64, mag: []f64) !void {
        try ref.evalRouterHost(c.a, c.shape.rows, 256, c.shape.k, c.x_host.items, c.wr_host.items, c.ws_host.items, null, .sequential, want, mag);
    }

    pub fn simulate(c: *RouterCase, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        try ref.evalRouterHost(c.a, c.shape.rows, 256, c.shape.k, c.x_host.items, c.wr_host.items, c.ws_host.items, acc, order, out, null);
    }

    pub fn check(c: *RouterCase, at: g.Gate) !?[]const u8 {
        const n = c.count();
        const want = try c.a.alloc(f64, n);
        defer c.a.free(want);
        const mag = try c.a.alloc(f64, n);
        defer c.a.free(mag);
        try c.reference(want, mag);
        const out = try c.rig.outputBytes();
        const kspec = c.kernelSpec("check");
        var planted: usize = 0;
        for (0..n) |i| {
            const got = spec.read(.bf16, out, i);
            if (at == .nonfinite) {
                if (spec.classOf(want[i]) != .finite) planted += 1;
                if (spec.classOf(got) != spec.classOf(want[i])) return "router logit/shared_gate nonfinite class mismatch";
            } else {
                const lim = spec.bound(kspec, c.shape, want[i], mag[i]);
                if (!std.math.isFinite(got) or !(@abs(got - want[i]) <= lim)) return "router logit/shared_gate numerical mismatch";
            }
        }
        if (at == .nonfinite and (planted == 0 or planted == n)) return "router nonfinite planted coverage invalid";
        const rows = c.shape.rows;
        const lbits: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, c.rig.bytes(c.logits_ref, rows * 256 * 2)));
        const picks: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, c.rig.bytes(c.picks_ref, rows * 8 * 4)));
        const wbits: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, c.rig.bytes(c.wts_ref, rows * 8 * 2)));
        const bucketed = isBucketed(c.variant);
        const tiles: []const ref.Tile = if (bucketed) @alignCast(std.mem.bytesAsSlice(ref.Tile, c.rig.bytes(c.tiles_ref, 256 * @sizeOf(ref.Tile)))) else &.{};
        const slots: []const u32 = if (bucketed) @alignCast(std.mem.bytesAsSlice(u32, c.rig.bytes(c.slots_ref, rows * 8 * 4))) else &.{};
        const ind: []const u32 = if (bucketed) @alignCast(std.mem.bytesAsSlice(u32, c.rig.bytes(c.ind_ref, 40 * 4))) else &.{};
        return ref.verifyRoutingOutputs(rows, incShared(c.variant), bucketed, at != .nonfinite, lbits, picks, wbits, tiles, slots, ind);
    }

    fn kernelSpec(c: *RouterCase, name: []const u8) spec.Spec {
        return .{
            .name = name,
            .accum = .f32,
            .depth = depthK,
            .ops = 2,
            .mids = 0,
            .out = .bf16,
            .served = switch (c.variant) {
                .router_m1 => &router_m1_shapes,
                .router_rt_m8, .router_m8 => &router_m8_shapes,
                .router_rt_m16, .router_m16 => &router_m16_shapes,
            },
        };
    }

    fn kernel(c: *RouterCase, name: []const u8) g.Kernel {
        const vt = g.hooks(RouterCase);
        return .{
            .spec = c.kernelSpec(name),
            .ctx = c,
            .vt = &vt,
            .control = switch (c.control) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_repeat => .repeat,
                .bad_shapes => .shapes,
                .bad_sums => .sums,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    routers: [ref.route_specs.len + route_controls.len]RouterCase = undefined,
    routers_made: usize = 0,
    experts: [ref.mr_specs.len + mr_controls.len]exp.ExpertCase = undefined,
    experts_made: usize = 0,
    labels: [ref.route_specs.len + ref.mr_specs.len][]u8 = undefined,
    labels_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!hc_mod.available(device)) return s;
        const opts = mtl.CompileOptions{ .language = mtl.types.languageVersion(4, 0) };
        const rt_lib = try mtl.Library.fromSource(device, sources.nax16_route_source, opts);
        defer rt_lib.deinit();
        for (ref.route_specs) |item| {
            const label = try std.fmt.allocPrint(a, "metal Qwen4 nax_mr {s}", .{item.name});
            if (only) |needle| if (std.mem.indexOf(u8, label, needle) == null) {
                a.free(label);
                continue;
            };
            s.labels[s.labels_made] = label;
            s.labels_made += 1;
            const pipe = try mtl.Pipeline.init(device, rt_lib, item.name, false);
            const c = &s.routers[s.routers_made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .variant = item.variant, .control = .production };
            s.routers_made += 1;
            try out.append(a, c.kernel(label));
        }
        for (route_controls) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = try ref.routeSourceFor(a, item.control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, opts);
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            const c = &s.routers[s.routers_made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .variant = item.variant, .control = item.control };
            s.routers_made += 1;
            try out.append(a, c.kernel(item.label));
        }
        const mr_lib = try mtl.Library.fromSource(device, sources.nax_mr_source, opts);
        defer mr_lib.deinit();
        for (ref.mr_specs) |item| {
            const label = try std.fmt.allocPrint(a, "metal Qwen4 nax_mr {s}", .{item.name});
            if (only) |needle| if (std.mem.indexOf(u8, label, needle) == null) {
                a.free(label);
                continue;
            };
            s.labels[s.labels_made] = label;
            s.labels_made += 1;
            const pipe = try mtl.Pipeline.init(device, mr_lib, item.name, false);
            const c = &s.experts[s.experts_made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .variant = item.variant, .control = .production };
            s.experts_made += 1;
            try out.append(a, c.kernel(label));
        }
        for (mr_controls) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = try ref.mrSourceFor(a, item.control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, opts);
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            const c = &s.experts[s.experts_made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .variant = item.variant, .control = item.control };
            s.experts_made += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.experts[0..s.experts_made]) |*c| c.deinit();
        for (s.routers[0..s.routers_made]) |*c| c.deinit();
        for (s.labels[0..s.labels_made]) |lbl| s.a.free(lbl);
        s.a.destroy(s);
    }
};
