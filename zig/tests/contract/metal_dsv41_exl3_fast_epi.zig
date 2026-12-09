//! Pure Metal 3.2 EXL3 fast fused MoE epilogues (`rot_swiglu_prerotate` and `rot_combine`) under Gates 1-4 + controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const fast = tf.exl3_fast;
const base = "dsv41 exl3 fast ";
const num_experts = 8;

pub const Kind = enum { swiglu, combine };
pub const Variant = struct { kind: Kind, ctl: u8 = 0 };

fn noSums(_: c.Shape) usize {
    return 0;
}

const swiglu_served = [_]c.Shape{
    .{ .rows = 6, .n = 256, .k = 256 },
    .{ .rows = 1, .n = 256, .k = 256 },
    .{ .rows = 18, .n = 256, .k = 256 },
    .{ .rows = 6, .n = 2304, .k = 2304 },
};

const combine_served = [_]c.Shape{
    .{ .rows = 6, .n = 256, .k = 6 },
    .{ .rows = 1, .n = 256, .k = 6 },
    .{ .rows = 16, .n = 512, .k = 6 },
    .{ .rows = 18, .n = 512, .k = 6 },
};

pub fn spec(v: Variant, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .none,
        .depth = noSums,
        .ops = 16,
        .mids = 3,
        .out = if (v.kind == .swiglu) .f16 else .bf16,
        .tiles = if (v.kind == .swiglu)
            .{ .{}, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } }
        else
            .{ .{}, .{ .size = 256, .step = 128, .min = 128 }, .{} },
        .served = if (v.kind == .swiglu) &swiglu_served else &combine_served,
    };
}

fn hadamardF64(h: *[128]f64) void {
    var step: usize = 1;
    while (step < 128) : (step *= 2) {
        var b: usize = 0;
        while (b < 128) : (b += 2 * step) {
            for (0..step) |i| {
                const u = h[b + i];
                const v = h[b + i + step];
                h[b + i] = u + v;
                h[b + i + step] = u - v;
            }
        }
    }
}

pub const EpiProj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: fast.Pipelines,
    shape: c.Shape = undefined,
    sums_g: []f32 = &.{},
    sums_u: []f32 = &.{},
    wts_h: []f32 = &.{},
    shared_h: []u16 = &.{},
    routes_h: []u32 = &.{},
    gu_routes_h: []u32 = &.{},
    g_sv: [num_experts][]u16 = @splat(&.{}),
    u_sv: [num_experts][]u16 = @splat(&.{}),
    d_su: [num_experts][]u16 = @splat(&.{}),
    d_sv: [num_experts][]u16 = @splat(&.{}),
    sg_ref: rig_.Ref = undefined,
    su_ref: rig_.Ref = undefined,
    wt_ref: rig_.Ref = undefined,
    sh_ref: rig_.Ref = undefined,
    rt_ref: rig_.Ref = undefined,
    gurt_ref: rig_.Ref = undefined,
    gu_desc_ref: rig_.Ref = undefined,
    dn_desc_ref: rig_.Ref = undefined,
    y_ref: rig_.Ref = undefined,
    scale_bufs: [4 * num_experts]mtl.Buffer = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !EpiProj {
        var p: EpiProj = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = undefined };
        if (v.ctl == 0) {
            p.pipes = try fast.Pipelines.load(device);
        } else {
            const text = try std.fmt.allocPrint(a, "#define TF_FAST_CTL {d}\n{s}", .{ v.ctl, sources.core_exl3_fast });
            defer a.free(text);
            p.pipes = try fast.Pipelines.loadSource(device, text, .{});
        }
        return p;
    }

    pub fn deinit(p: *EpiProj) void {
        p.drop();
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn drop(p: *EpiProj) void {
        p.a.free(p.sums_g);
        p.a.free(p.sums_u);
        p.a.free(p.wts_h);
        p.a.free(p.shared_h);
        p.a.free(p.routes_h);
        p.a.free(p.gu_routes_h);
        for (0..num_experts) |i| {
            p.a.free(p.g_sv[i]);
            p.a.free(p.u_sv[i]);
            p.a.free(p.d_su[i]);
            p.a.free(p.d_sv[i]);
            p.g_sv[i] = &.{};
            p.u_sv[i] = &.{};
            p.d_su[i] = &.{};
            p.d_sv[i] = &.{};
        }
        p.sums_g = &.{};
        p.sums_u = &.{};
        p.wts_h = &.{};
        p.shared_h = &.{};
        p.routes_h = &.{};
        p.gu_routes_h = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *EpiProj) g.Kernel {
        const control: ?g.Gate = switch (p.v.ctl) {
            4, 5, 6 => .shapes,
            7 => .repeat,
            else => null,
        };
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = control };
    }

    const vt = g.hooks(EpiProj);

    fn view(r: rig_.Ref) ex.View {
        return .{ .buffer = r.buf, .offset = r.off };
    }

    fn addr(r: rig_.Ref) u64 {
        return r.buf.gpuAddress() + r.off;
    }

    pub fn prepare(p: *EpiProj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n % 128 != 0 or shape.rows == 0) return false;
        if (p.v.kind == .combine and (shape.k == 0 or shape.k > 8)) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        var gu_descs: [2 * num_experts]ex.ExpertDescriptor = undefined;
        var dn_descs: [num_experts]ex.ExpertDescriptor = undefined;
        for (0..num_experts) |ei| {
            p.g_sv[ei] = try p.a.alloc(u16, shape.n);
            p.u_sv[ei] = try p.a.alloc(u16, shape.n);
            p.d_su[ei] = try p.a.alloc(u16, shape.n);
            p.d_sv[ei] = try p.a.alloc(u16, shape.n);
            for (0..shape.n) |i| {
                p.g_sv[ei][i] = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 0.5)));
                p.u_sv[ei][i] = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 0.5)));
                p.d_su[ei][i] = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 0.5)));
                p.d_sv[ei][i] = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 0.5)));
            }
            const gsv = try p.rig.input(std.mem.sliceAsBytes(p.g_sv[ei]));
            const usv = try p.rig.input(std.mem.sliceAsBytes(p.u_sv[ei]));
            const dsu = try p.rig.input(std.mem.sliceAsBytes(p.d_su[ei]));
            const dsv = try p.rig.input(std.mem.sliceAsBytes(p.d_sv[ei]));
            p.scale_bufs[ei * 4 + 0] = gsv.buf;
            p.scale_bufs[ei * 4 + 1] = usv.buf;
            p.scale_bufs[ei * 4 + 2] = dsu.buf;
            p.scale_bufs[ei * 4 + 3] = dsv.buf;
            gu_descs[ei] = .{ .trellis = 0, .suh = 0, .svh = addr(gsv), .bias = 0, .tile_k_stride = 0, .tile_n_stride = 0, .halves = 6, .codebook = 2, .suh_signs = 0, .svh_signs = 0, .has_bias = 0 };
            gu_descs[num_experts + ei] = .{ .trellis = 0, .suh = 0, .svh = addr(usv), .bias = 0, .tile_k_stride = 0, .tile_n_stride = 0, .halves = 6, .codebook = 2, .suh_signs = 0, .svh_signs = 0, .has_bias = 0 };
            dn_descs[ei] = .{ .trellis = 0, .suh = addr(dsu), .svh = addr(dsv), .bias = 0, .tile_k_stride = 0, .tile_n_stride = 0, .halves = 6, .codebook = 2, .suh_signs = 0, .svh_signs = 0, .has_bias = 0 };
        }
        p.gu_desc_ref = try p.rig.input(std.mem.sliceAsBytes(&gu_descs));
        p.dn_desc_ref = try p.rig.input(std.mem.sliceAsBytes(&dn_descs));

        if (p.v.kind == .swiglu) {
            p.sums_g = try p.a.alloc(f32, shape.rows * shape.n);
            p.sums_u = try p.a.alloc(f32, shape.rows * shape.n);
            p.wts_h = try p.a.alloc(f32, shape.rows);
            p.routes_h = try p.a.alloc(u32, shape.rows);
            p.gu_routes_h = try p.a.alloc(u32, 2 * shape.rows);
            for (0..shape.rows) |r| {
                const ei: u32 = @intCast(r % num_experts);
                p.routes_h[r] = ei;
                p.gu_routes_h[r] = ei;
                p.gu_routes_h[shape.rows + r] = ei + num_experts;
                p.wts_h[r] = 0.25 + rng.float(f32) * 0.5;
                for (0..shape.n) |i| {
                    p.sums_g[r * shape.n + i] = (rng.float(f32) - 0.5) * 4.0;
                    p.sums_u[r * shape.n + i] = (rng.float(f32) - 0.5) * 4.0;
                }
            }
            if (fill == .nonfinite and shape.rows > 2) {
                p.sums_g[1 * shape.n + 3] = std.math.nan(f32);
                p.sums_u[2 * shape.n + 5] = std.math.nan(f32);
            }
            p.sg_ref = try p.rig.input(std.mem.sliceAsBytes(p.sums_g));
            p.su_ref = try p.rig.input(std.mem.sliceAsBytes(p.sums_u));
            p.wt_ref = try p.rig.input(std.mem.sliceAsBytes(p.wts_h));
            p.rt_ref = try p.rig.input(std.mem.sliceAsBytes(p.routes_h));
            p.gurt_ref = try p.rig.input(std.mem.sliceAsBytes(p.gu_routes_h));
            p.y_ref = try p.rig.output(shape.rows * shape.n * 2);
        } else {
            const picks = shape.k;
            const slots = shape.rows * picks;
            p.sums_g = try p.a.alloc(f32, slots * shape.n);
            p.shared_h = try p.a.alloc(u16, shape.rows * shape.n);
            p.routes_h = try p.a.alloc(u32, slots);
            for (0..shape.rows) |r| {
                for (0..picks) |pi| {
                    p.routes_h[r * picks + pi] = @intCast((num_experts - 1 - pi + r * 3) % num_experts);
                    for (0..shape.n) |i| p.sums_g[(r * picks + pi) * shape.n + i] = (rng.float(f32) - 0.5) * 2.0;
                }
                for (0..shape.n) |i| p.shared_h[r * shape.n + i] = c.toBf16((rng.float(f32) - 0.5) * 2.0);
            }
            if (fill == .nonfinite and shape.rows > 2) {
                p.sums_g[(1 * picks) * shape.n + 3] = std.math.nan(f32);
                p.shared_h[2 * shape.n + 5] = 0x7fc0;
            }
            p.sg_ref = try p.rig.input(std.mem.sliceAsBytes(p.sums_g));
            p.sh_ref = try p.rig.input(std.mem.sliceAsBytes(p.shared_h));
            p.rt_ref = try p.rig.input(std.mem.sliceAsBytes(p.routes_h));
            p.y_ref = try p.rig.output(shape.rows * shape.n * 2);
        }
        return true;
    }

    pub fn run(p: *EpiProj) !void {
        const s = p.shape;
        const pass = p.rig.begin();
        for (p.scale_bufs) |b| pass.e.useResource(b, mtl.ResourceUsage.read);
        if (p.v.kind == .swiglu) {
            fast.encode.encodeRotSwiGLUPreRotate(&p.pipes, pass.e, view(p.sg_ref), view(p.su_ref), view(p.wt_ref), view(p.rt_ref), view(p.gurt_ref), view(p.gu_desc_ref), view(p.dn_desc_ref), view(p.y_ref), .{
                .rows = @intCast(s.rows),
                .k = @intCast(s.n),
                .weighted = 1,
                .experts = num_experts,
                .gateup_experts = 2 * num_experts,
                .up_row_off = @intCast(s.rows),
                .act_quant = 0,
                .limit = 10.0,
            });
        } else {
            fast.encode.encodeRotCombine(&p.pipes, pass.e, view(p.sg_ref), view(p.sh_ref), view(p.rt_ref), view(p.dn_desc_ref), view(p.y_ref), .{
                .rows = @intCast(s.rows),
                .n = @intCast(s.n),
                .picks = @intCast(s.k),
                .experts = num_experts,
                .shared_stride = @intCast(s.n),
                .y_stride = @intCast(s.n),
                .has_shared = 1,
            });
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *EpiProj) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn bounds(p: *EpiProj, _: []const f64, mag: []const f64, allow: []f64) !void {
        if (p.v.kind == .swiglu) {
            const eps = c.gamma(128, c.unit(.f32));
            for (allow, mag) |*al, m| al.* += eps * m;
        }
    }

    pub fn reference(p: *EpiProj, want: []f64, mag: []f64) !void {
        const s = p.shape;
        if (p.v.kind == .swiglu) {
            for (0..s.rows) |r| {
                const ei = p.routes_h[r];
                const w: f64 = p.wts_h[r];
                var nb: usize = 0;
                while (nb < s.n) : (nb += 128) {
                    var hg: [128]f32 = p.sums_g[r * s.n + nb ..][0..128].*;
                    var hu: [128]f32 = p.sums_u[r * s.n + nb ..][0..128].*;
                    ex.decoder.hadamard(&hg);
                    ex.decoder.hadamard(&hu);
                    var hv: [128]f64 = undefined;
                    var blk_mag: f64 = 0;
                    for (0..128) |i| {
                        const gs: f32 = @floatCast(@as(f16, @bitCast(p.g_sv[ei][nb + i])));
                        const us: f32 = @floatCast(@as(f16, @bitCast(p.u_sv[ei][nb + i])));
                        const ds: f64 = @floatCast(@as(f16, @bitCast(p.d_su[ei][nb + i])));
                        const gf_raw: f64 = c.fromBf16(c.toBf16(hg[i] * gs));
                        const uf_raw: f64 = c.fromBf16(c.toBf16(hu[i] * us));
                        const gv = if (std.math.isNan(gf_raw)) gf_raw else @min(gf_raw, 10.0);
                        const uv = if (std.math.isNan(uf_raw)) uf_raw else std.math.clamp(uf_raw, -10.0, 10.0);
                        const sv: f64 = w * ((gv / (1.0 + @exp(-gv))) * uv);
                        const bf_sv: f64 = c.fromBf16(c.toBf16(@floatCast(sv)));
                        hv[i] = bf_sv * ds;
                        blk_mag += @abs(hv[i]);
                    }
                    hadamardF64(&hv);
                    for (0..128) |i| {
                        want[r * s.n + nb + i] = hv[i] * 0.08838834764831845;
                        mag[r * s.n + nb + i] = @max(1.0, blk_mag * 0.08838834764831845);
                    }
                }
            }
        } else {
            const picks = s.k;
            for (0..s.rows) |r| {
                var order: [8]usize = undefined;
                for (0..picks) |i| order[i] = i;
                for (1..picks) |i| {
                    const cur = order[i];
                    var j = i;
                    while (j > 0 and p.routes_h[r * picks + order[j - 1]] > p.routes_h[r * picks + cur]) {
                        order[j] = order[j - 1];
                        j -= 1;
                    }
                    order[j] = cur;
                }
                var nb: usize = 0;
                while (nb < s.n) : (nb += 128) {
                    var slot_v: [8][128]f64 = undefined;
                    for (0..picks) |pi| {
                        const ei = p.routes_h[r * picks + pi];
                        for (0..128) |i| slot_v[pi][i] = p.sums_g[(r * picks + pi) * s.n + nb + i];
                        hadamardF64(&slot_v[pi]);
                        for (0..128) |i| {
                            const sc: f64 = @floatCast(@as(f16, @bitCast(p.d_sv[ei][nb + i])));
                            const o = (slot_v[pi][i] * 0.08838834764831845) * sc;
                            slot_v[pi][i] = c.fromBf16(c.toBf16(@floatCast(o)));
                        }
                    }
                    for (0..128) |i| {
                        var sum: f64 = 0;
                        var m: f64 = 0;
                        for (0..picks) |rank| {
                            const v = slot_v[order[rank]][i];
                            sum += v;
                            m += @abs(v);
                        }
                        const sh: f64 = c.fromBf16(p.shared_h[r * s.n + nb + i]);
                        sum += sh;
                        m += @abs(sh);
                        want[r * s.n + nb + i] = sum;
                        mag[r * s.n + nb + i] = @max(1.0, m);
                    }
                }
            }
        }
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*EpiProj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .kind = .swiglu }, .name = base ++ "rot_swiglu_prerotate" },
        .{ .v = .{ .kind = .swiglu, .ctl = 4 }, .name = base ++ "rot_swiglu_prerotate control: dropped route weight" },
        .{ .v = .{ .kind = .swiglu, .ctl = 7 }, .name = base ++ "rot_swiglu_prerotate control: OOB write past rows*k" },
        .{ .v = .{ .kind = .combine }, .name = base ++ "rot_combine" },
        .{ .v = .{ .kind = .combine, .ctl = 5 }, .name = base ++ "rot_combine control: dropped shared expert" },
        .{ .v = .{ .kind = .combine, .ctl = 7 }, .name = base ++ "rot_combine control: OOB write past rows*n" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(EpiProj);
            errdefer a.destroy(p);
            p.* = try EpiProj.init(a, device, queue, entry.v, entry.name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
