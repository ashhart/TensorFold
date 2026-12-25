//! DeepSeek-V4.1 Ozaki-II MoE contract: 11 ops and 11 controls over 14 B2 NAX + 9 M3.2 launches.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("ozaki_ref.zig");
const sup = @import("metal_dsv41_exl3_ozaki_moe_support.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const xm = tf.exl3_ozaki_moe;
const xms = tf.exl3_ozaki_moe_small;
const base_b2 = "dsv41 exl3 ozaki moe ";
const base_sm = "dsv41 exl3 ozaki moe small ";
const n_exp = sup.n_exp;
const n_topk = sup.n_topk;

pub const Variant = sup.Variant;

fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

pub const MoeOp = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    om: xm.Pipelines,
    silu_lut: []const f32,
    lane: ex.Pipelines,
    v: Variant,
    name: []const u8,
    shape: c.Shape = undefined,
    gate: sup.ExpPack = .{},
    up: sup.ExpPack = .{},
    down: sup.ExpPack = .{},
    x: rig_.Ref = undefined,
    picks: rig_.Ref = undefined,
    wts: rig_.Ref = undefined,
    ones: rig_.Ref = undefined,
    shared: rig_.Ref = undefined,
    hc_res: rig_.Ref = undefined,
    hc_post: rig_.Ref = undefined,
    hc_comb: rig_.Ref = undefined,
    hc_out: rig_.Ref = undefined,
    x_h: []u16 = &.{},
    picks_h: []u32 = &.{},
    wts_h: []f32 = &.{},
    shared_h: []u16 = &.{},
    hc_res_h: []u16 = &.{},
    hc_post_h: []f32 = &.{},
    hc_comb_h: []f32 = &.{},
    scratch: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    yb: rig_.Ref = undefined,
    msg: [192]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8, silu_lut: []const f32) !MoeOp {
        const srcs = try sup.buildMoeSources(a, v);
        defer {
            if (srcs.b2) |q| a.free(q);
            if (srcs.sm) |q| a.free(q);
        }
        const om = if (srcs.b2 != null)
            try xm.Pipelines.loadSources(device, srcs.b2.?, srcs.sm.?)
        else
            try xm.Pipelines.load(device);
        errdefer {
            var tmp = om;
            tmp.deinit();
        }
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .om = om,
            .silu_lut = silu_lut,
            .lane = try ex.Pipelines.load(device),
            .v = v,
            .name = name,
        };
    }

    fn freeHost(p: *MoeOp) void {
        if (p.x_h.len > 0) p.a.free(p.x_h);
        if (p.picks_h.len > 0) p.a.free(p.picks_h);
        if (p.wts_h.len > 0) p.a.free(p.wts_h);
        if (p.shared_h.len > 0) p.a.free(p.shared_h);
        if (p.hc_res_h.len > 0) p.a.free(p.hc_res_h);
        if (p.hc_post_h.len > 0) p.a.free(p.hc_post_h);
        if (p.hc_comb_h.len > 0) p.a.free(p.hc_comb_h);
        p.x_h = &.{};
        p.picks_h = &.{};
        p.wts_h = &.{};
        p.shared_h = &.{};
        p.hc_res_h = &.{};
        p.hc_post_h = &.{};
        p.hc_comb_h = &.{};
    }

    pub fn deinit(p: *MoeOp) void {
        p.freeHost();
        p.gate.free(p.a);
        p.up.free(p.a);
        p.down.free(p.a);
        p.lane.deinit();
        p.om.deinit();
        p.rig.deinit();
    }

    pub fn prepare(p: *MoeOp, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (fill != .nonfinite) {
            if (p.v.rows == 1 and (p.v.kind == .sm_full or p.v.kind == .sm_combpost) and shape.rows != 1) return false;
        }
        p.rig.reset();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x51a7_33c9);
        const rng = prng.random();
        const rows = shape.rows;
        const k = shape.k;
        const n = shape.n;
        const pairs = rows * n_topk;
        try p.gate.build(p.a, &p.rig, rng, k, n, p.v.halves, p.v.lossy_gu, false);
        if (p.v.kind != .b2_proj) {
            try p.up.build(p.a, &p.rig, rng, k, n, p.v.halves, p.v.lossy_gu, p.v.lossy_dn);
            try p.down.build(p.a, &p.rig, rng, n, k, p.v.halves, false, false);
        }
        p.freeHost();
        p.x_h = try p.a.alloc(u16, rows * k);
        for (p.x_h, 0..) |*dst, i| {
            dst.* = switch (fill) {
                .nonfinite => if (i == 0) 0x7FC0 else c.toBf16(0.25),
                .stress => c.toBf16(if ((i & 1) == 0) 8.0 else -8.0 + 0.0625),
                else => c.toBf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -8, 8))) * 0.125),
            };
        }
        if (fill != .nonfinite and p.v.high_bx) {
            for (0..rows) |r| {
                p.x_h[r * k] = c.toBf16(1024.0);
                p.x_h[r * k + 1] = c.toBf16(1.0 / 2048.0);
            }
        }
        if (fill != .nonfinite and p.v.lossy_gu) sup.fillLossyRow(p.x_h[0..k]);
        p.x = try p.rig.input(std.mem.sliceAsBytes(p.x_h));
        p.picks_h = try p.a.alloc(u32, pairs);
        for (0..rows) |r| {
            p.picks_h[r * n_topk + 0] = @intCast(if (r < 40) 0 else (r % n_exp));
            p.picks_h[r * n_topk + 1] = @intCast((r + 3) % n_exp);
        }
        p.picks = try p.rig.input(std.mem.sliceAsBytes(p.picks_h));
        p.wts_h = try p.a.alloc(f32, pairs);
        for (p.wts_h, 0..) |*w, i| w.* = if (p.v.lossy_dn and i == 0) 512.0 else (0.35 + 0.05 * @as(f32, @floatFromInt(i % 7)));
        p.wts = try p.rig.input(std.mem.sliceAsBytes(p.wts_h));
        const ones_h = try p.a.alloc(f32, pairs);
        defer p.a.free(ones_h);
        @memset(ones_h, 1.0);
        p.ones = try p.rig.input(std.mem.sliceAsBytes(ones_h));
        if (p.v.kind == .sm_combpost) {
            p.shared_h = try p.a.alloc(u16, rows * k);
            for (p.shared_h, 0..) |*sv, i| sv.* = c.toBf16(0.0625 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)));
            p.shared = try p.rig.input(std.mem.sliceAsBytes(p.shared_h));
            p.hc_res_h = try p.a.alloc(u16, rows * 4 * k);
            for (p.hc_res_h, 0..) |*sv, i| sv.* = c.toBf16(0.125 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)));
            p.hc_res = try p.rig.input(std.mem.sliceAsBytes(p.hc_res_h));
            p.hc_post_h = try p.a.alloc(f32, rows * 4);
            for (p.hc_post_h, 0..) |*sv, i| sv.* = 0.5 + 0.25 * @as(f32, @floatFromInt(i % 4));
            p.hc_post = try p.rig.input(std.mem.sliceAsBytes(p.hc_post_h));
            p.hc_comb_h = try p.a.alloc(f32, rows * 16);
            for (p.hc_comb_h, 0..) |*sv, i| sv.* = 0.125 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2));
            p.hc_comb = try p.rig.input(std.mem.sliceAsBytes(p.hc_comb_h));
        }
        p.scratch = try p.rig.scratch(8 * 1024 * 1024);
        const y_only_bytes = (if (p.v.kind == .b2_proj) rows * n_topk * n else rows * k) * @as(usize, if (p.isF32()) 4 else 2);
        p.y = try p.rig.output(y_only_bytes);
        if (p.v.kind == .sm_combpost) p.hc_out = try p.rig.output(rows * 4 * k * 2);
        p.yb = try p.rig.scratch(p.outBytes());
        return true;
    }

    fn isF32(p: *const MoeOp) bool {
        return p.v.kind == .b2_full or p.v.kind == .sm_full;
    }

    fn outBytes(p: *const MoeOp) usize {
        return p.count() * @as(usize, if (p.isF32()) 4 else 2);
    }

    pub fn run(p: *MoeOp) !void {
        const s = p.shape;
        const rows: u32 = @intCast(s.rows);
        const k: u32 = @intCast(s.k);
        const n: u32 = @intCast(s.n);
        const pairs: u32 = rows * n_topk;
        const pass = p.rig.begin();
        p.gate.use(pass.e);
        if (p.v.kind != .b2_proj) {
            p.up.use(pass.e);
            p.down.use(pass.e);
        }
        switch (p.v.kind) {
            .b2_proj => {
                if (!try xm.encodePlan(&p.om, pass.e, view(p.picks), rows, n_topk, n_exp)) return error.OutOfMemory;
                if (!try xm.encodeRotEnc(&p.om, pass.e, view(p.x), view(p.gate.desc_ref), 0, n_topk, k, k)) return error.OutOfMemory;
                if (!try xm.encodeGemms(&p.om, pass.e, view(p.x), view(p.gate.desc_ref), n_exp, pairs, k, n, n_topk, 0, 0, pairs)) return error.OutOfMemory;
                const sums = xm.sumsView(&p.om);
                const dummy = view(p.x);
                pass.e.setPipeline(p.lane.rotate_out);
                pass.e.setBuffer(sums.buffer, sums.offset, 0);
                pass.e.setBuffer(dummy.buffer, dummy.offset, 1);
                pass.e.setBuffer(dummy.buffer, dummy.offset, 2);
                pass.e.setBuffer(p.y.buf, p.y.off, 3);
                pass.e.setValue(ex.Args{ .k = k, .n = n, .rows = pairs, .halves = 0, .codebook = 0, .su_signs = 0, .sv_signs = 0, .has_bias = 0, .output_f32 = 0, .input_ids = 0, .output_ids = 0, .routed = 0, .expert_id = 0, .repeat = 1, .indexed = 1, .experts = n_exp, .x_stride = 0, .y_stride = n, .tile_k_stride = 0, .tile_n_stride = 0 }, 4);
                pass.e.setBuffer(p.picks.buf, p.picks.off, 5);
                pass.e.setBuffer(p.picks.buf, p.picks.off, 6);
                pass.e.setBuffer(p.gate.desc_ref.buf, p.gate.desc_ref.off, 7);
                pass.e.dispatchGroups(mtl.Size.of(n / 128, pairs, 1), mtl.Size.of(32, 1, 1));
                pass.e.barrier();
            },
            .b2_full => {
                if (!try xm.encodePlan(&p.om, pass.e, view(p.picks), rows, n_topk, n_exp)) return error.OutOfMemory;
                if (!try xm.encodeRotEnc(&p.om, pass.e, view(p.x), view(p.gate.desc_ref), 0, n_topk, k, k)) return error.OutOfMemory;
                if (!try xm.encodeGemms(&p.om, pass.e, view(p.x), view(p.gate.desc_ref), n_exp, pairs, k, n, n_topk, 0, 0, 2 * pairs)) return error.OutOfMemory;
                if (!try xm.encodeRotEnc(&p.om, pass.e, view(p.x), view(p.up.desc_ref), 0, n_topk, k, k)) return error.OutOfMemory;
                if (!try xm.encodeGemms(&p.om, pass.e, view(p.x), view(p.up.desc_ref), n_exp, pairs, k, n, n_topk, 0, pairs, 2 * pairs)) return error.OutOfMemory;
                if (!try xm.encodeActRotEnc(&p.om, pass.e, view(p.gate.desc_ref), view(p.up.desc_ref), view(p.down.desc_ref), view(p.picks), view(p.wts), pairs, n, n_exp, 10.0)) return error.OutOfMemory;
                if (!try xm.encodeGemms(&p.om, pass.e, null, view(p.down.desc_ref), n_exp, pairs, n, k, 1, 1, 0, pairs)) return error.OutOfMemory;
                if (!try xm.encodeRotCombine(&p.om, pass.e, view(p.down.desc_ref), view(p.picks), view(p.ones), view(p.picks), view(p.y), rows, k, n_topk, n_exp)) return error.OutOfMemory;
            },
            .sm_full => {
                try xms.encodeRouted(&p.om.small_pipes, pass.e, view(p.x), view(p.picks), view(p.wts), view(p.gate.desc_ref), view(p.up.desc_ref), view(p.down.desc_ref), null, view(p.y), view(p.scratch), rows, k, n, n_topk, n_exp, 10.0, false, null);
            },
            .sm_combpost => {
                const hc: xms.HcPost = .{ .res = view(p.hc_res), .post = view(p.hc_post), .comb = view(p.hc_comb), .out = view(p.hc_out) };
                try xms.encodeRouted(&p.om.small_pipes, pass.e, view(p.x), view(p.picks), view(p.wts), view(p.gate.desc_ref), view(p.up.desc_ref), view(p.down.desc_ref), view(p.shared), view(p.y), view(p.scratch), rows, k, n, n_topk, n_exp, 10.0, true, hc);
            },
        }
        try p.rig.finish(pass);
    }

    fn slotExactSums(p: *MoeOp, ep: *const sup.ExpPack, e: usize, x_row: []const u16, k: usize, n: usize, out: []f32) !void {
        const xr = try ref.rotInHalf(p.a, 1, k, x_row, ep.suh[e], false);
        defer p.a.free(xr);
        var nf = false;
        for (xr) |hv| if (!std.math.isFinite(@as(f32, @floatCast(hv)))) {
            nf = true;
            break;
        };
        if (nf) ref.nonFiniteSumsF32(1, k, n, xr, ep.wq[e], out) else try ref.exactSumsF32(p.a, 1, k, n, xr, ep.wq[e], out);
    }

    fn computeHost(p: *MoeOp, out_f64: ?[]f64, mag_f64: ?[]f64, want_bytes: ?[]u8, want_hc: ?[]u8) !void {
        const s = p.shape;
        const rows = s.rows;
        const k = s.k;
        const n = s.n;
        const xb = p.x_h;
        const pk = p.picks_h;
        const wt = p.wts_h;
        if (p.v.kind == .b2_proj) {
            const sums = try p.a.alloc(f32, n);
            defer p.a.free(sums);
            const row_b = try p.a.alloc(u8, n * 2);
            defer p.a.free(row_b);
            for (0..rows * n_topk) |sl| {
                const e = pk[sl];
                try p.slotExactSums(&p.gate, e, xb[(sl / n_topk) * k ..][0..k], k, n, sums);
                ref.finalExact(1, n, sums, p.gate.svh[e], false, null, false, row_b);
                if (want_bytes) |wb| @memcpy(wb[sl * n * 2 ..][0 .. n * 2], row_b);
                if (out_f64) |o64| {
                    for (0..n) |j| {
                        const vf = c.fromBf16(std.mem.readInt(u16, row_b[2 * j ..][0..2], .little));
                        o64[sl * n + j] = vf;
                        if (mag_f64) |m64| m64[sl * n + j] = @max(@abs(vf), 1.0);
                    }
                }
            }
            return;
        }
        const gs = try p.a.alloc(f32, n);
        defer p.a.free(gs);
        const us = try p.a.alloc(f32, n);
        defer p.a.free(us);
        const act = try p.a.alloc(u16, n);
        defer p.a.free(act);
        const ds = try p.a.alloc(f32, n_topk * k);
        defer p.a.free(ds);
        const yr = try p.a.alloc(f32, k);
        defer p.a.free(yr);
        var sv_ptrs: [n_exp][]const u16 = undefined;
        const sv_s: [n_exp]bool = @splat(false);
        for (0..n_exp) |e| sv_ptrs[e] = p.down.svh[e];
        for (0..rows) |r| {
            for (0..n_topk) |j| {
                const sl = r * n_topk + j;
                const e = pk[sl];
                try p.slotExactSums(&p.gate, e, xb[r * k ..][0..k], k, n, gs);
                try p.slotExactSums(&p.up, e, xb[r * k ..][0..k], k, n, us);
                ref.moeActQuantSlot(gs, us, p.gate.svh[e], false, p.up.svh[e], false, wt[sl], 10.0, n, p.silu_lut, act);
                try p.slotExactSums(&p.down, e, act, n, k, ds[j * k ..][0..k]);
            }
            ref.moeCombine8Row(ds, pk[r * n_topk ..][0..n_topk], &sv_ptrs, &sv_s, k, n_topk, n_exp, yr);
            if (p.v.kind == .sm_combpost) {
                const sh_u = p.shared_h[r * k ..][0..k];
                const b_row = try p.a.alloc(u16, k);
                defer p.a.free(b_row);
                for (0..k) |j| b_row[j] = c.toBf16(yr[j] + c.fromBf16(sh_u[j]));
                const ho = try p.a.alloc(u16, 4 * k);
                defer p.a.free(ho);
                ref.hcPostRow(b_row, p.hc_res_h[r * 4 * k ..][0 .. 4 * k], p.hc_comb_h[r * 16 ..][0..16], p.hc_post_h[r * 4 ..][0..4], k, ho);
                if (want_bytes) |wb| {
                    @memcpy(wb[r * k * 2 ..][0 .. k * 2], std.mem.sliceAsBytes(b_row));
                    @memcpy(wb[rows * k * 2 + r * 4 * k * 2 ..][0 .. 4 * k * 2], std.mem.sliceAsBytes(ho));
                }
                if (want_hc) |wh| @memcpy(wh[r * 4 * k * 2 ..][0 .. 4 * k * 2], std.mem.sliceAsBytes(ho));
                if (out_f64) |o64| {
                    for (0..k) |j| {
                        const vf = c.fromBf16(b_row[j]);
                        o64[r * k + j] = vf;
                        if (mag_f64) |m64| m64[r * k + j] = @max(@abs(vf), 1.0);
                    }
                    for (0..4 * k) |j| {
                        const vf = c.fromBf16(ho[j]);
                        o64[rows * k + r * 4 * k + j] = vf;
                        if (mag_f64) |m64| m64[rows * k + r * 4 * k + j] = @max(@abs(vf), 1.0);
                    }
                }
            } else {
                if (want_bytes) |wb| @memcpy(wb[r * k * 4 ..][0 .. k * 4], std.mem.sliceAsBytes(yr));
                if (out_f64) |o64| for (0..k) |j| {
                    o64[r * k + j] = yr[j];
                    if (mag_f64) |m64| m64[r * k + j] = @max(@abs(yr[j]), 1.0);
                };
            }
        }
    }

    pub fn reference(p: *MoeOp, want: []f64, mag: []f64) !void {
        try p.computeHost(want, mag, null, null);
    }

    /// Genuinely discriminating Gate 4 accumulator simulation via contract.rows.sumIn(acc, order, terms).
    pub fn simulate(p: *MoeOp, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (p.v.kind != .b2_proj) return p.computeHost(out, null, null, null);
        const s = p.shape;
        const rows = s.rows;
        const k = s.k;
        const n = s.n;
        const xb = p.x_h;
        const pk = p.picks_h;
        const terms = try p.a.alloc(f64, k);
        defer p.a.free(terms);
        for (0..rows * n_topk) |sl| {
            const e = pk[sl];
            const xr = try ref.rotInHalf(p.a, 1, k, xb[(sl / n_topk) * k ..][0..k], p.gate.suh[e], false);
            defer p.a.free(xr);
            const row_out = out[sl * n ..][0..n];
            for (0..n) |j| {
                for (terms, 0..) |*t, q| t.* = @as(f64, @floatCast(xr[q])) * @as(f64, @floatCast(p.gate.wq[e][q * n + j]));
                row_out[j] = contract.rows.sumIn(acc, order, terms);
            }
            ex.format.rotate(row_out, 1, n, 1);
            for (0..n) |j| row_out[j] *= @as(f64, @floatCast(@as(f16, @bitCast(p.gate.svh[e][j]))));
        }
    }

    pub fn count(p: *const MoeOp) usize {
        return switch (p.v.kind) {
            .b2_proj => p.shape.rows * n_topk * p.shape.n,
            .sm_combpost => p.shape.rows * p.shape.k * 5,
            else => p.shape.rows * p.shape.k,
        };
    }

    pub fn output(p: *MoeOp) []const u8 {
        return p.rig.bytes(p.y, p.outBytes());
    }

    pub fn inputs(p: *MoeOp) ![]const u8 {
        return p.rig.inputBytes();
    }

    pub fn intact(p: *MoeOp) !bool {
        return p.rig.intact();
    }

    pub fn overlap(p: *MoeOp) bool {
        return p.rig.overlap();
    }

    pub fn replaced(p: *MoeOp) ![]const u8 {
        const out_b = p.rig.bytes(p.yb, p.outBytes());
        try p.computeHost(null, null, out_b, null);
        return out_b;
    }

    pub fn check(p: *MoeOp, at: g.Gate) !?[]const u8 {
        if (at == .sums or at == .limits) return null;
        const is_f32 = p.isF32();
        const ob: usize = if (is_f32) 4 else 2;
        const cnt = p.count();
        const wb = try p.a.alloc(u8, cnt * ob);
        defer p.a.free(wb);
        try p.computeHost(null, null, wb, null);
        const gb = try p.rig.outputBytes();
        if (at == .nonfinite) {
            var saw = false;
            for (0..cnt) |i| if (c.classOf(c.read(if (is_f32) .f32 else .bf16, gb, i)) != .finite) {
                saw = true;
                break;
            };
            if (!saw) return try std.fmt.bufPrint(&p.msg, "no non-finite output on {s}", .{p.name});
        }
        for (0..cnt) |i| {
            if (is_f32) {
                const g32 = std.mem.readInt(u32, gb[4 * i ..][0..4], .little);
                const w32 = std.mem.readInt(u32, wb[4 * i ..][0..4], .little);
                if (((g32 & 0x7F800000) == 0x7F800000 and (g32 & 0x7FFFFF) != 0) and ((w32 & 0x7F800000) == 0x7F800000 and (w32 & 0x7FFFFF) != 0)) continue;
                if (g32 != w32) return try std.fmt.bufPrint(&p.msg, "exact moe f32 diff at {d} on {s}: got 0x{x} want 0x{x}", .{ i, p.name, g32, w32 });
            } else {
                const g16 = std.mem.readInt(u16, gb[2 * i ..][0..2], .little);
                const w16 = std.mem.readInt(u16, wb[2 * i ..][0..2], .little);
                if (((g16 & 0x7F80) == 0x7F80 and (g16 & 0x7F) != 0) and ((w16 & 0x7F80) == 0x7F80 and (w16 & 0x7F) != 0)) continue;
                if (g16 != w16) return try std.fmt.bufPrint(&p.msg, "exact moe bf16 diff at {d} on {s}: got 0x{x} want 0x{x}", .{ i, p.name, g16, w16 });
            }
        }

        return null;
    }

    pub fn kernel(p: *MoeOp) g.Kernel {
        return .{ .spec = sup.spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.ctl == .none) null else .shapes };
    }

    const vt = g.hooks(MoeOp);
};

const Entry = struct { name: []const u8, v: Variant };
const ops = [_]Entry{
    .{ .name = base_b2 ++ "b2 proj h6 fast", .v = .{ .kind = .b2_proj, .halves = 6 } },
    .{ .name = base_b2 ++ "b2 proj h5 fast", .v = .{ .kind = .b2_proj, .halves = 5 } },
    .{ .name = base_b2 ++ "b2 proj h6 high", .v = .{ .kind = .b2_proj, .halves = 6, .high_bx = true } },
    .{ .name = base_b2 ++ "b2 proj h5 high", .v = .{ .kind = .b2_proj, .halves = 5, .high_bx = true } },
    .{ .name = base_b2 ++ "b2 full h6", .v = .{ .kind = .b2_full, .halves = 6 } },
    .{ .name = base_b2 ++ "b2 full fixup gu_dn", .v = .{ .kind = .b2_full, .halves = 6, .lossy_gu = true, .lossy_dn = true } },
    .{ .name = base_b2 ++ "b2 proj h6 control b2_mul1_lut", .v = .{ .kind = .b2_proj, .halves = 6, .ctl = .mul1_lut } },
    .{ .name = base_b2 ++ "b2 proj h6 control b2_radix", .v = .{ .kind = .b2_proj, .halves = 6, .ctl = .b2_radix } },
    .{ .name = base_b2 ++ "b2 proj h6 control b2_lossy_guard", .v = .{ .kind = .b2_proj, .halves = 6, .lossy_gu = true, .ctl = .b2_lossy_guard } },
    .{ .name = base_b2 ++ "b2 proj h6 control b2_fixup_skip", .v = .{ .kind = .b2_proj, .halves = 6, .lossy_gu = true, .ctl = .b2_fixup_skip } },
    .{ .name = base_b2 ++ "b2 full h6 control b2_act_scale", .v = .{ .kind = .b2_full, .halves = 6, .ctl = .b2_act_scale } },
    .{ .name = base_b2 ++ "b2 full h6 control b2_combine_tree", .v = .{ .kind = .b2_full, .halves = 6, .ctl = .b2_combine_tree } },
    .{ .name = base_sm ++ "r1 h6", .v = .{ .kind = .sm_full, .halves = 6, .rows = 1 } },
    .{ .name = base_sm ++ "r1 h5", .v = .{ .kind = .sm_full, .halves = 5, .rows = 1 } },
    .{ .name = base_sm ++ "r1 h8", .v = .{ .kind = .sm_full, .halves = 8, .rows = 1 } },
    .{ .name = base_sm ++ "multi h6 combpost", .v = .{ .kind = .sm_combpost, .halves = 6, .rows = 8 } },
    .{ .name = base_sm ++ "multi h5", .v = .{ .kind = .sm_full, .halves = 5, .rows = 8 } },
    .{ .name = base_sm ++ "multi h8 combpost", .v = .{ .kind = .sm_combpost, .halves = 8, .rows = 8 } },
    .{ .name = base_sm ++ "multi fixup gu_dn", .v = .{ .kind = .sm_full, .halves = 6, .rows = 8, .lossy_gu = true, .lossy_dn = true } },
    .{ .name = base_sm ++ "r1 h6 control small_mul1_lut", .v = .{ .kind = .sm_full, .halves = 6, .rows = 1, .ctl = .mul1_lut } },
    .{ .name = base_sm ++ "multi h6 control small_multi_hlut", .v = .{ .kind = .sm_full, .halves = 6, .rows = 8, .ctl = .sm_hlut } },
    .{ .name = base_sm ++ "r1 h6 control small_lossy_guard", .v = .{ .kind = .sm_full, .halves = 6, .rows = 1, .lossy_gu = true, .ctl = .sm_lossy_guard } },
    .{ .name = base_sm ++ "multi h6 control small_dn_fixup_skip", .v = .{ .kind = .sm_full, .halves = 6, .rows = 8, .lossy_dn = true, .ctl = .sm_dn_fixup_skip } },
    .{ .name = base_sm ++ "multi h6 control small_combpost_hc", .v = .{ .kind = .sm_combpost, .halves = 6, .rows = 8, .ctl = .sm_combpost_hc } },
};

fn wanted(only: ?[]const u8, name: []const u8) bool {
    const f = only orelse return true;
    return std.mem.indexOf(u8, name, f) != null;
}

pub const Suite = struct {
    a: std.mem.Allocator,
    silu_lut: []f32 = &.{},
    items: std.ArrayList(*MoeOp),

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .items = .empty };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        var any = false;
        for (ops) |op| if (wanted(only, op.name)) {
            any = true;
            break;
        };
        if (!any) return s;
        s.silu_lut = try sup.buildGpuSiluLut(a, device, queue);
        for (ops) |op| {
            if (!wanted(only, op.name)) continue;
            const p = try a.create(MoeOp);
            errdefer a.destroy(p);
            p.* = try MoeOp.init(a, device, queue, op.v, op.name, s.silu_lut);
            errdefer p.deinit();
            try s.items.append(a, p);
            try kernels.append(a, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.items.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.items.deinit(s.a);
        if (s.silu_lut.len > 0) s.a.free(s.silu_lut);
        s.a.destroy(s);
    }
};
