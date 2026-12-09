//! Fused MoE epilogue parity (`act_quant={0,1}`) and live Apple Silicon `16-col W=8` vs `moe128` benchmark.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const sup = @import("exl3_fast_test_support.zig");

const MatrixFixture = sup.MatrixFixture;
const makeInput = sup.makeInput;
const complete = sup.complete;
const benchGpu = sup.benchGpu;
const bf16 = sup.bf16;
const bf16ToF32 = sup.bf16ToF32;

fn cpuSwiGLURotated(
    gate_bf: []const u16,
    up_bf: []const u16,
    weights: []const f32,
    routes: []const u32,
    down_mats: []const MatrixFixture,
    out_rot: []f16,
    slots: usize,
    k_int: usize,
    act_quant: bool,
    limit: f32,
) void {
    for (0..slots) |row| {
        const ex_id = routes[row];
        const dm = down_mats[ex_id];
        const w = weights[row];
        var blk: [128]f32 = undefined;
        var base: usize = 0;
        while (base < k_int) : (base += 128) {
            var q32: [32]f32 = undefined;
            for (0..4) |j| {
                for (0..32) |lane| {
                    const col = base + j * 32 + lane;
                    const g_raw = bf16ToF32(gate_bf[row * k_int + col]);
                    const u_raw = bf16ToF32(up_bf[row * k_int + col]);
                    const g = if (std.math.isNan(g_raw)) g_raw else @min(g_raw, limit);
                    const u = if (std.math.isNan(u_raw)) u_raw else std.math.clamp(u_raw, -limit, limit);
                    const silu = g / (1.0 + @exp(-g));
                    const s = w * (silu * u);
                    q32[lane] = bf16ToF32(bf16(s));
                }
                if (act_quant) sup.actQuantBlock32(&q32);
                for (0..32) |lane| {
                    const col = base + j * 32 + lane;
                    const scale: f32 = if (dm.matrix.suh_format == .packed_signs) blk_s: {
                        const word = dm.buffers[1].slice(u16, k_int / 16 + 8)[8 + col / 16];
                        break :blk_s if (((word >> @as(u4, @intCast(col & 15))) & 1) != 0) -1.0 else 1.0;
                    } else @floatCast(dm.buffers[1].slice(f16, k_int + 8)[8 + col]);
                    blk[j * 32 + lane] = q32[lane] * scale;
                }
            }
            ex.decoder.hadamard(&blk);
            for (0..128) |i| out_rot[row * k_int + base + i] = @floatCast(blk[i]);
        }
    }
}

test "parity: fused MoE epilogues (rot_swiglu_prerotate act_quant={0,1} + rot_combine) across rows=1,5,16,18" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();

    const k_hid: usize = 512;
    const k_int: usize = 256;
    const n_exp: usize = 8;
    const widths = [_]u16{ 5, 6, 8, 12, 6, 5, 8, 6 };
    var w1: [n_exp]MatrixFixture = undefined;
    var w3: [n_exp]MatrixFixture = undefined;
    var w2: [n_exp]MatrixFixture = undefined;
    for (0..n_exp) |i| {
        w1[i] = try MatrixFixture.init(device, k_hid, k_int, widths[i], .mul1, 0xD100 + i * 17, (i & 1) == 0, (i & 2) == 0);
        w3[i] = try MatrixFixture.init(device, k_hid, k_int, widths[i], .mul1, 0xD200 + i * 19, (i & 2) == 0, (i & 1) == 0);
        w2[i] = try MatrixFixture.init(device, k_int, k_hid, widths[i], .mul1, 0xD300 + i * 23, (i & 1) == 1, (i & 2) == 2);
    }
    defer for (0..n_exp) |i| {
        w1[i].deinit();
        w3[i].deinit();
        w2[i].deinit();
    };
    const fused_desc = try device.buffer(2 * n_exp * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer fused_desc.deinit();
    const down_desc = try device.buffer(n_exp * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer down_desc.deinit();
    for (0..n_exp) |i| {
        fused_desc.slice(ex.ExpertDescriptor, 2 * n_exp)[i] = try ex.descriptor(w1[i].matrix);
        fused_desc.slice(ex.ExpertDescriptor, 2 * n_exp)[n_exp + i] = try ex.descriptor(w3[i].matrix);
        down_desc.slice(ex.ExpertDescriptor, n_exp)[i] = try ex.descriptor(w2[i].matrix);
    }

    const Case = struct { rows: usize, picks: usize, act_quant: bool };
    for ([_]Case{
        .{ .rows = 1, .picks = 3, .act_quant = false },
        .{ .rows = 1, .picks = 6, .act_quant = true },
        .{ .rows = 5, .picks = 6, .act_quant = false },
        .{ .rows = 16, .picks = 6, .act_quant = true },
        .{ .rows = 18, .picks = 6, .act_quant = true },
    }) |c| {
        const slots = c.rows * c.picks;
        const gu_slots = 2 * slots;
        const x = try makeInput(device, c.rows, k_hid);
        defer x.deinit();
        const route_ids = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
        defer route_ids.deinit();
        const route_wts = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
        defer route_wts.deinit();
        const fused_ids = try device.buffer(gu_slots * 4, mtl.ResourceOptions.shared);
        defer fused_ids.deinit();
        const fused_src = try device.buffer(gu_slots * 4, mtl.ResourceOptions.shared);
        defer fused_src.deinit();
        const shared_down = try device.buffer(c.rows * k_hid * 2, mtl.ResourceOptions.shared);
        defer shared_down.deinit();

        var prng = std.Random.DefaultPrng.init(0xF05E + c.rows * 31 + c.picks);
        const rng = prng.random();
        for (0..c.rows) |r| {
            for (0..c.picks) |p_i| {
                const ex_id: u32 = @intCast((n_exp - 1 - p_i + r * 3) % n_exp);
                const idx = r * c.picks + p_i;
                route_ids.slice(u32, slots)[idx] = ex_id;
                route_wts.slice(f32, slots)[idx] = 0.1 + rng.float(f32) * 0.5;
            }
        }
        for (shared_down.slice(u16, c.rows * k_hid)) |*s| s.* = bf16((rng.float(f32) - 0.5) * 0.5);

        const scratch_len = try fast.moeScratchBytes(k_hid, k_int, slots);
        const scratch_ref = try device.buffer(scratch_len, mtl.ResourceOptions.shared);
        defer scratch_ref.deinit();
        const scratch_got = try device.buffer(scratch_len, mtl.ResourceOptions.shared);
        defer scratch_got.deinit();
        const gate_buf = try device.buffer(gu_slots * k_int * 2, mtl.ResourceOptions.shared);
        defer gate_buf.deinit();
        const rot_ref_buf = try device.buffer(slots * k_int * 2, mtl.ResourceOptions.shared);
        defer rot_ref_buf.deinit();
        const routed_buf = try device.buffer(slots * k_hid * 2, mtl.ResourceOptions.shared);
        defer routed_buf.deinit();
        const branch_got = try device.buffer(c.rows * k_hid * 2, mtl.ResourceOptions.shared);
        defer branch_got.deinit();

        const exp_gu: ex.Experts = .{ .descriptors = .{ .buffer = fused_desc }, .count = 2 * n_exp, .k = k_hid, .n = k_int };
        const exp_dn: ex.Experts = .{ .descriptors = .{ .buffer = down_desc }, .count = n_exp, .k = k_int, .n = k_hid };
        const r_gu: ex.Rows = .{ .count = gu_slots, .x_stride = k_hid, .y_stride = k_int, .output = .bf16, .input_rows = c.rows, .input_ids = .{ .buffer = fused_src }, .output_rows = gu_slots, .routes = .{ .ids = .{ .buffer = fused_ids }, .repeat = 1 } };
        const r_dn: ex.Rows = .{ .count = slots, .x_stride = k_int, .y_stride = k_hid, .output = .bf16, .input_rows = slots, .output_rows = slots, .routes = .{ .ids = .{ .buffer = route_ids }, .repeat = 1 } };

        // 1. Unfused reference: gateup + CPU SwiGLU/act_quant + down + CPU sorted combine.
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..n_exp) |i| {
                ex.useMatrix(e, w1[i].matrix);
                ex.useMatrix(e, w3[i].matrix);
            }
            fast.encode.encodeGateUpRoutes(&p, e, .{ .buffer = route_ids }, .{ .buffer = fused_ids }, .{ .buffer = fused_src }, .{ .rows = @intCast(c.rows), .picks = @intCast(c.picks), .experts = n_exp });
            try fast.encode.encodeIndexed(&p, e, exp_gu, .{ .buffer = x }, .{ .buffer = gate_buf }, .{ .buffer = scratch_ref }, r_gu, .{});
            try complete(cb, e);
        }
        cpuSwiGLURotated(
            gate_buf.slice(u16, gu_slots * k_int)[0 .. slots * k_int],
            gate_buf.slice(u16, gu_slots * k_int)[slots * k_int ..],
            route_wts.slice(f32, slots),
            route_ids.slice(u32, slots),
            &w2,
            rot_ref_buf.slice(f16, slots * k_int),
            slots,
            k_int,
            c.act_quant,
            10.0,
        );
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..n_exp) |i| ex.useMatrix(e, w2[i].matrix);
            try fast.encode.encodeIndexed(&p, e, exp_dn, .{ .buffer = rot_ref_buf }, .{ .buffer = routed_buf }, .{ .buffer = scratch_ref }, r_dn, .{ .prerotated = true });
            try complete(cb, e);
        }

        // 2. Fused path: gateup (no_epilogue) -> rot_swiglu_prerotate -> down (prerotated, no_epilogue) -> rot_combine!
        {
            const gu_sums_off = try fast.sumsOffset(k_hid, gu_slots);
            const dn_sums_off = try fast.sumsOffset(k_int, slots);
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..n_exp) |i| {
                ex.useMatrix(e, w1[i].matrix);
                ex.useMatrix(e, w3[i].matrix);
                ex.useMatrix(e, w2[i].matrix);
            }
            try fast.encode.encodeIndexed(&p, e, exp_gu, .{ .buffer = x }, .{ .buffer = gate_buf }, .{ .buffer = scratch_got }, r_gu, .{ .no_epilogue = true });
            fast.encode.encodeRotSwiGLUPreRotate(
                &p,
                e,
                .{ .buffer = scratch_got, .offset = gu_sums_off },
                .{ .buffer = scratch_got, .offset = gu_sums_off + slots * k_int * 4 },
                .{ .buffer = route_wts },
                .{ .buffer = route_ids },
                .{ .buffer = fused_ids },
                .{ .buffer = fused_desc },
                .{ .buffer = down_desc },
                .{ .buffer = scratch_got },
                .{ .rows = @intCast(slots), .k = k_int, .weighted = 1, .experts = n_exp, .gateup_experts = 2 * n_exp, .up_row_off = @intCast(slots), .act_quant = @intFromBool(c.act_quant), .limit = 10.0 },
            );
            try fast.encode.encodeIndexed(&p, e, exp_dn, .{ .buffer = scratch_got }, .{ .buffer = routed_buf }, .{ .buffer = scratch_got }, r_dn, .{ .prerotated = true, .no_epilogue = true });
            fast.encode.encodeRotCombine(&p, e, .{ .buffer = scratch_got, .offset = dn_sums_off }, .{ .buffer = shared_down }, .{ .buffer = route_ids }, .{ .buffer = down_desc }, .{ .buffer = branch_got }, .{ .rows = @intCast(c.rows), .n = k_hid, .picks = @intCast(c.picks), .experts = n_exp, .shared_stride = k_hid, .y_stride = k_hid, .has_shared = 1 });
            try complete(cb, e);
        }

        // Check rotated activations (<= 1 ULP in fp16 from Metal precise::exp vs host @exp) and final combined branch!
        const rot_ref = rot_ref_buf.slice(f16, slots * k_int);
        const rot_got = scratch_got.slice(f16, slots * k_int);
        var max_rot_diff: f32 = 0.0;
        var rot_mag: f32 = 1.0;
        for (rot_ref, rot_got) |a, b| {
            const af: f32 = @floatCast(a);
            rot_mag = @max(rot_mag, @abs(af));
            max_rot_diff = @max(max_rot_diff, @abs(af - @as(f32, @floatCast(b))));
        }

        const r_u16 = routed_buf.slice(u16, slots * k_hid);
        const sh_u16 = shared_down.slice(u16, c.rows * k_hid);
        const br_got = branch_got.slice(u16, c.rows * k_hid);
        const ids_s = route_ids.slice(u32, slots);
        var max_br_diff: f32 = 0.0;
        var br_mag: f32 = 1.0;
        for (0..c.rows) |r| {
            var order: [8]usize = undefined;
            for (0..c.picks) |i| order[i] = i;
            for (1..c.picks) |i| {
                const cur = order[i];
                var j = i;
                while (j > 0 and ids_s[r * c.picks + order[j - 1]] > ids_s[r * c.picks + cur]) {
                    order[j] = order[j - 1];
                    j -= 1;
                }
                order[j] = cur;
            }
            for (0..k_hid) |col| {
                var sum: f32 = 0;
                for (0..c.picks) |rank| sum += bf16ToF32(r_u16[(r * c.picks + order[rank]) * k_hid + col]);
                sum += bf16ToF32(sh_u16[r * k_hid + col]);
                const exp_v = bf16ToF32(bf16(sum));
                const got_v = bf16ToF32(br_got[r * k_hid + col]);
                br_mag = @max(br_mag, @abs(exp_v));
                max_br_diff = @max(max_br_diff, @abs(exp_v - got_v));
            }
        }
        const rot_rel = max_rot_diff / rot_mag;
        std.debug.print("PASS fused MoE epilogue (rows={d} picks={d} act_quant={}): max_rot_rel={e:.2} max_branch_rel={e:.2}\n", .{ c.rows, c.picks, c.act_quant, rot_rel, max_br_diff / br_mag });
        try std.testing.expect(rot_rel <= (if (c.act_quant) @as(f32, 1e-2) else @as(f32, 1e-4)));
        try std.testing.expect(max_br_diff / br_mag <= (if (c.act_quant) @as(f32, 1e-2) else @as(f32, 1e-4)));
    }
}

test "benchmark real DeepSeek-V4.1 MoE shapes: 16-col W=8 vs moe128 and fused epilogues" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    const dev_name = std.mem.span(device.name());
    std.debug.print("\n=== DeepSeek-V4.1 EXL3 Fast MoE Benchmark ({s}, gen={d}, auto prefer_moe128={}) ===\n", .{ dev_name, device.generation(), p.prefer_moe128 });

    const k_hid: usize = 5120;
    const k_int: usize = 2304;
    const n_exp: usize = 32;
    var w1: [n_exp]MatrixFixture = undefined;
    var w3: [n_exp]MatrixFixture = undefined;
    var w2: [n_exp]MatrixFixture = undefined;
    for (0..n_exp) |i| {
        w1[i] = try MatrixFixture.init(device, k_hid, k_int, 6, .mul1, 0xE100 + i * 7, false, false);
        w3[i] = try MatrixFixture.init(device, k_hid, k_int, 6, .mul1, 0xE200 + i * 11, false, false);
        w2[i] = try MatrixFixture.init(device, k_int, k_hid, 6, .mul1, 0xE300 + i * 13, false, false);
    }
    defer for (0..n_exp) |i| {
        w1[i].deinit();
        w3[i].deinit();
        w2[i].deinit();
    };
    const fused_desc = try device.buffer(2 * n_exp * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer fused_desc.deinit();
    const down_desc = try device.buffer(n_exp * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer down_desc.deinit();
    for (0..n_exp) |i| {
        fused_desc.slice(ex.ExpertDescriptor, 2 * n_exp)[i] = try ex.descriptor(w1[i].matrix);
        fused_desc.slice(ex.ExpertDescriptor, 2 * n_exp)[n_exp + i] = try ex.descriptor(w3[i].matrix);
        down_desc.slice(ex.ExpertDescriptor, n_exp)[i] = try ex.descriptor(w2[i].matrix);
    }

    for ([_]usize{ 1, 5, 16, 18 }) |rows| {
        const slots = rows * 6;
        const gu_slots = 2 * slots;
        const x = try makeInput(device, rows, k_hid);
        defer x.deinit();
        const route_ids = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
        defer route_ids.deinit();
        const route_wts = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
        defer route_wts.deinit();
        const fused_ids = try device.buffer(gu_slots * 4, mtl.ResourceOptions.shared);
        defer fused_ids.deinit();
        const fused_src = try device.buffer(gu_slots * 4, mtl.ResourceOptions.shared);
        defer fused_src.deinit();
        const shared_down = try device.buffer(rows * k_hid * 2, mtl.ResourceOptions.shared);
        defer shared_down.deinit();
        const branch = try device.buffer(rows * k_hid * 2, mtl.ResourceOptions.shared);
        defer branch.deinit();
        const scratch = try device.buffer(try fast.moeScratchBytes(k_hid, k_int, slots), mtl.ResourceOptions.shared);
        defer scratch.deinit();
        for (0..rows) |r| for (0..6) |pi| {
            const idx = r * 6 + pi;
            const ex_id: u32 = @intCast((r * 6 + pi) % n_exp);
            route_ids.slice(u32, slots)[idx] = ex_id;
            route_wts.slice(f32, slots)[idx] = 0.25;
            fused_ids.slice(u32, gu_slots)[idx] = ex_id;
            fused_ids.slice(u32, gu_slots)[slots + idx] = ex_id + @as(u32, n_exp);
            fused_src.slice(u32, gu_slots)[idx] = @intCast(r);
            fused_src.slice(u32, gu_slots)[slots + idx] = @intCast(r);
        };
        const exp_gu: ex.Experts = .{ .descriptors = .{ .buffer = fused_desc }, .count = 2 * n_exp, .k = k_hid, .n = k_int };
        const exp_dn: ex.Experts = .{ .descriptors = .{ .buffer = down_desc }, .count = n_exp, .k = k_int, .n = k_hid };
        const r_gu: ex.Rows = .{ .count = gu_slots, .x_stride = k_hid, .y_stride = k_int, .output = .bf16, .input_rows = rows, .input_ids = .{ .buffer = fused_src }, .output_rows = gu_slots, .routes = .{ .ids = .{ .buffer = fused_ids }, .repeat = 1 } };
        const r_dn: ex.Rows = .{ .count = slots, .x_stride = k_int, .y_stride = k_hid, .output = .bf16, .input_rows = slots, .output_rows = slots, .routes = .{ .ids = .{ .buffer = route_ids }, .repeat = 1 } };
        const gu_sums_off = try fast.sumsOffset(k_hid, gu_slots);
        const dn_sums_off = try fast.sumsOffset(k_int, slots);
        const unique_ex: usize = @min(slots, n_exp);
        const wt_mb: f64 = @as(f64, @floatFromInt(unique_ex * 3 * try w1[0].matrix.storageBytes())) / 1e6;

        const MoeRunner = struct {
            pp: *const fast.Pipelines,
            w1s: []const MatrixFixture,
            w3s: []const MatrixFixture,
            w2s: []const MatrixFixture,
            egu: ex.Experts,
            edn: ex.Experts,
            rgu: ex.Rows,
            rdn: ex.Rows,
            xv: ex.View,
            rw: mtl.Buffer,
            ri: mtl.Buffer,
            fi: mtl.Buffer,
            fd: mtl.Buffer,
            dd: mtl.Buffer,
            sh: mtl.Buffer,
            br: mtl.Buffer,
            sc: mtl.Buffer,
            r_cnt: usize,
            sl: usize,
            gu_off: usize,
            dn_off: usize,
            moe128: bool,
            pub fn run(self: @This(), e: mtl.ComputeEncoder) !void {
                for (0..n_exp) |i| {
                    ex.useMatrix(e, self.w1s[i].matrix);
                    ex.useMatrix(e, self.w3s[i].matrix);
                    ex.useMatrix(e, self.w2s[i].matrix);
                }
                try fast.encode.encodeIndexed(self.pp, e, self.egu, self.xv, .{ .buffer = self.sc }, .{ .buffer = self.sc }, self.rgu, .{ .no_epilogue = true, .force_moe128 = self.moe128 });
                fast.encode.encodeRotSwiGLUPreRotate(self.pp, e, .{ .buffer = self.sc, .offset = self.gu_off }, .{ .buffer = self.sc, .offset = self.gu_off + self.sl * k_int * 4 }, .{ .buffer = self.rw }, .{ .buffer = self.ri }, .{ .buffer = self.fi }, .{ .buffer = self.fd }, .{ .buffer = self.dd }, .{ .buffer = self.sc }, .{ .rows = @intCast(self.sl), .k = k_int, .weighted = 1, .experts = n_exp, .gateup_experts = 2 * n_exp, .up_row_off = @intCast(self.sl), .act_quant = 1, .limit = 10.0 });
                try fast.encode.encodeIndexed(self.pp, e, self.edn, .{ .buffer = self.sc }, .{ .buffer = self.sc }, .{ .buffer = self.sc }, self.rdn, .{ .prerotated = true, .no_epilogue = true, .force_moe128 = self.moe128 });
                fast.encode.encodeRotCombine(self.pp, e, .{ .buffer = self.sc, .offset = self.dn_off }, .{ .buffer = self.sh }, .{ .buffer = self.ri }, .{ .buffer = self.dd }, .{ .buffer = self.br }, .{ .rows = @intCast(self.r_cnt), .n = k_hid, .picks = 6, .experts = n_exp, .shared_stride = k_hid, .y_stride = k_hid, .has_shared = 1 });
            }
        };

        const t_w8 = try benchGpu(queue, MoeRunner{ .pp = &p, .w1s = &w1, .w3s = &w3, .w2s = &w2, .egu = exp_gu, .edn = exp_dn, .rgu = r_gu, .rdn = r_dn, .xv = .{ .buffer = x }, .rw = route_wts, .ri = route_ids, .fi = fused_ids, .fd = fused_desc, .dd = down_desc, .sh = shared_down, .br = branch, .sc = scratch, .r_cnt = rows, .sl = slots, .gu_off = gu_sums_off, .dn_off = dn_sums_off, .moe128 = false }, 3, 10);
        const t_128 = try benchGpu(queue, MoeRunner{ .pp = &p, .w1s = &w1, .w3s = &w3, .w2s = &w2, .egu = exp_gu, .edn = exp_dn, .rgu = r_gu, .rdn = r_dn, .xv = .{ .buffer = x }, .rw = route_wts, .ri = route_ids, .fi = fused_ids, .fd = fused_desc, .dd = down_desc, .sh = shared_down, .br = branch, .sc = scratch, .r_cnt = rows, .sl = slots, .gu_off = gu_sums_off, .dn_off = dn_sums_off, .moe128 = true }, 3, 10);
        std.debug.print("MoE fused r={d:>2} (uniq={d:>2}, {d:>5.1}MB): 16col-W8={d:.3}ms ({d:>5.1} GB/s) | moe128={d:.3}ms ({d:>5.1} GB/s) | ratio(W8/128)={d:.2}x\n", .{
            rows, unique_ex, wt_mb, t_w8 * 1e3, wt_mb / (t_w8 * 1e3), t_128 * 1e3, wt_mb / (t_128 * 1e3), t_w8 / t_128,
        });
    }
}
