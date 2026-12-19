//! Exact host mirror of Qwen4 zero-copy safetensors Metal MoE kernels for 0-ULP decode/prefill parity.
const std = @import("std");
const plan_mod = @import("metal_safetensors_moe_plan.zig");
const oracle = plan_mod.oracle;
const km = @import("metal_safetensors_moe_kernels.zig");

pub fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

pub fn f32FromBf16(raw: u16) f32 {
    return @bitCast(@as(u32, raw) << 16);
}

pub fn simDecodeE2m1(nib: u4) f32 {
    const mag: u32 = nib & 7;
    var v: f32 = 0.0;
    if (mag == 1) v = 0.5 else if (mag == 2) v = 1.0 else if (mag == 3) v = 1.5 else if (mag == 4) v = 2.0 else if (mag == 5) v = 3.0 else if (mag == 6) v = 4.0 else if (mag == 7) v = 6.0;
    if ((nib & 8) != 0) return @bitCast(@as(u32, @bitCast(v)) | 0x8000_0000);
    return v;
}

pub fn simDecodeE4m3(code: u8) f32 {
    const c: u32 = code;
    const sign: u32 = (c & 0x80) << 24;
    const exp: u32 = (c >> 3) & 0x0F;
    const mant: u32 = c & 0x07;
    if (exp == 15 and mant == 7) return @bitCast(@as(u32, 0x7FC0_0000));
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        const mag: f32 = @as(f32, @floatFromInt(mant)) * (1.0 / 512.0);
        return @bitCast(@as(u32, @bitCast(mag)) | sign);
    }
    const bits: u32 = sign | ((exp + 120) << 23) | (mant << 20);
    return @bitCast(bits);
}

fn readF32Le(p: [*]const u8, off: usize) f32 {
    const b0: u32 = p[off];
    const b1: u32 = p[off + 1];
    const b2: u32 = p[off + 2];
    const b3: u32 = p[off + 3];
    return @bitCast(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

fn readBf16Le(p: [*]const u8, off: usize) f32 {
    const b0: u32 = p[off];
    const b1: u32 = p[off + 1];
    return @bitCast((b0 | (b1 << 8)) << 16);
}

fn simdSum32Xor(lanes: [32]f32) f32 {
    var cur = lanes;
    var off: usize = 16;
    while (off > 0) : (off >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |i| next[i] = cur[i] + cur[i ^ off];
        cur = next;
    }
    return cur[0];
}

fn swigluBf16(gsum: f32, usum: f32, nf: *u32) u16 {
    if (!std.math.isFinite(gsum) or !std.math.isFinite(usum)) {
        nf.* = 1;
        return bf16FromF32(0.0);
    }
    const gv = f32FromBf16(bf16FromF32(gsum));
    const uv = f32FromBf16(bf16FromF32(usum));
    const silu = f32FromBf16(bf16FromF32(gv / (1.0 + @exp(-gv))));
    const prod = silu * uv;
    if (!std.math.isFinite(prod)) nf.* = 1;
    return bf16FromF32(prod);
}

pub const SimPlanBuffers = struct {
    expert_offsets: []u32,
    bucket_tokens: []u32,
    bucket_pairs: []u32,
    bucket_weights: []f32,
    tiles: []km.DeviceTile,
    active_experts: []u32,
    plan_counts: [2]u32,
    status: u32,

    pub fn alloc(a: std.mem.Allocator, num_tokens: usize, top_k: usize, num_experts: usize) !SimPlanBuffers {
        const total_pairs = num_tokens * top_k;
        const max_tiles = try plan_mod.maxDispatchTiles(num_tokens, top_k, num_experts);
        const expert_offsets = try a.alloc(u32, num_experts + 1);
        errdefer a.free(expert_offsets);
        const bucket_tokens = try a.alloc(u32, total_pairs);
        errdefer a.free(bucket_tokens);
        const bucket_pairs = try a.alloc(u32, total_pairs);
        errdefer a.free(bucket_pairs);
        const bucket_weights = try a.alloc(f32, total_pairs);
        errdefer a.free(bucket_weights);
        const tiles = try a.alloc(km.DeviceTile, max_tiles);
        errdefer a.free(tiles);
        const active_experts = try a.alloc(u32, @min(num_experts, total_pairs));
        errdefer a.free(active_experts);
        return .{
            .expert_offsets = expert_offsets,
            .bucket_tokens = bucket_tokens,
            .bucket_pairs = bucket_pairs,
            .bucket_weights = bucket_weights,
            .tiles = tiles,
            .active_experts = active_experts,
            .plan_counts = .{ 0, 0 },
            .status = 0,
        };
    }

    pub fn deinit(self: *SimPlanBuffers, a: std.mem.Allocator) void {
        a.free(self.active_experts);
        a.free(self.tiles);
        a.free(self.bucket_weights);
        a.free(self.bucket_pairs);
        a.free(self.bucket_tokens);
        a.free(self.expert_offsets);
        self.* = undefined;
    }
};

/// Exact host mirror of `q4_sf_plan`.
pub fn simPlan(picks: []const u32, weights: []const f32, args: km.PlanArgs, out: *SimPlanBuffers) void {
    out.status = 0;
    out.plan_counts = .{ 0, 0 };
    if (args.num_tokens == 0 or args.top_k == 0 or args.num_experts == 0 or
        args.top_k > args.num_experts or args.top_k > km.max_top_k or args.tile_pairs == 0)
    {
        out.status |= km.fault_bad_shape;
        return;
    }
    @memset(out.expert_offsets[0 .. args.num_experts + 1], 0);
    for (0..args.num_tokens) |tok| {
        const row_base = tok * args.top_k;
        for (0..args.top_k) |s| {
            const eid = picks[row_base + s];
            if (eid >= args.num_experts) {
                out.status |= km.fault_expert_oob;
                return;
            }
            if (!std.math.isFinite(weights[row_base + s])) {
                out.status |= km.fault_nonfinite;
                return;
            }
            for (0..s) |prev| {
                if (picks[row_base + prev] == eid) {
                    out.status |= km.fault_dup_expert;
                    return;
                }
            }
            out.expert_offsets[eid + 1] += 1;
        }
    }
    var running: u32 = 0;
    var active_n: u32 = 0;
    var tile_n: u32 = 0;
    for (0..args.num_experts) |e| {
        const c = out.expert_offsets[e + 1];
        out.expert_offsets[e] = running;
        running += c;
        if (c > 0) {
            out.active_experts[active_n] = @intCast(e);
            active_n += 1;
            var local_off: u32 = 0;
            var et: u32 = 0;
            while (local_off < c) {
                const take = @min(args.tile_pairs, c - local_off);
                if (tile_n >= args.max_tiles) {
                    out.status |= km.fault_plan_overflow;
                    return;
                }
                out.tiles[tile_n] = .{
                    .expert_id = @intCast(e),
                    .bucket_begin = out.expert_offsets[e] + local_off,
                    .pair_count = take,
                    .tile_index_in_expert = et,
                };
                tile_n += 1;
                et += 1;
                local_off += take;
            }
        }
    }
    out.expert_offsets[args.num_experts] = running;
    for (0..args.num_tokens) |tok| {
        const base_pair: u32 = @intCast(tok * args.top_k);
        for (0..args.top_k) |s| {
            const pair_idx = base_pair + @as(u32, @intCast(s));
            const eid = picks[pair_idx];
            const dst = out.expert_offsets[eid];
            out.expert_offsets[eid] = dst + 1;
            out.bucket_tokens[dst] = @intCast(tok);
            out.bucket_pairs[dst] = pair_idx;
            out.bucket_weights[dst] = weights[pair_idx];
        }
    }
    var e: usize = args.num_experts;
    while (e > 0) : (e -= 1) {
        out.expert_offsets[e] = out.expert_offsets[e - 1];
    }
    out.expert_offsets[0] = 0;
    out.plan_counts = .{ active_n, tile_n };
}

/// Exact host mirror of `q4_sf_nvfp4_gu_{decode,prefill}` and `q4_sf_fp8_gu_{decode,prefill}`.
pub fn simGateUp(
    format: oracle.QuantFormat,
    x: []const u16,
    experts: []const km.ExpertDesc,
    plan: *const SimPlanBuffers,
    act: []u16,
    args: km.ExpertArgs,
    status: *u32,
) void {
    const tile_n = @min(plan.plan_counts[1], args.max_tiles);
    const total_pairs: u64 = @as(u64, args.num_tokens) * args.top_k;
    for (0..tile_n) |tile_idx| {
        const t = plan.tiles[tile_idx];
        if (t.expert_id >= args.num_experts or t.pair_count == 0 or t.pair_count > 4 or
            @as(u64, t.bucket_begin) + t.pair_count > total_pairs)
        {
            status.* |= km.fault_bad_shape;
            continue;
        }
        const desc = experts[t.expert_id];
        const gw_base: [*]const u8 = @ptrFromInt(desc.gate_w);
        const gs_base: [*]const u8 = @ptrFromInt(desc.gate_s);
        const uw_base: [*]const u8 = @ptrFromInt(desc.up_w);
        const us_base: [*]const u8 = @ptrFromInt(desc.up_s);
        for (0..args.moe_inter) |col| {
            var ga_lanes: [4][32]f32 = @splat(@splat(0.0));
            var ua_lanes: [4][32]f32 = @splat(@splat(0.0));
            var nf: u32 = 0;
            switch (format) {
                .nvfp4_g16 => {
                    if (!std.math.isFinite(desc.gate_s2) or desc.gate_s2 <= 0.0 or !std.math.isFinite(desc.up_s2) or desc.up_s2 <= 0.0) nf = 1;
                    const packed_cols = args.hidden >> 1;
                    const scale_cols = args.hidden >> 4;
                    const gw = gw_base + col * packed_cols;
                    const gs = gs_base + col * scale_cols;
                    const uw = uw_base + col * packed_cols;
                    const us = us_base + col * scale_cols;
                    var base: usize = 0;
                    while (base < args.hidden) : (base += 32) {
                        for (0..32) |lane| {
                            const k = base + lane;
                            const bi = k >> 1;
                            const shift: u3 = @intCast((lane & 1) * 4);
                            const si = k >> 4;
                            const gsc = gs[si];
                            const usc = us[si];
                            if (!oracle.isE4m3Finite(gsc) or !oracle.isE4m3Finite(usc)) nf = 1;
                            const g_val = (simDecodeE2m1(@truncate((gw[bi] >> shift) & 0x0F)) * simDecodeE4m3(gsc)) * desc.gate_s2;
                            const u_val = (simDecodeE2m1(@truncate((uw[bi] >> shift) & 0x0F)) * simDecodeE4m3(usc)) * desc.up_s2;
                            if (!std.math.isFinite(g_val) or !std.math.isFinite(u_val)) nf = 1;
                            for (0..t.pair_count) |p| {
                                const tok = plan.bucket_tokens[t.bucket_begin + p];
                                const xv = f32FromBf16(x[tok * args.hidden + k]);
                                if (!std.math.isFinite(xv)) nf = 1;
                                ga_lanes[p][lane] = ga_lanes[p][lane] + (g_val * xv);
                                ua_lanes[p][lane] = ua_lanes[p][lane] + (u_val * xv);
                            }
                        }
                    }
                },
                .fp8_block128 => {
                    const gate_bf16 = (desc.scale_flags & km.scale_flag_gate_bf16) != 0;
                    const up_bf16 = (desc.scale_flags & km.scale_flag_up_bf16) != 0;
                    const gw = gw_base + col * args.hidden;
                    const uw = uw_base + col * args.hidden;
                    const block_cols = args.hidden >> 7;
                    const s_row = (col >> 7) * block_cols;
                    for (0..block_cols) |bc| {
                        const gbs = if (gate_bf16) readBf16Le(gs_base, (s_row + bc) * 2) else readF32Le(gs_base, (s_row + bc) * 4);
                        const ubs = if (up_bf16) readBf16Le(us_base, (s_row + bc) * 2) else readF32Le(us_base, (s_row + bc) * 4);
                        if (!std.math.isFinite(gbs) or !std.math.isFinite(ubs)) nf = 1;
                        const k0 = bc << 7;
                        var sub: usize = 0;
                        while (sub < 128) : (sub += 32) {
                            for (0..32) |lane| {
                                const k = k0 + sub + lane;
                                const gwc = gw[k];
                                const uwc = uw[k];
                                if (!oracle.isE4m3Finite(gwc) or !oracle.isE4m3Finite(uwc)) nf = 1;
                                const g_val = simDecodeE4m3(gwc) * gbs;
                                const u_val = simDecodeE4m3(uwc) * ubs;
                                if (!std.math.isFinite(g_val) or !std.math.isFinite(u_val)) nf = 1;
                                for (0..t.pair_count) |p| {
                                    const tok = plan.bucket_tokens[t.bucket_begin + p];
                                    const xv = f32FromBf16(x[tok * args.hidden + k]);
                                    if (!std.math.isFinite(xv)) nf = 1;
                                    ga_lanes[p][lane] = ga_lanes[p][lane] + (g_val * xv);
                                    ua_lanes[p][lane] = ua_lanes[p][lane] + (u_val * xv);
                                }
                            }
                        }
                    }
                },
            }
            for (0..t.pair_count) |p| {
                const pair_idx = plan.bucket_pairs[t.bucket_begin + p];
                const gsum = simdSum32Xor(ga_lanes[p]);
                const usum = simdSum32Xor(ua_lanes[p]);
                act[pair_idx * args.moe_inter + col] = swigluBf16(gsum, usum, &nf);
            }
            if (nf != 0) status.* |= km.fault_nonfinite;
        }
    }
}

/// Exact host mirror of `q4_sf_nvfp4_down_{decode,prefill}` and `q4_sf_fp8_down_{decode,prefill}`.
pub fn simDown(
    format: oracle.QuantFormat,
    act: []const u16,
    experts: []const km.ExpertDesc,
    plan: *const SimPlanBuffers,
    pair_out: []f32,
    args: km.ExpertArgs,
    status: *u32,
) void {
    const tile_n = @min(plan.plan_counts[1], args.max_tiles);
    const total_pairs: u64 = @as(u64, args.num_tokens) * args.top_k;
    for (0..tile_n) |tile_idx| {
        const t = plan.tiles[tile_idx];
        if (t.expert_id >= args.num_experts or t.pair_count == 0 or t.pair_count > 4 or
            @as(u64, t.bucket_begin) + t.pair_count > total_pairs)
        {
            status.* |= km.fault_bad_shape;
            continue;
        }
        const desc = experts[t.expert_id];
        const dw_base: [*]const u8 = @ptrFromInt(desc.down_w);
        const ds_base: [*]const u8 = @ptrFromInt(desc.down_s);
        for (0..args.hidden) |col| {
            var acc_lanes: [4][32]f32 = @splat(@splat(0.0));
            var nf: u32 = 0;
            switch (format) {
                .nvfp4_g16 => {
                    if (!std.math.isFinite(desc.down_s2) or desc.down_s2 <= 0.0) nf = 1;
                    const packed_cols = args.moe_inter >> 1;
                    const scale_cols = args.moe_inter >> 4;
                    const dw = dw_base + col * packed_cols;
                    const ds = ds_base + col * scale_cols;
                    var base: usize = 0;
                    while (base < args.moe_inter) : (base += 32) {
                        for (0..32) |lane| {
                            const k = base + lane;
                            const bi = k >> 1;
                            const shift: u3 = @intCast((lane & 1) * 4);
                            const si = k >> 4;
                            const dsc = ds[si];
                            if (!oracle.isE4m3Finite(dsc)) nf = 1;
                            const d_val = (simDecodeE2m1(@truncate((dw[bi] >> shift) & 0x0F)) * simDecodeE4m3(dsc)) * desc.down_s2;
                            if (!std.math.isFinite(d_val)) nf = 1;
                            for (0..t.pair_count) |p| {
                                const pair_idx = plan.bucket_pairs[t.bucket_begin + p];
                                const av = f32FromBf16(act[pair_idx * args.moe_inter + k]);
                                if (!std.math.isFinite(av)) nf = 1;
                                acc_lanes[p][lane] = acc_lanes[p][lane] + (d_val * av);
                            }
                        }
                    }
                },
                .fp8_block128 => {
                    const down_bf16 = (desc.scale_flags & km.scale_flag_down_bf16) != 0;
                    const dw = dw_base + col * args.moe_inter;
                    const block_cols = args.moe_inter >> 7;
                    const s_row = (col >> 7) * block_cols;
                    for (0..block_cols) |bc| {
                        const dbs = if (down_bf16) readBf16Le(ds_base, (s_row + bc) * 2) else readF32Le(ds_base, (s_row + bc) * 4);
                        if (!std.math.isFinite(dbs)) nf = 1;
                        const k0 = bc << 7;
                        var sub: usize = 0;
                        while (sub < 128) : (sub += 32) {
                            for (0..32) |lane| {
                                const k = k0 + sub + lane;
                                const dwc = dw[k];
                                if (!oracle.isE4m3Finite(dwc)) nf = 1;
                                const d_val = simDecodeE4m3(dwc) * dbs;
                                if (!std.math.isFinite(d_val)) nf = 1;
                                for (0..t.pair_count) |p| {
                                    const pair_idx = plan.bucket_pairs[t.bucket_begin + p];
                                    const av = f32FromBf16(act[pair_idx * args.moe_inter + k]);
                                    if (!std.math.isFinite(av)) nf = 1;
                                    acc_lanes[p][lane] = acc_lanes[p][lane] + (d_val * av);
                                }
                            }
                        }
                    }
                },
            }
            for (0..t.pair_count) |p| {
                const pair_idx = plan.bucket_pairs[t.bucket_begin + p];
                const sum = simdSum32Xor(acc_lanes[p]);
                if (!std.math.isFinite(sum)) nf = 1;
                pair_out[pair_idx * args.hidden + col] = sum;
            }
            if (nf != 0) status.* |= km.fault_nonfinite;
        }
    }
}

/// Exact host mirror of `q4_sf_combine`.
pub fn simCombine(
    pair_out: []const f32,
    picks: []const u32,
    weights: []const f32,
    shared_out: []const u16,
    shared_scales: []const f32,
    out: []u16,
    args: km.CombineArgs,
    status: *u32,
) void {
    if (args.top_k == 0 or args.top_k > km.max_top_k) {
        status.* |= km.fault_bad_shape;
        return;
    }
    for (0..args.num_tokens) |tok| {
        const base = tok * args.top_k;
        var eids: [km.max_top_k]u32 = undefined;
        var p_idx: [km.max_top_k]usize = undefined;
        var wts: [km.max_top_k]f32 = undefined;
        var oob = false;
        for (0..args.top_k) |s| {
            const eid = picks[base + s];
            if (eid >= args.num_experts) {
                status.* |= km.fault_expert_oob;
                oob = true;
                break;
            }
            var pos = s;
            while (pos > 0 and eids[pos - 1] > eid) : (pos -= 1) {
                eids[pos] = eids[pos - 1];
                p_idx[pos] = p_idx[pos - 1];
                wts[pos] = wts[pos - 1];
            }
            eids[pos] = eid;
            p_idx[pos] = base + s;
            wts[pos] = weights[base + s];
        }
        if (oob) continue;
        for (0..args.hidden) |col| {
            var acc: f32 = 0.0;
            var nf: u32 = 0;
            for (0..args.top_k) |s| {
                const v = pair_out[p_idx[s] * args.hidden + col];
                const w = wts[s];
                if (!std.math.isFinite(v) or !std.math.isFinite(w)) nf = 1;
                acc = acc + (w * v);
            }
            if (args.has_shared != 0) {
                const sv = f32FromBf16(shared_out[tok * args.hidden + col]);
                const sc = shared_scales[tok];
                if (!std.math.isFinite(sv) or !std.math.isFinite(sc)) nf = 1;
                acc = acc + (sc * sv);
            }
            if (!std.math.isFinite(acc)) nf = 1;
            out[tok * args.hidden + col] = bf16FromF32(acc);
            if (nf != 0) status.* |= km.fault_nonfinite;
        }
    }
}
