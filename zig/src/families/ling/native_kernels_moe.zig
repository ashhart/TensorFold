//! MoE routing, BF16 MoE, and EXL3 NAX MoE dispatch helpers for Ling native kernels.
const mtl = @import("metal");
const nk = @import("native_kernels.zig");

const Kernels = nk.Kernels;
const Ref = nk.Ref;
const LingRouteArgs = nk.LingRouteArgs;
const Bf16MoeArgs = nk.Bf16MoeArgs;
const Exl3Args = nk.Exl3Args;
const NaxArgs = nk.NaxArgs;
const bind = nk.bind;

pub fn routeLing(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, bias: Ref, picks: Ref, weights: Ref, a: LingRouteArgs) void {
    e.setPipeline(k.ling_route);
    e.setBuffer(logits.buf, logits.off, 0);
    e.setBuffer(bias.buf, bias.off, 1);
    e.setValue(a, 2);
    e.setBuffer(picks.buf, picks.off, 3);
    e.setBuffer(weights.buf, weights.off, 4);
    e.dispatchGroups(mtl.Size.of(@intCast(a.rows), 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn bf16Moe(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, desc: Ref, picks: Ref, weights: Ref, act: Ref, shared: Ref, out: Ref, a: Bf16MoeArgs) void {
    const pairs = a.rows * a.top_k;
    e.setPipeline(k.bf16_moe_gu);
    bind(e, .{ x, desc, picks, act });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of((a.inter + 3) / 4, pairs, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    e.setPipeline(k.bf16_moe_down_combine);
    bind(e, .{ act, desc, picks, weights, shared, out });
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of((a.hidden + 3) / 4, a.rows, 1), mtl.Size.of(128, 1, 1));
}

pub const Exl3Scratch = struct {
    act: Ref,
    xrg: Ref,
    xru: Ref,
    sg: Ref,
    su: Ref,
    sd: Ref,
    buckets: Ref,
    bpairs: Ref,
    p2s: Ref,
    bcount: Ref,
};

pub fn exl3MoePrep(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    x: Ref,
    slab: mtl.Buffer,
    desc_g: Ref,
    desc_u: Ref,
    nax_cb: u8,
    picks: Ref,
    sc: Exl3Scratch,
    rows_n: u32,
    hidden: u32,
    inter: u32,
    num_experts: u32,
    top_k: u32,
    has_shared: bool,
    limit: f32,
) void {
    e.useResource(slab, mtl.ResourceUsage.read);
    const pairs = rows_n * top_k;
    const use_nax = k.nax != null and nax_cb != 0;
    const sorted = use_nax and rows_n >= 32;
    const fused = sorted and (@import("sys").environment.read(bool, "TF_LING_GU_FUSED", false) catch false) and k.nax.?.gu_fused != null;
    const flags: u32 = (@as(u32, @intFromBool(has_shared))) | (if (sorted) @as(u32, 2) else 0);
    const args = Exl3Args{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .flags = flags, .limit = limit };
    const nargs = NaxArgs{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .use_buckets = @intFromBool(rows_n > 1) };

    if (use_nax and rows_n > 1) {
        e.setPipeline(k.nax.?.bucket);
        bind(e, .{ picks, sc.buckets, sc.bpairs, sc.bcount, sc.p2s });
        e.setValue(nargs, 5);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        // When !sorted (rows <= 16), exl3_rot_gu_in does not read bucket_pairs -> run concurrently!
        if (sorted) e.barrier();
    }
    if (!fused) {
        e.setPipeline(k.exl3_rot_gu_in);
        bind(e, .{ x, desc_g, desc_u, picks, sc.xrg, sc.xru });
        e.setValue(args, 6);
        e.setBuffer(sc.bpairs.buf, sc.bpairs.off, 7);
        const rg_w: u32 = if (rows_n == 1) (hidden + 127) / 128 else (hidden + 511) / 512;
        e.dispatchGroups(mtl.Size.of(rg_w, pairs, 1), mtl.Size.of(if (rows_n == 1) 32 else 128, 1, 1));
        e.barrier();
    }
}

pub fn exl3MoeBody(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    x: Ref,
    desc_g: Ref,
    desc_u: Ref,
    desc_d: Ref,
    nax_cb: u8,
    picks: Ref,
    weights: Ref,
    shared: Ref,
    out: Ref,
    sc: Exl3Scratch,
    rows_n: u32,
    hidden: u32,
    inter: u32,
    num_experts: u32,
    top_k: u32,
    has_shared: bool,
    limit: f32,
) void {
    const pairs = rows_n * top_k;
    const use_nax = k.nax != null and nax_cb != 0;
    const sorted = use_nax and rows_n >= 32;
    const fused = sorted and (@import("sys").environment.read(bool, "TF_LING_GU_FUSED", false) catch false) and k.nax.?.gu_fused != null;
    const flags: u32 = (@as(u32, @intFromBool(has_shared))) | (if (sorted) @as(u32, 2) else 0);
    const args = Exl3Args{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .flags = flags, .limit = limit };
    const nargs = NaxArgs{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .use_buckets = @intFromBool(rows_n > 1) };

    // 3. Gate + Up EXL3 matmul (runs concurrently with any caller-launched shared_down before the barrier!)
    const use_p64 = rows_n >= 3072 or (rows_n >= 1024 and num_experts <= 256);
    if (use_nax) {
        const cbi: usize = @as(usize, nax_cb - 1);
        const mi: usize = if (rows_n == 1) 0 else if (rows_n <= 8) 1 else if (rows_n < 32) 2 else if (!use_p64) 3 else 4;
        if (fused) {
            e.setPipeline(k.nax.?.gu_fused.?[cbi][mi - 3]);
            bind(e, .{ x, desc_g, desc_u, sc.buckets, sc.bpairs, sc.bcount, sc.sg, sc.su });
            e.setValue(nargs, 8);
            const bmax: u32 = if (mi == 4) 64 else 32;
            e.dispatchGroups(mtl.Size.of((inter + 127) / 128, @min(pairs, num_experts + pairs / bmax), 2), mtl.Size.of(128, 1, 1));
        } else if (mi == 4 and k.nax.?.gu_p64_8sg[cbi] != null and (hidden & 31) == 0) {
            e.setPipeline(k.nax.?.gu_p64_8sg[cbi].?);
            bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sg, sc.su });
            e.setValue(nargs, 10);
            e.dispatchGroups(mtl.Size.of((inter + 255) / 256, @min(pairs, num_experts + pairs / 64), 2), mtl.Size.of(256, 1, 1));
        } else if (mi == 3 and k.nax.?.gu_p32_k64[cbi] != null and (hidden & 63) == 0) {
            e.setPipeline(k.nax.?.gu_p32_k64[cbi].?);
            bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sg, sc.su });
            e.setValue(nargs, 10);
            e.dispatchGroups(mtl.Size.of((inter + 255) / 256, @min(pairs, num_experts + pairs / 32), 2), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(k.nax.?.gu[cbi][mi]);
            bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sg, sc.su });
            e.setValue(nargs, 10);
            if (mi >= 3) {
                const bmax: u32 = if (mi == 4) 64 else 32;
                e.dispatchGroups(mtl.Size.of((inter + 127) / 128, @min(pairs, num_experts + pairs / bmax), 2), mtl.Size.of(128, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of(inter / 32, pairs, 2), mtl.Size.of(256, 1, 1));
            }
        }
    } else {
        e.setPipeline(k.exl3_gu_matmul);
        bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.sg, sc.su });
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(inter / 32, pairs, 2), mtl.Size.of(256, 1, 1));
    }
    e.barrier();

    // 4. Gate/Up rotate_out + clamped SwiGLU + Down rotate_in
    e.setPipeline(k.exl3_swiglu_rot_in);
    bind(e, .{ sc.sg, sc.su, desc_g, desc_u, desc_d, picks, sc.act });
    e.setValue(args, 7);
    e.setBuffer(sc.bpairs.buf, sc.bpairs.off, 8);
    const wg_w: u32 = if (rows_n == 1) (inter + 127) / 128 else (inter + 511) / 512;
    e.dispatchGroups(mtl.Size.of(wg_w, pairs, 1), mtl.Size.of(if (rows_n == 1) 32 else 128, 1, 1));
    e.barrier();

    // 5. Down EXL3 matmul
    if (use_nax) {
        const cbi: usize = @as(usize, nax_cb - 1);
        const mi: usize = if (rows_n == 1) 0 else if (rows_n <= 8) 1 else if (rows_n < 32) 2 else if (!use_p64) 3 else 4;
        if (mi == 4 and k.nax.?.dn_p64_8sg[cbi] != null and (inter & 31) == 0) {
            e.setPipeline(k.nax.?.dn_p64_8sg[cbi].?);
            bind(e, .{ sc.act, desc_d, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sd });
            e.setValue(nargs, 7);
            e.dispatchGroups(mtl.Size.of((hidden + 255) / 256, @min(pairs, num_experts + pairs / 64), 1), mtl.Size.of(256, 1, 1));
        } else if (mi == 3 and k.nax.?.dn_p32_k64[cbi] != null and (inter & 63) == 0) {
            e.setPipeline(k.nax.?.dn_p32_k64[cbi].?);
            bind(e, .{ sc.act, desc_d, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sd });
            e.setValue(nargs, 7);
            e.dispatchGroups(mtl.Size.of((hidden + 255) / 256, @min(pairs, num_experts + pairs / 32), 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(k.nax.?.down[cbi][mi]);
            bind(e, .{ sc.act, desc_d, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sd });
            e.setValue(nargs, 7);
            if (mi >= 3) {
                const bmax: u32 = if (mi == 4) 64 else 32;
                e.dispatchGroups(mtl.Size.of((hidden + 127) / 128, @min(pairs, num_experts + pairs / bmax), 1), mtl.Size.of(128, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of(hidden / 32, pairs, 1), mtl.Size.of(128, 1, 1));
            }
        }
    } else {
        e.setPipeline(k.exl3_down_matmul);
        bind(e, .{ sc.act, desc_d, picks, sc.sd });
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(hidden / 32, pairs, 1), mtl.Size.of(128, 1, 1));
    }
    e.barrier();

    // 6. Down rotate_out + FP32 weighted sum + ungated shared expert add
    e.setPipeline(k.exl3_rot_out_combine);
    bind(e, .{ sc.sd, desc_d, picks, weights, shared, out });
    e.setValue(args, 6);
    e.setBuffer(sc.p2s.buf, sc.p2s.off, 7);
    e.dispatchGroups(mtl.Size.of(hidden / 128, rows_n, 1), mtl.Size.of(256, 1, 1));
}

pub fn exl3Moe(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    x: Ref,
    slab: mtl.Buffer,
    desc_g: Ref,
    desc_u: Ref,
    desc_d: Ref,
    nax_cb: u8,
    picks: Ref,
    weights: Ref,
    shared: Ref,
    out: Ref,
    sc: Exl3Scratch,
    rows_n: u32,
    hidden: u32,
    inter: u32,
    num_experts: u32,
    top_k: u32,
    has_shared: bool,
    limit: f32,
) void {
    k.exl3MoePrep(e, x, slab, desc_g, desc_u, nax_cb, picks, sc, rows_n, hidden, inter, num_experts, top_k, has_shared, limit);
    k.exl3MoeBody(e, x, desc_g, desc_u, desc_d, nax_cb, picks, weights, shared, out, sc, rows_n, hidden, inter, num_experts, top_k, has_shared, limit);
}
