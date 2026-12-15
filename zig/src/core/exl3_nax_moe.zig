//! Metal 4 NAX direct-L1 bucketed EXL3 routed MoE pipelines (2.0..4.0 bpw; decode & prefill).
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const exl3 = @import("exl3_projection.zig");

pub const MoeKind = enum {
    mul1_4,
    mcg_4,
    mul1_5,
    mcg_5,
    mul1_6,
    mcg_6,
    mul1_7,
    mcg_7,
    mul1_8,
    mcg_8,

    pub fn from(cb: exl3.format.Codebook, halves: u16) ?MoeKind {
        return switch (cb) {
            .mul1 => switch (halves) {
                4 => .mul1_4,
                5 => .mul1_5,
                6 => .mul1_6,
                7 => .mul1_7,
                8 => .mul1_8,
                else => null,
            },
            .mcg => switch (halves) {
                4 => .mcg_4,
                5 => .mcg_5,
                6 => .mcg_6,
                7 => .mcg_7,
                8 => .mcg_8,
                else => null,
            },
            .inst3 => null,
        };
    }
};

pub const Mode = enum { m4, m8, p32 };

pub const KindPipes = struct {
    gu_m4: mtl.Pipeline,
    dn_m4: mtl.Pipeline,
    gu_m8: mtl.Pipeline,
    dn_m8: mtl.Pipeline,
    p32: mtl.Pipeline,
    p32_rot: mtl.Pipeline,

    pub fn deinit(self: *KindPipes) void {
        self.p32_rot.deinit();
        self.p32.deinit();
        self.dn_m8.deinit();
        self.gu_m8.deinit();
        self.dn_m4.deinit();
        self.gu_m4.deinit();
    }
};

pub const BucketArgs = extern struct {
    slots: u32,
    num_experts: u32,
    n_gu_tiles: u32,
    n_dn_tiles: u32,
    bmax: u32,
    bsh: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const MoeArgs = extern struct {
    slots: u32,
    k: u32,
    n: u32,
    num_experts: u32,
};

/// Maximum bucket entries for up to 512 experts and 4096 slots (single-pass).
pub const max_buckets: usize = 1024;
/// Maximum bucket entries for chunked prefill (up to 512 experts and 65536 slots, bmax=32).
pub const max_all_buckets: usize = 2560;
/// Buckets processed per indirect chunked prefill slice (256 * 32 = 8192 slots max).
pub const slice_buckets_step: u32 = 256;
/// Maximum slots processed per indirect chunked prefill slice.
pub const slice_cap_slots: u32 = slice_buckets_step * 32;

pub const RotInArgs = extern struct {
    cap_slots: u32,
    hidden: u32,
    num_experts: u32,
    pad0: u32 = 0,
};

pub const SwigluArgs = extern struct {
    cap_slots: u32,
    expert_width: u32,
    num_experts: u32,
    limit: f32,
};

pub const P32RotArgs = extern struct {
    slots: u32,
    k: u32,
    n: u32,
    num_experts: u32,
    scatter_out: u32,
    pad0: u32 = 0,
};

pub const SliceArgs = extern struct {
    slice_idx: u32,
    b_step: u32,
    cap_slots: u32,
    topk: u32,
    num_experts: u32,
    n_gu_tiles: u32,
    n_dn_tiles: u32,
    hidden: u32,
    expert_width: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const CombineArgs = extern struct {
    rows: u32,
    hidden: u32,
    topk: u32,
    num_experts: u32,
    has_shared: u32,
    pad0: u32 = 0,
};
/// Byte size of the bucket metadata tail: buckets[1024] + indirect[6] + bucket_pairs[slots].
pub fn planBytes(slots: usize) usize {
    const b_bytes = max_buckets * 16;
    const ind_bytes = 32; // gu_indirect[3] at +0, dn_indirect[3] at +16
    const pairs_bytes = ((slots * 4) + 15) & ~@as(usize, 15);
    return b_bytes + ind_bytes + pairs_bytes;
}

pub fn modeFor(rows: u32) Mode {
    if (rows > 64) return .p32;
    return if (rows <= 8) .m4 else .m8;
}

pub const Pipelines = struct {
    bucket: mtl.Pipeline,
    bucket_all: mtl.Pipeline,
    slice_prep: mtl.Pipeline,
    rot_in_gu: mtl.Pipeline,
    swiglu_prerot_bf: mtl.Pipeline,
    eout_combine: mtl.Pipeline,
    eout_combine_hcpost: mtl.Pipeline,
    kinds: [std.enums.values(MoeKind).len]KindPipes,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, ks.core_exl3_nax_moe, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const bucket = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_moe_bucket", false);
        errdefer bucket.deinit();
        const bucket_all = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_moe_bucket_all", false);
        errdefer bucket_all.deinit();
        const slice_prep = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_moe_slice_prep", false);
        errdefer slice_prep.deinit();
        const rot_in_gu = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_moe_rot_in_gu", false);
        errdefer rot_in_gu.deinit();
        const swiglu_prerot_bf = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_moe_swiglu_prerot_bf", false);
        errdefer swiglu_prerot_bf.deinit();
        const eout_combine = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_moe_eout_combine", false);
        errdefer eout_combine.deinit();
        const eout_combine_hcpost = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_moe_eout_combine_hcpost", false);
        errdefer eout_combine_hcpost.deinit();

        const all = std.enums.values(MoeKind);
        var kinds: [all.len]KindPipes = undefined;
        var built: usize = 0;
        errdefer for (kinds[0..built]) |*kp| kp.deinit();

        inline for (all, 0..) |k, i| {
            var b0: [64]u8 = undefined;
            var b1: [64]u8 = undefined;
            var b2: [64]u8 = undefined;
            var b3: [64]u8 = undefined;
            var b4: [64]u8 = undefined;
            var b5: [64]u8 = undefined;
            const gu4 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b0, "tf_exl3_nax_moe_{s}_gu_m4", .{@tagName(k)}, 0), false);
            errdefer gu4.deinit();
            const dn4 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b1, "tf_exl3_nax_moe_{s}_dn_m4", .{@tagName(k)}, 0), false);
            errdefer dn4.deinit();
            const gu8 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b2, "tf_exl3_nax_moe_{s}_gu_m8", .{@tagName(k)}, 0), false);
            errdefer gu8.deinit();
            const dn8 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b3, "tf_exl3_nax_moe_{s}_dn_m8", .{@tagName(k)}, 0), false);
            errdefer dn8.deinit();
            const p32 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b4, "tf_exl3_nax_moe_{s}_p32", .{@tagName(k)}, 0), false);
            errdefer p32.deinit();
            const p32_rot = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b5, "tf_exl3_nax_moe_{s}_p32_rot", .{@tagName(k)}, 0), false);
            kinds[i] = .{ .gu_m4 = gu4, .dn_m4 = dn4, .gu_m8 = gu8, .dn_m8 = dn8, .p32 = p32, .p32_rot = p32_rot };
            built += 1;
        }
        return .{
            .bucket = bucket,
            .bucket_all = bucket_all,
            .slice_prep = slice_prep,
            .rot_in_gu = rot_in_gu,
            .swiglu_prerot_bf = swiglu_prerot_bf,
            .eout_combine = eout_combine,
            .eout_combine_hcpost = eout_combine_hcpost,
            .kinds = kinds,
        };
    }

    pub fn deinit(self: *Pipelines) void {
        for (&self.kinds) |*kp| kp.deinit();
        self.eout_combine_hcpost.deinit();
        self.eout_combine.deinit();
        self.swiglu_prerot_bf.deinit();
        self.rot_in_gu.deinit();
        self.slice_prep.deinit();
        self.bucket_all.deinit();
        self.bucket.deinit();
    }

    /// Buckets `picks[slots]` into <=bmax buckets and populates `gu_ind` (+0) and `dn_ind` (+16); caller adds barrier.
    pub fn encodeBucketNoBarrier(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        picks: exl3.View,
        plan: exl3.View,
        slots: u32,
        num_experts: u32,
        expert_width: u32,
        hidden: u32,
        mode: Mode,
    ) void {
        const ind_off = plan.offset + max_buckets * 16;
        const pairs_off = ind_off + 32;
        const args = BucketArgs{
            .slots = slots,
            .num_experts = num_experts,
            .n_gu_tiles = expert_width / 32,
            .n_dn_tiles = hidden / 32,
            .bmax = switch (mode) {
                .m4 => 4,
                .m8 => 8,
                .p32 => 32,
            },
            .bsh = switch (mode) {
                .m4 => 2,
                .m8 => 3,
                .p32 => 5,
            },
        };
        e.setPipeline(self.bucket);
        e.setBuffer(picks.buffer, picks.offset, 0);
        e.setBuffer(plan.buffer, plan.offset, 1);
        e.setBuffer(plan.buffer, pairs_off, 2);
        e.setBuffer(plan.buffer, ind_off, 3);
        e.setBuffer(plan.buffer, ind_off + 16, 4);
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Indirect NAX matmul without a trailing barrier (caller batches concurrent dispatches).
    pub fn encodeMatmulNoBarrier(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        kind: MoeKind,
        x_rot: exl3.View,
        desc: exl3.View,
        plan: exl3.View,
        sums: exl3.View,
        slots: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        mode: Mode,
        is_gateup: bool,
    ) void {
        const ind_off = plan.offset + max_buckets * 16 + (if (is_gateup) @as(usize, 0) else 16);
        const pairs_off = plan.offset + max_buckets * 16 + 32;
        const kp = &self.kinds[@backingInt(kind)];
        const pipe = switch (mode) {
            .m4 => if (is_gateup) kp.gu_m4 else kp.dn_m4,
            .m8 => if (is_gateup) kp.gu_m8 else kp.dn_m8,
            .p32 => kp.p32,
        };
        const thr: usize = if (mode == .p32 or !is_gateup) 128 else 256;
        const args = MoeArgs{ .slots = slots, .k = k, .n = n, .num_experts = num_experts };
        e.setPipeline(pipe);
        e.setBuffer(x_rot.buffer, x_rot.offset, 0);
        e.setBuffer(desc.buffer, desc.offset, 1);
        e.setBuffer(plan.buffer, plan.offset, 2);
        e.setBuffer(plan.buffer, pairs_off, 3);
        e.setBuffer(sums.buffer, sums.offset, 4);
        e.setValue(args, 5);
        e.dispatchIndirect(plan.buffer, ind_off, mtl.Size.of(thr, 1, 1));
    }

    /// Indirect NAX matmul for gate+up (`is_gateup=true`, SK=8/256 thr) or down (`is_gateup=false`, SK=4/128 thr).
    pub fn encodeMatmul(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        kind: MoeKind,
        x_rot: exl3.View,
        desc: exl3.View,
        plan: exl3.View,
        sums: exl3.View,
        slots: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        mode: Mode,
        is_gateup: bool,
    ) void {
        self.encodeMatmulNoBarrier(e, kind, x_rot, desc, plan, sums, slots, k, n, num_experts, mode, is_gateup);
        e.barrier();
    }

    /// Buckets all `slots` (`<=32768`) by expert with bmax=32 for chunked 4K prefill.
    pub fn encodeBucketAll(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        picks: exl3.View,
        all_buckets: exl3.View,
        all_pairs: exl3.View,
        total_buckets: exl3.View,
        slots: u32,
        num_experts: u32,
    ) void {
        const args = BucketArgs{ .slots = slots, .num_experts = num_experts, .n_gu_tiles = 0, .n_dn_tiles = 0, .bmax = 32, .bsh = 5 };
        e.setPipeline(self.bucket_all);
        e.setBuffer(picks.buffer, picks.offset, 0);
        e.setBuffer(all_buckets.buffer, all_buckets.offset, 1);
        e.setBuffer(all_pairs.buffer, all_pairs.offset, 2);
        e.setBuffer(total_buckets.buffer, total_buckets.offset, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
    }

    /// Prepares slice `args.slice_idx` (<=128 buckets) + 4 indirect dispatch args; emits barrier.
    pub fn encodeSlicePrep(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        all_buckets: exl3.View,
        all_pairs: exl3.View,
        total_buckets: exl3.View,
        all_wts: exl3.View,
        slice_buckets: exl3.View,
        local_pairs: exl3.View,
        slice_picks: exl3.View,
        slice_wts: exl3.View,
        slice_rows: exl3.View,
        ind: exl3.View,
        args: SliceArgs,
    ) void {
        e.setPipeline(self.slice_prep);
        e.setBuffer(all_buckets.buffer, all_buckets.offset, 0);
        e.setBuffer(all_pairs.buffer, all_pairs.offset, 1);
        e.setBuffer(total_buckets.buffer, total_buckets.offset, 2);
        e.setBuffer(all_wts.buffer, all_wts.offset, 3);
        e.setBuffer(slice_buckets.buffer, slice_buckets.offset, 4);
        e.setBuffer(local_pairs.buffer, local_pairs.offset, 5);
        e.setBuffer(slice_picks.buffer, slice_picks.offset, 6);
        e.setBuffer(slice_wts.buffer, slice_wts.offset, 7);
        e.setBuffer(slice_rows.buffer, slice_rows.offset, 8);
        e.setBuffer(ind.buffer, ind.offset, 9);
        e.setValue(args, 10);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
    }

    /// Indirect fused gate+up rotate_in (reads each input row once); emits barrier.
    pub fn encodeRotInGu(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: exl3.View,
        gate_desc: exl3.View,
        slice_rows: exl3.View,
        slice_picks: exl3.View,
        x_rot_gate: exl3.View,
        x_rot_up: exl3.View,
        ind: exl3.View,
        args: RotInArgs,
    ) void {
        e.setPipeline(self.rot_in_gu);
        e.setBuffer(x.buffer, x.offset, 0);
        e.setBuffer(gate_desc.buffer, gate_desc.offset, 1);
        e.setBuffer(slice_rows.buffer, slice_rows.offset, 2);
        e.setBuffer(slice_picks.buffer, slice_picks.offset, 3);
        e.setBuffer(x_rot_gate.buffer, x_rot_gate.offset, 4);
        e.setBuffer(x_rot_up.buffer, x_rot_up.offset, 5);
        e.setValue(args, 6);
        e.dispatchIndirect(ind.buffer, ind.offset, mtl.Size.of(128, 1, 1));
        e.barrier();
    }

    /// Indirect SwiGLU + weight + act_quant + down rotate_in from rotated BF16 gate/up; emits barrier.
    pub fn encodeSwigluPrerotBf(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        gate_out: exl3.View,
        up_out: exl3.View,
        slice_wts: exl3.View,
        slice_picks: exl3.View,
        down_desc: exl3.View,
        x_rot_down: exl3.View,
        ind: exl3.View,
        args: SwigluArgs,
    ) void {
        e.setPipeline(self.swiglu_prerot_bf);
        e.setBuffer(gate_out.buffer, gate_out.offset, 0);
        e.setBuffer(up_out.buffer, up_out.offset, 1);
        e.setBuffer(slice_wts.buffer, slice_wts.offset, 2);
        e.setBuffer(slice_picks.buffer, slice_picks.offset, 3);
        e.setBuffer(down_desc.buffer, down_desc.offset, 4);
        e.setBuffer(x_rot_down.buffer, x_rot_down.offset, 5);
        e.setValue(args, 6);
        e.dispatchIndirect(ind.buffer, ind.offset, mtl.Size.of(128, 1, 1));
        e.barrier();
    }

    /// Indirect BN=128 SK=1 p32_rot matmul with fused Hadamard128*sv+bias -> BF16; emits barrier.
    pub fn encodeP32RotSlice(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        kind: MoeKind,
        x_rot: exl3.View,
        desc: exl3.View,
        slice_buckets: exl3.View,
        local_pairs: exl3.View,
        y_out: exl3.View,
        ind: exl3.View,
        args: P32RotArgs,
    ) void {
        const kp = &self.kinds[@backingInt(kind)];
        e.setPipeline(kp.p32_rot);
        e.setBuffer(x_rot.buffer, x_rot.offset, 0);
        e.setBuffer(desc.buffer, desc.offset, 1);
        e.setBuffer(slice_buckets.buffer, slice_buckets.offset, 2);
        e.setBuffer(local_pairs.buffer, local_pairs.offset, 3);
        e.setBuffer(y_out.buffer, y_out.offset, 4);
        e.setValue(args, 5);
        e.dispatchIndirect(ind.buffer, ind.offset, mtl.Size.of(128, 1, 1));
        e.barrier();
    }

    /// Combines per-pair bf16 `eout` (sorted by expert id) + optional `shared_down` -> `mout`.
    pub fn encodeEoutCombine(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        eout: exl3.View,
        shared_down: exl3.View,
        picks: exl3.View,
        mout: exl3.View,
        args: CombineArgs,
    ) void {
        e.setPipeline(self.eout_combine);
        e.setBuffer(eout.buffer, eout.offset, 0);
        e.setBuffer(shared_down.buffer, shared_down.offset, 1);
        e.setBuffer(picks.buffer, picks.offset, 2);
        e.setBuffer(mout.buffer, mout.offset, 3);
        e.setValue(args, 4);
        const width: usize = (args.hidden / 128 + 3) / 4;
        e.dispatchGroups(mtl.Size.of(width, args.rows, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
    }

    /// Combines per-pair bf16 `eout` + optional `shared_down` + fused 4-stream `hc_post` -> `y_out`.
    pub fn encodeEoutCombineHcpost(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        eout: exl3.View,
        shared_down: exl3.View,
        picks: exl3.View,
        res: exl3.View,
        post: exl3.View,
        comb: exl3.View,
        y_out: exl3.View,
        args: CombineArgs,
    ) void {
        e.setPipeline(self.eout_combine_hcpost);
        e.setBuffer(eout.buffer, eout.offset, 0);
        e.setBuffer(shared_down.buffer, shared_down.offset, 1);
        e.setBuffer(picks.buffer, picks.offset, 2);
        e.setBuffer(res.buffer, res.offset, 3);
        e.setBuffer(post.buffer, post.offset, 4);
        e.setBuffer(comb.buffer, comb.offset, 5);
        e.setBuffer(y_out.buffer, y_out.offset, 6);
        e.setValue(args, 7);
        const width: usize = (args.hidden / 128 + 3) / 4;
        e.dispatchGroups(mtl.Size.of(width, args.rows, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
    }
};
