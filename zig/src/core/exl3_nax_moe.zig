//! Metal 4 NAX direct-L1 bucketed EXL3 routed MoE pipelines (2.5, 3.0, 3.5, 4.0 bpw; decode & prefill).
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const exl3 = @import("exl3_projection.zig");

pub const MoeKind = enum {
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
                5 => .mul1_5,
                6 => .mul1_6,
                7 => .mul1_7,
                8 => .mul1_8,
                else => null,
            },
            .mcg => switch (halves) {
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

    pub fn deinit(self: *KindPipes) void {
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

/// Maximum bucket entries for up to 512 experts and 4096 slots.
pub const max_buckets: usize = 1024;
/// Byte size of the bucket metadata tail: buckets[1024] + indirect[6] + bucket_pairs[slots].
pub fn planBytes(slots: usize) usize {
    const b_bytes = max_buckets * 16;
    const ind_bytes = 32; // gu_indirect[3] at +0, dn_indirect[3] at +16
    const pairs_bytes = ((slots * 4) + 15) & ~@as(usize, 15);
    return b_bytes + ind_bytes + pairs_bytes;
}

pub fn modeFor(rows: u32) Mode {
    if (rows > 16) return .p32;
    return if (rows <= 8) .m4 else .m8;
}

pub const Pipelines = struct {
    bucket: mtl.Pipeline,
    kinds: [std.enums.values(MoeKind).len]KindPipes,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, ks.core_exl3_nax_moe, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const bucket = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_moe_bucket", false);
        errdefer bucket.deinit();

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
            const gu4 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b0, "tf_exl3_nax_moe_{s}_gu_m4", .{@tagName(k)}, 0), false);
            errdefer gu4.deinit();
            const dn4 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b1, "tf_exl3_nax_moe_{s}_dn_m4", .{@tagName(k)}, 0), false);
            errdefer dn4.deinit();
            const gu8 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b2, "tf_exl3_nax_moe_{s}_gu_m8", .{@tagName(k)}, 0), false);
            errdefer gu8.deinit();
            const dn8 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b3, "tf_exl3_nax_moe_{s}_dn_m8", .{@tagName(k)}, 0), false);
            errdefer dn8.deinit();
            const p32 = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&b4, "tf_exl3_nax_moe_{s}_p32", .{@tagName(k)}, 0), false);
            kinds[i] = .{ .gu_m4 = gu4, .dn_m4 = dn4, .gu_m8 = gu8, .dn_m8 = dn8, .p32 = p32 };
            built += 1;
        }
        return .{ .bucket = bucket, .kinds = kinds };
    }

    pub fn deinit(self: *Pipelines) void {
        for (&self.kinds) |*kp| kp.deinit();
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
};
