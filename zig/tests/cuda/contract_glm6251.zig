//! Lifetime and atomic registration of #6251's exact CUDA replacements and safe planted argument faults.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const attn = @import("contract_glm6251_attn.zig");
const mma = @import("contract_glm6251_mma.zig");
const g = core.contract.gates;

const entries = [_]attn.Entry{
    .{ .name = "cuda glm6251 chunks16 BF16 dense", .symbol = "tf_glm_chunks_16", .sparse = false },
    .{ .name = "cuda glm6251 chunks16 BF16 sparse", .symbol = "tf_glm_chunks_16" },
    .{ .name = "cuda glm6251 chunks32 BF16 dense", .symbol = "tf_glm_chunks_32", .hb = 32, .sparse = false },
    .{ .name = "cuda glm6251 chunks32 BF16 sparse", .symbol = "tf_glm_chunks_32", .hb = 32 },
    .{ .name = "cuda glm6251 chunks16 E4M3 dense", .symbol = "tf_glm_chunks_16_fp8", .fp8 = true, .sparse = false },
    .{ .name = "cuda glm6251 chunks16 E4M3 sparse", .symbol = "tf_glm_chunks_16_fp8", .fp8 = true },
    .{ .name = "cuda glm6251 chunks32 E4M3 dense", .symbol = "tf_glm_chunks_32_fp8", .hb = 32, .fp8 = true, .sparse = false },
    .{ .name = "cuda glm6251 chunks32 E4M3 sparse", .symbol = "tf_glm_chunks_32_fp8", .hb = 32, .fp8 = true },
    .{ .name = "cuda glm6251 fused16 BF16", .symbol = "tf_glm_chunks_16_fused", .fused = true },
    .{ .name = "cuda glm6251 fused32 BF16", .symbol = "tf_glm_chunks_32_fused", .hb = 32, .fused = true },
    .{ .name = "cuda glm6251 fused16 E4M3", .symbol = "tf_glm_chunks_16_fp8_fused", .fp8 = true, .fused = true },
    .{ .name = "cuda glm6251 fused32 E4M3", .symbol = "tf_glm_chunks_32_fp8_fused", .hb = 32, .fp8 = true, .fused = true },
    .{ .name = "cuda glm6251 chunks16 pages dense", .symbol = "tf_glm_chunks_16", .family = .pages, .sparse = false },
    .{ .name = "cuda glm6251 chunks16 pages sparse", .symbol = "tf_glm_chunks_16", .family = .pages },
    .{ .name = "cuda glm6251 chunks32 pages dense", .symbol = "tf_glm_chunks_32", .family = .pages, .hb = 32, .sparse = false },
    .{ .name = "cuda glm6251 chunks32 pages sparse", .symbol = "tf_glm_chunks_32", .family = .pages, .hb = 32 },
    .{ .name = "cuda glm6251 MLA RW64 dense", .symbol = "tf_mla_chunks_r16", .family = .mla, .sparse = false },
    .{ .name = "cuda glm6251 MLA RW64 sparse", .symbol = "tf_mla_chunks_r16", .family = .mla },
    .{ .name = "cuda glm6251 MLA RW64 split", .symbol = "tf_mla_chunks_split_r16", .family = .split, .sparse = false },
    .{ .name = "cuda glm6251 Hy4 RW64 sparse", .symbol = "tf_hy4_attend_chunks", .family = .hy4 },
    .{ .name = "cuda glm6251 ERNIE HCA sparse", .symbol = "tf_ernie55_hca_chunks", .family = .hca },
};

fn baseline(e: attn.Entry) [:0]const u8 {
    return switch (e.family) {
        .mla, .hy4 => "tf_ref_glm6251_chunks_r16",
        .split => "tf_ref_glm6251_chunks_split_r16",
        else => if (e.hb == 32)
            (if (e.fp8) "tf_ref_glm6251_chunks_32_fp8" else "tf_ref_glm6251_chunks_32")
        else
            (if (e.fp8) "tf_ref_glm6251_chunks_16_fp8" else "tf_ref_glm6251_chunks_16"),
    };
}

fn shared(e: attn.Entry) u32 {
    return switch (e.family) {
        .mla, .split, .hy4 => 93568,
        else => if (e.hb == 32) 101120 else 83328,
    };
}

pub const Group = struct {
    a: std.mem.Allocator,
    mods: [4]cuda.Module = undefined, // MLA, Hy4, HCA, then the frozen references (contract_glm6251)
    loaded: usize = 0,
    attention: std.ArrayList(*attn.Probe) = .empty,
    projections: std.ArrayList(*mma.Probe) = .empty,

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, s: cuda.Stream, glue: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        self.* = .{ .a = a };
        errdefer self.destroy();
        const mark = kernels.items.len;
        errdefer kernels.shrinkRetainingCapacity(mark);
        const frozen = try @import("contract_limits.zig").image("contract_glm6251");
        for ([_][]const u8{ cuda.kernels.mla, cuda.kernels.hy4_mla_attention, cuda.kernels.ernie5_5_hca_attn, frozen }) |image| {
            self.mods[self.loaded] = try cuda.Module.load(gpu.d, image);
            self.loaded += 1;
        }
        const refs = self.mods[3];
        const merge = try refs.function("tf_ref_glm6251_merge");
        inline for (entries) |e| {
            const mod = switch (e.family) {
                .mla, .split => self.mods[0],
                .hy4 => self.mods[1],
                .hca => self.mods[2],
                else => glue,
            };
            const f = try mod.function(e.symbol);
            const old = try refs.function(baseline(e));
            try f.allowDynamicShared(shared(e));
            try old.allowDynamicShared(shared(e));
            inline for (.{ false, true }) |wrong| {
                const p = try a.create(attn.Probe);
                errdefer a.destroy(p);
                p.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .f = f, .old = old, .merge = merge, .wrong_count = wrong };
                errdefer p.deinit();
                if (wrong) p.entry.name = comptime std.fmt.comptimePrint("control: {s} drops the last visible key", .{e.name});
                try core.contract.register(a, &self.attention, kernels, p, p.kernel());
            }
        }
        inline for (.{ mma.Kind.kn, mma.Kind.nk }) |kind| {
            const f = try glue.function(if (kind == .kn) "tf_glm_latent_mma_kn" else "tf_glm_latent_mma_nk");
            const old = try glue.function(if (kind == .kn) "tf_glm_absorb_q" else "tf_glm_expand_v");
            try f.allowDynamicShared(if (kind == .kn) 56832 else 61440);
            inline for (.{ false, true }) |wrong| {
                const p = try a.create(mma.Probe);
                errdefer a.destroy(p);
                const name = (if (wrong) "control: " else "cuda ") ++ "glm6251 latent_mma_" ++ @tagName(kind) ++
                    (if (wrong) " repeats row zero" else " exact SIMT replacement");
                p.* = .{ .rig = .{ .gpu = gpu, .s = s }, .kind = kind, .f = f, .old = old, .name = name, .wrong_stride = wrong };
                errdefer p.deinit();
                try core.contract.register(a, &self.projections, kernels, p, p.kernel());
            }
        }
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (self.attention.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        for (self.projections.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.attention.deinit(self.a);
        self.projections.deinit(self.a);
        for (self.mods[0..self.loaded]) |*mod| mod.unload();
        self.a.destroy(self);
    }
};
