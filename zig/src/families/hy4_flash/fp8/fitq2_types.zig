//! CUDA device structs, kernel module handles, and scratch arena for Hy4-flash FITQ 2.0 experts.
const std = @import("std");
const cuda = @import("cuda");

const available = @import("kernel_options").with_kernels;

fn Blob(comptime name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(name).*;
    };
}

pub const hy4_fitq2_image: []const u8 = if (available) &Blob("fatbin_hy4_fitq2").bytes else &.{};

const DeviceBuffer = cuda.DeviceBuffer;

pub const max_local_experts: usize = 512;
pub const max_rot: u32 = 512;
pub const chunk_rows: usize = 256;

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// Device descriptor for one local FITQ 2.0 expert (matches hy4_fitq2::ExpertDesc, 104 bytes).
pub const ExpertDesc = extern struct {
    gate_w: u64 = 0,
    gate_s: u64 = 0,
    gate_os: u64 = 0,
    up_w: u64 = 0,
    up_s: u64 = 0,
    up_os: u64 = 0,
    down_w: u64 = 0,
    down_s: u64 = 0,
    down_os: u64 = 0,
    unit_g: f32 = 1.0,
    unit_u: f32 = 1.0,
    unit_d: f32 = 1.0,
    codes_g_u_d: u32 = 0,
    rot_log2: u32 = 0,
    pair_offset: u32 = 0,
    count: u32 = 0,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(ExpertDesc) != 104) @compileError("hy4_flash.fp8.fitq2.ExpertDesc must be 104 bytes");
}

pub const Kernels = struct {
    mod: cuda.Module,
    rot_in: cuda.Function,
    pack: cuda.Function,
    gu_c8: cuda.Function,
    gu_c7: cuda.Function,
    gu_any: cuda.Function,
    gu_epi: cuda.Function,
    dn_c8: cuda.Function,
    dn_c7: cuda.Function,
    dn_any: cuda.Function,
    dn_epi_f32: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, hy4_fitq2_image);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .rot_in = try mod.function("tf_hy4_fitq2_rot_in"),
            .pack = try mod.function("tf_hy4_fitq2_moe_pack"),
            .gu_c8 = try mod.function("tf_hy4_fitq2_moe_gu_c8"),
            .gu_c7 = try mod.function("tf_hy4_fitq2_moe_gu_c7"),
            .gu_any = try mod.function("tf_hy4_fitq2_moe_gu_any"),
            .gu_epi = try mod.function("tf_hy4_fitq2_moe_gu_epilogue"),
            .dn_c8 = try mod.function("tf_hy4_fitq2_moe_dn_c8"),
            .dn_c7 = try mod.function("tf_hy4_fitq2_moe_dn_c7"),
            .dn_any = try mod.function("tf_hy4_fitq2_moe_dn_any"),
            .dn_epi_f32 = try mod.function("tf_hy4_fitq2_moe_dn_epilogue_f32"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

/// Loaded FITQ 2.0 routed experts for one MoE layer on this rank (expert range [e_lo, e_lo + local_experts)).
pub const Layer = struct {
    experts_dev: u64 = 0,
    gu_sign_in: u64 = 0,
    dn_sign_in: u64 = 0,
    rot_in_gu: u32 = 1,
    rot_out_max_gu: u32 = 1,
    rot_in_dn: u32 = 1,
    rot_out_max_dn: u32 = 1,
    e_lo: u32 = 0,
    local_experts: u32 = 0,
    total_experts: u32 = 0,
    inter: u32 = 0,
    latent: u32 = 0,
    limit: f32 = 0,
    gu_pure_c8: bool = false,
    gu_pure_c7: bool = false,
    dn_pure_c8: bool = false,
    dn_pure_c7: bool = false,
};

/// Device scratch for chunked FITQ 2.0 routed MoE execution (up to `max_rows` rows per chunk).
pub const Scratch = struct {
    buf: DeviceBuffer,
    xrot: u64 = 0, // fp32 [max_rows][latent]
    part_gu: u64 = 0, // fp32 [max_pairs * 2][inter]
    act_rot: u64 = 0, // fp32 [max_pairs][inter]
    part_dn: u64 = 0, // fp32 [max_pairs][latent]
    jobs: u64 = 0, // ExpertDesc [max_active]
    pairs: u64 = 0, // uint2 [max_pairs]
    max_rows: usize = 0,
    max_pairs: usize = 0,
    max_active: usize = 0,

    pub fn layout(rows: usize, topk: usize, experts: usize, latent: usize, inter: usize) struct {
        cap_rows: usize,
        cap_pairs: usize,
        cap_active: usize,
        sizes: [6]usize,
        total: usize,
    } {
        const cap_rows: usize = @min(@max(rows, 1), chunk_rows);
        const cap_pairs: usize = cap_rows * topk;
        const cap_active: usize = @min(cap_pairs, @min(experts, max_local_experts));
        const sizes = [6]usize{
            cap_rows * latent * 4,
            cap_pairs * 2 * inter * 4,
            cap_pairs * inter * 4,
            cap_pairs * latent * 4,
            cap_active * @sizeOf(ExpertDesc),
            cap_pairs * 8,
        };
        var total: usize = 0;
        for (sizes) |sz| total = align256(total) + sz;
        return .{
            .cap_rows = cap_rows,
            .cap_pairs = cap_pairs,
            .cap_active = cap_active,
            .sizes = sizes,
            .total = total,
        };
    }

    pub fn init(d: *const cuda.Driver, rows: usize, topk: usize, experts: usize, latent: usize, inter: usize) !Scratch {
        const lay = layout(rows, topk, experts, latent, inter);
        const buf = try DeviceBuffer.alloc(d, @max(lay.total, 256));
        var at: u64 = buf.ptr;
        var offs: [6]u64 = undefined;
        for (lay.sizes, 0..) |sz, i| {
            at = std.mem.alignForward(u64, at, 256);
            offs[i] = at;
            at += sz;
        }
        return .{
            .buf = buf,
            .xrot = offs[0],
            .part_gu = offs[1],
            .act_rot = offs[2],
            .part_dn = offs[3],
            .jobs = offs[4],
            .pairs = offs[5],
            .max_rows = lay.cap_rows,
            .max_pairs = lay.cap_pairs,
            .max_active = lay.cap_active,
        };
    }

    pub fn deinit(s: *Scratch) void {
        s.buf.free();
        s.* = undefined;
    }
};
