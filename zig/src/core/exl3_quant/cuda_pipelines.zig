//! CUDA fatbin module loading and L1-tiled half4 codebook LUT builder for EXL3 quantization.
const std = @import("std");
const cuda = @import("cuda");
const exl3_format = @import("exl3_format");

const EmbeddedImage = struct {
    pub const bytes align(16) = @embedFile("fatbin_exl3_quant").*;
};

/// Embedded CUDA fatbin bytes for the EXL3 quantizer kernels.
pub const fatbin_bytes: []const u8 = &EmbeddedImage.bytes;

/// Loaded CUDA functions for FWHT, exact/SRAM/fast/beam Viterbi, blocked LDLQ, and SGEMM fallback.
pub const Pipelines = struct {
    module: cuda.Module,
    fwht_rows: cuda.Function,
    fwht_cols: cuda.Function,
    viterbi_tiles: cuda.Function,
    viterbi_tiles_f32: cuda.Function,
    viterbi_sram: [5]cuda.Function,
    viterbi_fast: cuda.Function,
    viterbi_beam: [7]cuda.Function,
    viterbi_fast_ge4: cuda.Function,
    viterbi_fast_k4_256: cuda.Function,
    viterbi_fast_k4_512: cuda.Function,
    viterbi_fast_k4_1024: cuda.Function,
    viterbi_fast_k5_256: cuda.Function,
    viterbi_fast_k5_512: cuda.Function,
    ldlq_update: cuda.Function,
    ldlq_update_128: cuda.Function,
    sgemm_nn: cuda.Function,

    pub fn init(driver: *const cuda.Driver) !Pipelines {
        if (fatbin_bytes.len == 0) return error.Exl3QuantNoCudaImage;
        var module = try cuda.Module.load(driver, fatbin_bytes);
        errdefer module.unload();

        const sram_names = [_][:0]const u8{
            "tf_exl3q_viterbi_sram_k4", "tf_exl3q_viterbi_sram_k5", "tf_exl3q_viterbi_sram_k6",
            "tf_exl3q_viterbi_sram_k7", "tf_exl3q_viterbi_sram_k8",
        };
        var viterbi_sram: [5]cuda.Function = undefined;
        for (sram_names, 0..) |nm, i| viterbi_sram[i] = try module.function(nm);

        const beam_names = [_][:0]const u8{
            "tf_exl3q_viterbi_beam_h4_256",  "tf_exl3q_viterbi_beam_h5_256", "tf_exl3q_viterbi_beam_h6_256",
            "tf_exl3q_viterbi_beam_h7_256",  "tf_exl3q_viterbi_beam_h8_256", "tf_exl3q_viterbi_beam_h9_256",
            "tf_exl3q_viterbi_beam_h10_256",
        };
        var viterbi_beam: [7]cuda.Function = undefined;
        for (beam_names, 0..) |nm, i| viterbi_beam[i] = try module.function(nm);

        return .{
            .module = module,
            .fwht_rows = try module.function("tf_exl3q_fwht_rows"),
            .fwht_cols = try module.function("tf_exl3q_fwht_cols"),
            .viterbi_tiles = try module.function("tf_exl3q_viterbi_tiles"),
            .viterbi_tiles_f32 = try module.function("tf_exl3q_viterbi_tiles_f32"),
            .viterbi_sram = viterbi_sram,
            .viterbi_fast = try module.function("tf_exl3q_viterbi_tiles_fast"),
            .viterbi_beam = viterbi_beam,
            .viterbi_fast_ge4 = try module.function("tf_exl3q_viterbi_tiles_fast_ge4"),
            .viterbi_fast_k4_256 = try module.function("tf_exl3q_viterbi_tiles_fast_k4_256"),
            .viterbi_fast_k4_512 = try module.function("tf_exl3q_viterbi_tiles_fast_k4_512"),
            .viterbi_fast_k4_1024 = try module.function("tf_exl3q_viterbi_tiles_fast_k4_1024"),
            .viterbi_fast_k5_256 = try module.function("tf_exl3q_viterbi_tiles_fast_k5_256"),
            .viterbi_fast_k5_512 = try module.function("tf_exl3q_viterbi_tiles_fast_k5_512"),
            .ldlq_update = try module.function("tf_exl3q_ldlq_update"),
            .ldlq_update_128 = try module.function("tf_exl3q_ldlq_update_128"),
            .sgemm_nn = try module.function("tf_exl3q_sgemm_nn"),
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.module.unload();
        self.* = undefined;
    }
};

/// Builds the 768 KiB L1-tiled half4 codebook LUT (xor-ordered for k=4 and linear-ordered for k>=5) on GPU.
pub fn buildFastLutBuffer(gpa: std.mem.Allocator, driver: *const cuda.Driver) !cuda.DeviceBuffer {
    const elems = 3 * 2 * 65536;
    const host = try gpa.alloc(f16, elems);
    defer gpa.free(host);
    const cbs = [_]exl3_format.Codebook{ .inst3, .mcg, .mul1 };
    for (cbs, 0..) |cb, cb_idx| {
        const xor_base = cb_idx * 131072;
        const lin_base = xor_base + 65536;
        for (0..4096) |s12| {
            const b8 = s12 >> 8;
            const local = s12 & 255;
            const r = s12 & 15;
            for (0..4) |j| {
                const off = ((b8 << 10) + (j << 8) + local) * 4;
                inline for (0..4) |lane_i| {
                    const c = 4 * j + lane_i;
                    const ux: u16 = @intCast(r ^ c);
                    const hl: u16 = @intCast(c);
                    host[xor_base + off + lane_i] = exl3_format.codebookValue(cb, (ux << 12) | @as(u16, @intCast(s12)));
                    host[lin_base + off + lane_i] = exl3_format.codebookValue(cb, (hl << 12) | @as(u16, @intCast(s12)));
                }
            }
        }
    }
    return cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(host));
}
