//! Metal shader pipeline compilation and L1-tiled half4 codebook LUT builder for EXL3 quantization.
const mtl = @import("metal");
const sources = @import("kernel_sources");
const exl3_format = @import("exl3_format");

/// Compiled Metal compute pipelines for FWHT, exact/fast-SRAM Viterbi, blocked LDLQ, and refit GEMM.
pub const Pipelines = struct {
    fwht_rows: mtl.Pipeline,
    fwht_cols: mtl.Pipeline,
    viterbi_tiles: mtl.Pipeline,
    viterbi_tiles_f32: mtl.Pipeline,
    viterbi_sram_k3_512: mtl.Pipeline,
    viterbi_sram_k3_1024: mtl.Pipeline,
    viterbi_sram_k4_256: mtl.Pipeline,
    viterbi_sram_k4_512: mtl.Pipeline,
    viterbi_sram_k4_1024: mtl.Pipeline,
    viterbi_sram_k5_256: mtl.Pipeline,
    viterbi_sram_k5_512: mtl.Pipeline,
    viterbi_sram_ge6: [3]mtl.Pipeline,
    viterbi_fast: mtl.Pipeline,
    viterbi_beam: [7]mtl.Pipeline,
    viterbi_fast_ge4: mtl.Pipeline,
    viterbi_fast_k4_256: mtl.Pipeline,
    viterbi_fast_k4_512: mtl.Pipeline,
    viterbi_fast_k4_1024: mtl.Pipeline,
    viterbi_fast_k5_256: mtl.Pipeline,
    viterbi_fast_k5_512: mtl.Pipeline,
    ldlq_update: mtl.Pipeline,
    ldlq_update_128: mtl.Pipeline,
    sgemm_nn: mtl.Pipeline,
    sgemm_nn_pair: mtl.Pipeline,

    pub fn init(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.exl3_quant.all, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const fwht_rows = try mtl.Pipeline.init(device, lib, "tf_exl3q_fwht_rows", false);
        errdefer fwht_rows.deinit();
        const fwht_cols = try mtl.Pipeline.init(device, lib, "tf_exl3q_fwht_cols", false);
        errdefer fwht_cols.deinit();
        const viterbi_tiles = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_tiles", false);
        errdefer viterbi_tiles.deinit();
        const viterbi_tiles_f32 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_tiles_f32", false);
        errdefer viterbi_tiles_f32.deinit();
        const viterbi_sram_k3_512 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_sram_k3_512", false);
        errdefer viterbi_sram_k3_512.deinit();
        const viterbi_sram_k3_1024 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_sram_k3_1024", false);
        errdefer viterbi_sram_k3_1024.deinit();
        const viterbi_sram_k4_256 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_sram_k4_256", false);
        errdefer viterbi_sram_k4_256.deinit();
        const viterbi_sram_k4_512 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_sram_k4_512", false);
        errdefer viterbi_sram_k4_512.deinit();
        const viterbi_sram_k4_1024 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_sram_k4_1024", false);
        errdefer viterbi_sram_k4_1024.deinit();
        const viterbi_sram_k5_256 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_sram_k5_256", false);
        errdefer viterbi_sram_k5_256.deinit();
        const viterbi_sram_k5_512 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_sram_k5_512", false);
        errdefer viterbi_sram_k5_512.deinit();
        const sram_ge6_names = [_][:0]const u8{
            "tf_exl3q_viterbi_sram_k6", "tf_exl3q_viterbi_sram_k7", "tf_exl3q_viterbi_sram_k8",
        };
        var viterbi_sram_ge6: [3]mtl.Pipeline = undefined;
        var built_sram: usize = 0;
        errdefer for (viterbi_sram_ge6[0..built_sram]) |p| p.deinit();
        for (sram_ge6_names, 0..) |nm, i| {
            viterbi_sram_ge6[i] = try mtl.Pipeline.init(device, lib, nm, false);
            built_sram += 1;
        }
        const viterbi_fast = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_tiles_fast", false);
        errdefer viterbi_fast.deinit();
        const beam_names = [_][:0]const u8{
            "tf_exl3q_viterbi_beam_h4_256",  "tf_exl3q_viterbi_beam_h5_256", "tf_exl3q_viterbi_beam_h6_256",
            "tf_exl3q_viterbi_beam_h7_256",  "tf_exl3q_viterbi_beam_h8_256", "tf_exl3q_viterbi_beam_h9_256",
            "tf_exl3q_viterbi_beam_h10_256",
        };
        var viterbi_beam: [7]mtl.Pipeline = undefined;
        var built_beam: usize = 0;
        errdefer for (viterbi_beam[0..built_beam]) |p| p.deinit();
        for (beam_names, 0..) |nm, i| {
            viterbi_beam[i] = try mtl.Pipeline.init(device, lib, nm, false);
            built_beam += 1;
        }
        const viterbi_fast_ge4 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_tiles_fast_ge4", false);
        errdefer viterbi_fast_ge4.deinit();
        const viterbi_fast_k4_256 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_tiles_fast_k4_256", false);
        errdefer viterbi_fast_k4_256.deinit();
        const viterbi_fast_k4_512 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_tiles_fast_k4_512", false);
        errdefer viterbi_fast_k4_512.deinit();
        const viterbi_fast_k4_1024 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_tiles_fast_k4_1024", false);
        errdefer viterbi_fast_k4_1024.deinit();
        const viterbi_fast_k5_256 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_tiles_fast_k5_256", false);
        errdefer viterbi_fast_k5_256.deinit();
        const viterbi_fast_k5_512 = try mtl.Pipeline.init(device, lib, "tf_exl3q_viterbi_tiles_fast_k5_512", false);
        errdefer viterbi_fast_k5_512.deinit();
        const ldlq_update = try mtl.Pipeline.init(device, lib, "tf_exl3q_ldlq_update", false);
        errdefer ldlq_update.deinit();
        const ldlq_update_128 = try mtl.Pipeline.init(device, lib, "tf_exl3q_ldlq_update_128", false);
        errdefer ldlq_update_128.deinit();
        const sgemm_nn = try mtl.Pipeline.init(device, lib, "tf_exl3q_sgemm_nn", false);
        errdefer sgemm_nn.deinit();
        const sgemm_nn_pair = try mtl.Pipeline.init(device, lib, "tf_exl3q_sgemm_nn_pair", false);
        errdefer sgemm_nn_pair.deinit();

        return .{
            .fwht_rows = fwht_rows,
            .fwht_cols = fwht_cols,
            .viterbi_tiles = viterbi_tiles,
            .viterbi_tiles_f32 = viterbi_tiles_f32,
            .viterbi_sram_k3_512 = viterbi_sram_k3_512,
            .viterbi_sram_k3_1024 = viterbi_sram_k3_1024,
            .viterbi_sram_k4_256 = viterbi_sram_k4_256,
            .viterbi_sram_k4_512 = viterbi_sram_k4_512,
            .viterbi_sram_k4_1024 = viterbi_sram_k4_1024,
            .viterbi_sram_k5_256 = viterbi_sram_k5_256,
            .viterbi_sram_k5_512 = viterbi_sram_k5_512,
            .viterbi_sram_ge6 = viterbi_sram_ge6,
            .viterbi_fast = viterbi_fast,
            .viterbi_beam = viterbi_beam,
            .viterbi_fast_ge4 = viterbi_fast_ge4,
            .viterbi_fast_k4_256 = viterbi_fast_k4_256,
            .viterbi_fast_k4_512 = viterbi_fast_k4_512,
            .viterbi_fast_k4_1024 = viterbi_fast_k4_1024,
            .viterbi_fast_k5_256 = viterbi_fast_k5_256,
            .viterbi_fast_k5_512 = viterbi_fast_k5_512,
            .ldlq_update = ldlq_update,
            .ldlq_update_128 = ldlq_update_128,
            .sgemm_nn = sgemm_nn,
            .sgemm_nn_pair = sgemm_nn_pair,
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.sgemm_nn_pair.deinit();
        self.sgemm_nn.deinit();
        self.ldlq_update_128.deinit();
        self.ldlq_update.deinit();
        self.viterbi_fast_k5_512.deinit();
        self.viterbi_fast_k5_256.deinit();
        self.viterbi_fast_k4_1024.deinit();
        self.viterbi_fast_k4_512.deinit();
        self.viterbi_fast_k4_256.deinit();
        self.viterbi_fast_ge4.deinit();
        for (self.viterbi_beam) |p| p.deinit();
        self.viterbi_fast.deinit();
        for (self.viterbi_sram_ge6) |p| p.deinit();
        self.viterbi_sram_k5_512.deinit();
        self.viterbi_sram_k5_256.deinit();
        self.viterbi_sram_k4_1024.deinit();
        self.viterbi_sram_k4_512.deinit();
        self.viterbi_sram_k4_256.deinit();
        self.viterbi_sram_k3_1024.deinit();
        self.viterbi_sram_k3_512.deinit();
        self.viterbi_tiles_f32.deinit();
        self.viterbi_tiles.deinit();
        self.fwht_cols.deinit();
        self.fwht_rows.deinit();
        self.* = undefined;
    }
};

/// Builds the 768 KiB L1-tiled half4 codebook LUT (xor-ordered for k=4 and linear-ordered for k>=5).
pub fn buildFastLutBuffer(device: mtl.Device) !mtl.Buffer {
    const elems = 3 * 2 * 65536;
    const buf = try device.buffer(elems * @sizeOf(f16), mtl.ResourceOptions.shared);
    const dst = buf.slice(f16, elems);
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
                    dst[xor_base + off + lane_i] = exl3_format.codebookValue(cb, (ux << 12) | @as(u16, @intCast(s12)));
                    dst[lin_base + off + lane_i] = exl3_format.codebookValue(cb, (hl << 12) | @as(u16, @intCast(s12)));
                }
            }
        }
    }
    return buf;
}
