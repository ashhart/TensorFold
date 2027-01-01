//! Loads embedded CUDA fatbins for EXL3 quantization and configures opt-in dynamic shared memory.
const std = @import("std");
const cuda = @import("cuda");

const ops_fatbin align(16) = @embedFile("fatbin_exl3_quant_ops").*;
const viterbi_fatbin align(16) = @embedFile("fatbin_exl3_quant_viterbi").*;
const beam_fatbin align(16) = @embedFile("fatbin_exl3_quant_beam").*;

/// Whether the active context's device supports Hopper+ programmatic dependent launches (sm_90+).
pub fn dependentLaunches(d: *const cuda.Driver) bool {
    var dev: cuda.abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != cuda.abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == cuda.abi.success and major >= 9;
}

/// Compiled CUDA modules and kernel functions for EXL3 quantization on sm_80+.
pub const Pipelines = struct {
    ops_mod: cuda.Module,
    vit_mod: cuda.Module,
    beam_mod: cuda.Module,

    build_lut: cuda.Function,
    fwht_rows: cuda.Function,
    fwht_cols: cuda.Function,
    ldlq_update: cuda.Function,
    ldlq_update_128: cuda.Function,
    sgemm_nn_pair: cuda.Function,

    sram_k: [8]cuda.Function,
    sram_h3: cuda.Function,
    sram_h5: cuda.Function,
    sram_h7: cuda.Function,

    beam_h4: cuda.Function,
    beam_h5: cuda.Function,
    beam_h6: cuda.Function,
    beam_h7: cuda.Function,
    beam_h8: cuda.Function,
    beam_h10: cuda.Function,
    pdl: bool = false,

    pub fn init(d: *const cuda.Driver) !Pipelines {
        var ops_mod = try cuda.Module.load(d, &ops_fatbin);
        errdefer ops_mod.unload();
        var vit_mod = try cuda.Module.load(d, &viterbi_fatbin);
        errdefer vit_mod.unload();
        var beam_mod = try cuda.Module.load(d, &beam_fatbin);
        errdefer beam_mod.unload();

        const k_names = [8][:0]const u8{
            "tf_exl3q_viterbi_sram_k1", "tf_exl3q_viterbi_sram_k2",
            "tf_exl3q_viterbi_sram_k3", "tf_exl3q_viterbi_sram_k4",
            "tf_exl3q_viterbi_sram_k5", "tf_exl3q_viterbi_sram_k6",
            "tf_exl3q_viterbi_sram_k7", "tf_exl3q_viterbi_sram_k8",
        };
        var sram_k: [8]cuda.Function = undefined;
        for (k_names, 0..) |nm, i| sram_k[i] = try vit_mod.function(nm);

        const sram_h3 = try vit_mod.function("tf_exl3q_viterbi_sram_h3");
        const sram_h5 = try vit_mod.function("tf_exl3q_viterbi_sram_h5");
        const sram_h7 = try vit_mod.function("tf_exl3q_viterbi_sram_h7");

        // Opt into >48 KiB dynamic shared memory on sm_80+ for 1.0, 1.5, and 2.5 bpw exact SRAM Viterbi.
        try sram_k[0].allowDynamicShared(65_792);
        try sram_h3.allowDynamicShared(98_304);
        try sram_h5.allowDynamicShared(49_152);

        return .{
            .ops_mod = ops_mod,
            .vit_mod = vit_mod,
            .beam_mod = beam_mod,
            .build_lut = try ops_mod.function("tf_exl3q_build_lut"),
            .fwht_rows = try ops_mod.function("tf_exl3q_fwht_rows"),
            .fwht_cols = try ops_mod.function("tf_exl3q_fwht_cols"),
            .ldlq_update = try ops_mod.function("tf_exl3q_ldlq_update"),
            .ldlq_update_128 = try ops_mod.function("tf_exl3q_ldlq_update_128"),
            .sgemm_nn_pair = try ops_mod.function("tf_exl3q_sgemm_nn_pair"),
            .sram_k = sram_k,
            .sram_h3 = sram_h3,
            .sram_h5 = sram_h5,
            .sram_h7 = sram_h7,
            .beam_h4 = try beam_mod.function("tf_exl3q_viterbi_beam_h4"),
            .beam_h5 = try beam_mod.function("tf_exl3q_viterbi_beam_h5"),
            .beam_h6 = try beam_mod.function("tf_exl3q_viterbi_beam_h6"),
            .beam_h7 = try beam_mod.function("tf_exl3q_viterbi_beam_h7"),
            .beam_h8 = try beam_mod.function("tf_exl3q_viterbi_beam_h8"),
            .beam_h10 = try beam_mod.function("tf_exl3q_viterbi_beam_h10"),
            .pdl = dependentLaunches(d),
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.beam_mod.unload();
        self.vit_mod.unload();
        self.ops_mod.unload();
        self.* = undefined;
    }
};
