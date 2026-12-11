//! Qwen4 on Metal: diagnostic switches (GPU stage timing, bandwidth probes, expert cache latency), all off by default.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_QWEN4_GPU_STAGES", .scope = .metal, .kind = .u32, .max = 3, .forms = "0 to 3 (GPU time split by decode stage from counter samples; default 0, off)" },
    .{ .name = "TF_QWEN4_GPU_STAGES_ROWS", .scope = .metal, .kind = .u64, .forms = "the row count whose TF_QWEN4_GPU_STAGES summary is printed (default 1)" },
    .{ .name = "TF_QWEN4_HEAD_REPEAT", .scope = .metal, .kind = .u32, .max = 8, .forms = "0 to 8 extra encodes of the head projection, for TF_QWEN4_GPU_STAGES level 3 (default 0)" },
    .{ .name = "TF_QWEN4_LAT", .scope = .metal, .kind = .u32, .forms = "0, 1 or 2 (the expert cache's per-layer latency log; 2 adds detail; default 0)" },
    .{ .name = "TF_QWEN4_GPU_BW_PROBE", .scope = .metal, .kind = .names, .max = 16, .forms = "0, 1 or a comma-separated list of MiB sizes the GPU read bandwidth probe runs at load" },
    .{ .name = "TF_QWEN4_GPU_BW_STATE", .scope = .metal, .kind = .path, .forms = "0, 1 or the letters of the GPU bandwidth-state experiments run at load" },
};
