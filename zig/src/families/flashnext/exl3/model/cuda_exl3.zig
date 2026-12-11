const flashnext_geom = @import("../../cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // EXL3 checkpoints on the Flash Next CUDA family: what the upstream files' one-line hooks call.
        pub const config = @import("../pack/cuda_exl3_config.zig").NS(S);
        pub const arch = @import("cuda_exl3_arch.zig");
        pub const store = @import("../pack/cuda_exl3_store.zig");
        pub const memory = @import("../pack/cuda_exl3_memory.zig").NS(S);
        pub const load = @import("../pack/cuda_exl3_load.zig").NS(S);
        pub const pass = @import("cuda_exl3_pass.zig").NS(S);
        pub const tp = @import("../tp/cuda_exl3_tp.zig").NS(S);
        pub const kv = @import("../kv/cuda_exl3_kv.zig").NS(S);
        pub const fork = @import("../tp/cuda_exl3_fork.zig").NS(S);
        pub const telemetry = @import("cuda_exl3_telemetry.zig").NS(S);
        pub const prefill_k = @import("../prefill/cuda_exl3_prefill_k.zig");
        pub const prefill = @import("../prefill/cuda_exl3_prefill.zig").NS(S);
        pub const frequency = @import("../offload/cuda_exl3_frequency.zig");
        /// The upstream modules an EXL3 check drives (tf-cuda-test flashnext-exl3): store, loaders and batched pass.
        pub const prompt_wt = @import("../../cuda_prompt_wt.zig").NS(S);
        pub const prompt_load = @import("../../cuda_prompt_load.zig").NS(S);
        pub const projection_load = @import("../../cuda_projection_load.zig").NS(S);
        pub const batch = @import("../../cuda_batch.zig").NS(S);

        test {
            _ = config;
            _ = arch;
            _ = store;
            _ = memory;
            _ = load;
            _ = pass;
            _ = tp;
            _ = kv;
            _ = @import("../kv/cuda_exl3_kv_test.zig").NS(S);
            _ = @import("../../cuda_mtp_ops_test.zig").NS(S);
            _ = prefill_k;
            _ = prefill;
            _ = @import("../prefill/cuda_exl3_prefill_test.zig").NS(S);
            _ = @import("../prefill/cuda_exl3_prefill_head.zig").NS(S);
            _ = @import("../prefill/cuda_exl3_prefill_ring.zig").NS(S);
            _ = fork;
            _ = telemetry;
            _ = frequency;
            _ = @import("../offload/cuda_exl3_frequency_state.zig");
        }
    };
}
