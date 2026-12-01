//! Host checks import each engine test owner without creating a Vulkan device.
test {
    _ = @import("batch.zig");
    _ = @import("c_api.zig");
    _ = @import("config.zig");
    _ = @import("convert.zig");
    _ = @import("dflash2_ink2.zig");
    _ = @import("drafter.zig");
    _ = @import("dspark.zig");
    _ = @import("gguf.zig");
    _ = @import("gpu.zig");
    _ = @import("image.zig");
    _ = @import("inkling2.zig");
    _ = @import("inkling2_memory_test.zig");
    _ = @import("kernels_dspark.zig");
    _ = @import("kernels_inkling2.zig");
    _ = @import("kernels_inkling2_m4.zig");
    _ = @import("kernels_inkling2_prefill.zig");
    _ = @import("kernels_math.zig");
    _ = @import("kernels_moe.zig");
    _ = @import("kernels_ops.zig");
    _ = @import("kernels_pack.zig");
    _ = @import("main.zig");
    _ = @import("model.zig");
    _ = @import("pack_cache.zig");
    _ = @import("paged_kv.zig");
    _ = @import("prefix_cache.zig");
    _ = @import("server.zig");
    _ = @import("speculate.zig");
    _ = @import("spv.zig");
    _ = @import("tfq3.zig");
    _ = @import("tfq3_convert.zig");
    _ = @import("tokenizer.zig");
    _ = @import("vision.zig");
    _ = @import("vk.zig");
    _ = @import("weights.zig");
    _ = @import("xdna_npu.zig");
}
