const std = @import("std");
const dk = @import("dsv41_kernels");
test {
    _ = @import("non_bos_guard_cuda_test.zig");
    _ = @import("stage_range.zig");
    _ = @import("stage_cache.zig");
    _ = @import("front_sync.zig");
    _ = @import("load_test.zig");
    _ = @import("load_chunk_test.zig");
    _ = @import("named.zig");
    _ = @import("embed_mmap.zig");
    inline for (.{ @import("cuda_weights.zig"), @import("cuda_weights.zig").Weights, @import("forms.zig"), @import("forms_inplace.zig"), @import("ex_stacks.zig"), @import("triton_capture.zig"), @import("host_stage.zig").Stage }) |m| std.testing.refAllDecls(m);
    _ = @import("block_test.zig");
    _ = @import("release_dense.zig");
    _ = @import("release_moe.zig");
    _ = @import("tfq6_moe_host_test.zig");
    _ = @import("named_mxfp4_test.zig");
    _ = @import("release_mxfp4_host_test.zig");
    inline for (.{ @import("block.zig").Emitter, @import("block_attn.zig"), @import("block_index.zig"), @import("block_moe.zig"), @import("block_prefetch.zig"), @import("block_wide.zig"), @import("buffers.zig") }) |m| std.testing.refAllDecls(m);
    _ = @import("catalog_test.zig");
    inline for (.{ @import("cuda_export_gpu.zig"), @import("cuda_export_lane.zig"), @import("cuda_export_lane.zig").Export }) |m| std.testing.refAllDecls(m); // the hand-off export's device side compiles
    _ = @import("cuda_export_stream_drain_test.zig");
    _ = @import("cuda_export_lane_test.zig");
    _ = @import("cuda_export_owner_test.zig");
    _ = @import("cuda_export_end_test.zig");
    _ = @import("cuda_format.zig");
    _ = @import("cuda_export_gpu.zig");
    _ = @import("cuda_export_lane.zig");
    _ = @import("cuda_export_split.zig");
    _ = @import("phases_timed.zig");
    _ = @import("launch_bounds_test.zig");
    inline for (.{ dk, dk.Kernels, dk.dense, dk.dense.Functions, dk.dense.Ops, dk.exl3, dk.exl3.Functions, dk.exl3.Ops, dk.ops, dk.ops.Functions, dk.ops.Ops, dk.replay, dk.kv_glue.Ops, dk.sampling }) |m| std.testing.refAllDecls(m);
}
