//! Compile the actual ERNIE checks and family forwards without linking or executing a GPU program.
const std = @import("std");
const check = @import("check.zig");

export fn ernieChecks(gpu: *const check.Gpu, path: [*:0]const u8, tokens: usize, rank: c_int, world: c_int) c_int {
    inline for (.{
        @import("ernie5_5_layer_hca.zig"),
        @import("ernie5_5_hca_rows.zig"),
        @import("ernie5_5_layer_dsa.zig"),
        @import("ernie5_5_layer_moe.zig"),
        @import("ernie5_5_model.zig"),
        @import("ernie5_5_decode.zig"),
        @import("ernie5_5_upload.zig"),
        @import("contract_ernie5_5_qmmf.zig"),
        @import("ernie_qmmf_bench.zig"),
        @import("contract_ernie5_5_index.zig"),
    }) |m| m.run(gpu.*) catch return 1;
    @import("ernie5_5_dspark.zig").run(gpu.*, null) catch return 1;
    @import("ernie5_5_long.zig").run(gpu.*, std.mem.span(path), tokens) catch return 1;
    @import("ernie5_5_tp.zig").run(gpu.*, std.mem.span(path), rank, world) catch return 1;
    @import("ernie5_5_l2pf.zig").run(gpu.*, std.mem.span(path), rank, world) catch return 1;
    @import("ernie5_5_batch.zig").run(gpu.*, std.mem.span(path), rank, world) catch return 1;
    return 0;
}
