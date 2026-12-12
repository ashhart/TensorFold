//! The production TFP6 pipeline loader, also used by the M5 block qualification baseline.
const dispatch = @import("moe_route_dispatch.zig");
pub const names = [_][]const u8{
    "tfq6_moe_bucket_tokens", "q4_tfq6_shared_tiles", "tfq6_moe_gu_swiglu_batched_a8", "tfq6_moe_down_batched_a8_bf16", "q4_route", "q4_mix",
};

/// The real Metal 4 NAX pipelines; false leaves no pipelines alive and allows production's older fallback.
pub fn nax(comptime M: type, device: M.Device, out: []M.Pipeline) bool {
    const options = M.CompileOptions.mlx();
    if (!device.tensorUnits() or options.language < M.types.languageVersion(4, 0)) return false;
    const lib = M.Library.fromSourceNoLog(device, @import("metal_tfq6_sources.zig").source, options) catch return false;
    defer lib.deinit();
    build(M, device, lib, 0, out, true) catch return false;
    return true;
}

/// Pipelines names[first..][0..out.len] from lib; on an error none of them is left alive.
pub fn build(comptime M: type, device: M.Device, lib: M.Library, first: usize, out: []M.Pipeline, optional: bool) !void {
    const threads = [names.len]usize{ 256, 64, 256, 256, dispatch.routeThreads().width, dispatch.mixThreads().width };
    var made: usize = 0;
    errdefer for (out[0..made]) |pipe| pipe.deinit();
    for (out, first..) |*pipe, i| {
        pipe.* = if (optional) try M.Pipeline.initOptional(device, lib, names[i], false) else try M.Pipeline.init(device, lib, names[i], false);
        made += 1;
        if (pipe.maxThreads() < threads[i] or pipe.simdWidth() != 32) return error.Qwen4Tfq6ThreadLimit;
    }
}

test {
    _ = @import("metal_tfq6_pipelines_test.zig");
}
