//! A lane projection's compile: Metal source to its pipelines, sized by `capacity`; a Myelin compile captures errors.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("lane_projection.zig");

/// A Myelin schedule (lane_projection_myelin.zig); main's kernels compile at the default.
pub const Schedule = struct { row_mult: u8 = 1, tile_mult: u8 = 1, sg_m: u8 = 1, reg_rm_kernel: bool = false };
/// Where a failed compile's Metal error text goes; null logs it as main does.
pub const Capture = struct { buf: []u8, len: *usize };

pub fn projection(a: std.mem.Allocator, device: mtl.Device, l: lane.Layout, text: []const u8, capacity: usize, sched: Schedule, log: ?Capture) !lane.Projection {
    const adapted = try lane.frags.source(device, a, text);
    defer a.free(adapted);
    const lib = try if (log) |c| mtl.Library.fromSourceWithLog(device, adapted, mtl.CompileOptions.mlx(), c.buf, c.len) else mtl.Library.fromSource(device, adapted, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const fn_name = if (sched.reg_rm_kernel) "tf_lane_reg_rm" else if (l.reg) "tf_lane_reg" else if (l.cooperative) "tf_lane_pair" else "tf_lane";
    const p = try pipeline(device, lib, fn_name, log);
    errdefer p.deinit();
    const need = l.sk * @as(usize, sched.sg_m) * (if (l.cooperative) @as(usize, 64) else 32);
    if (p.simdWidth() != 32 or p.maxThreads() < need) {
        if (log) |c| c.len.* = if (std.fmt.bufPrint(c.buf, "pipeline maxThreads ({d}) below the threadgroup's {d}", .{ p.maxThreads(), need })) |m| m.len else |_| 0;
        return error.UnsupportedPipelineShape;
    }
    var sums_pipe: ?mtl.Pipeline = null;
    var sums_buffer: ?mtl.Buffer = null;
    if (l.precompute_sums) {
        sums_pipe = try pipeline(device, lib, "tf_lane_sums", log);
        errdefer sums_pipe.?.deinit();
        sums_buffer = try device.buffer(capacity * (l.k / l.format.group) * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    }
    return .{ .pipe = p, .external_sums = l.precompute_sums and l.format.bits == 8 and l.format.group == 64 and !l.cooperative, .n = l.n, .k = l.k, .group_count = l.k / l.format.group, .weight_bytes = l.weightWords() * 4, .metadata_bytes = l.metadataElements() * 2, .output_bytes = if (l.output == .f32) 4 else 2, .y_stride = l.y_stride orelse l.n, .tile_count = l.tiles(), .sk = l.sk, .sums_pipe = sums_pipe, .sums_buffer = sums_buffer, .threads_per_slice = if (l.cooperative) 64 else 32, .reg = l.reg, .cooperative = l.cooperative, .inline_sums = l.reg and l.inline_sums, .max_rows = @intCast(capacity), .row_mult = sched.row_mult, .tile_mult = sched.tile_mult, .sg_m = sched.sg_m };
}
fn pipeline(device: mtl.Device, lib: mtl.Library, name: []const u8, log: ?Capture) !mtl.Pipeline {
    return if (log) |c| mtl.Pipeline.initWithLog(device, lib, name, false, c.buf, c.len) else mtl.Pipeline.init(device, lib, name, false);
}
