//! TFQ5 MoE on Metal grouped by expert: rows picking one expert share its weight reads, their bytes unchanged.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
pub const plan = @import("tfq5_moe_group_plan.zig");

pub const Grouped = struct {
    planner: mtl.Pipeline,
    gu: mtl.Pipeline,
    down: mtl.Pipeline,
    /// The plan of the call being encoded; calls reuse it in stream order, as they reuse act and ey.
    words: mtl.Buffer,

    /// The grouped kernels, or null where their library does not build or a pipeline is narrower than they need.
    pub fn load(device: mtl.Device) ?Grouped {
        return loadOrFail(device) catch null;
    }

    pub fn loadOrFail(device: mtl.Device) !Grouped {
        const lib = try mtl.Library.fromSource(device, sources.core_tfq5_moe_grouped, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const planner = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_group_plan", false);
        errdefer planner.deinit();
        const gu = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_gu_grouped", false);
        errdefer gu.deinit();
        const down = try mtl.Pipeline.init(device, lib, "tf_tfq5_moe_down_grouped", false);
        errdefer down.deinit();
        if (planner.maxThreads() < 128 or gu.maxThreads() < 256 or down.maxThreads() < 256) return error.UnsupportedTfq5Pipeline;
        const words = try device.buffer(plan.words(plan.max_pairs) * @sizeOf(u32), mtl.ResourceOptions.private);
        return .{ .planner = planner, .gu = gu, .down = down, .words = words };
    }

    pub fn deinit(g: *Grouped) void {
        g.words.deinit();
        g.down.deinit();
        g.gu.deinit();
        g.planner.deinit();
    }

    /// The plan, then gate/up and down over its items: the per-pair kernels' inputs, outputs and strides.
    pub fn encode(g: *const Grouped, e: anytype, layer: anytype, x: anytype, picks: anytype, act: anytype, ey: anytype, params: anytype) void {
        const items = plan.maxItems(params.rows * params.top_k, params.experts);
        e.setPipeline(g.planner);
        e.setBuffer(picks.buf, picks.off, 0);
        e.setBuffer(g.words, 0, 1);
        e.setValue(params, 2);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 128 });
        e.barrier();
        inline for (.{ .{ g.gu, x, act, layer.inter }, .{ g.down, act, ey, layer.dims } }, 0..) |pass, i| {
            e.setPipeline(pass[0]);
            inline for (.{ layer.words, layer.scales, layer.su_sv, layer.metas, layer.lut_fp16, pass[1] }, 0..) |r, at| e.setBuffer(r.buf, r.off, at);
            e.setBuffer(g.words, 0, 6);
            e.setBuffer(pass[2].buf, pass[2].off, 7);
            e.setValue(params, 8);
            e.dispatchGroups(.{ .width = pass[3] >> 7, .height = items }, .{ .width = 256 });
            if (i == 0) e.barrier();
        }
    }
};
