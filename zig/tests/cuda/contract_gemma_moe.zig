//! Owned Gemma MoE contract registrations, kept alive until the shared CUDA runner finishes.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cat = core.contract.gemma_moe;
const g = core.contract.gates;
const point = @import("contract_gemma_moe_points.zig");
const expert = @import("contract_gemma_moe_experts.zig");
const route = @import("contract_gemma_moe_route.zig");
const head = @import("contract_gemma_moe_head.zig");
pub const Group = struct {
    a: std.mem.Allocator,
    module: cuda.Module,
    packs: cuda.Module,
    points: [10]point.Case = undefined,
    experts: [12]expert.Case = undefined,
    routes: [5]route.Case = undefined,
    heads: [4]head.Case = undefined,
    np: usize = 0,
    ne: usize = 0,
    nr: usize = 0,
    nh: usize = 0,
    pub fn create(a: std.mem.Allocator, gpu: @import("check.zig").Gpu, stream: cuda.Stream, affine: *const cuda.qlinear.Affine4Kernels, act: *const cuda.act_rows.ActRows, round: *const cuda.tree_round.Kernels) !*Group {
        const x = try a.create(Group);
        errdefer a.destroy(x);
        const module = try cuda.Module.load(gpu.d, cuda.kernels.gemma4_moe);
        errdefer {
            var m = module;
            m.unload();
        }
        x.* = .{ .a = a, .module = module, .packs = try cuda.Module.load(gpu.d, cuda.kernels.experts_pack) };
        errdefer {
            x.dropCases();
            x.packs.unload();
        }
        for ([_]cat.Kind{ .prep, .router, .combine }) |kind| {
            const f = try module.function(cat.symbol(kind));
            const ports: []const point.Port = if (kind == .router) &.{.first} else &.{ .first, .second, .sums };
            for (ports) |port| {
                x.points[x.np] = .{ .rig = .{ .gpu = gpu, .s = stream }, .kind = kind, .port = port, .f = f };
                x.np += 1;
            }
            x.points[x.np] = .{ .rig = .{ .gpu = gpu, .s = stream }, .kind = kind, .f = f, .fault = true };
            x.np += 1;
        }
        const pack = try x.packs.function(cuda.experts.Affine4Experts.symbols.pack);
        for ([_]cat.Kind{ .up_w1, .up_w4, .down_w1, .down_w4, .pre_up, .pre_down }) |kind| {
            const f = try module.function(cat.symbol(kind));
            try f.allowDynamicShared(cat.shared(kind));
            const base = try module.function(cat.symbol(if (cat.up(kind)) .up_w1 else .down_w1));
            for ([_]bool{ false, true }) |fault| {
                x.experts[x.ne] = .{ .rig = .{ .gpu = gpu, .s = stream }, .kind = kind, .f = f, .baseline = base, .pack = pack, .fault = fault };
                x.ne += 1;
            }
        }
        const router = try module.function(cat.symbol(.topk));
        for (std.enums.values(route.Fault)) |fault| {
            x.routes[x.nr] = .{ .rig = .{ .gpu = gpu, .s = stream }, .f = router, .fault = fault };
            x.nr += 1;
        }
        x.routes[x.nr] = .{ .rig = .{ .gpu = gpu, .s = stream }, .f = router, .weights = true };
        x.nr += 1;
        const part = try module.function(cat.symbol(.head));
        try part.allowDynamicShared(cat.shared(.head));
        const reduce = try module.function(cat.symbol(.reduce));
        for ([_]cat.Kind{ .head, .reduce }) |kind| for ([_]bool{ false, true }) |fault| {
            x.heads[x.nh] = .{ .rig = .{ .gpu = gpu, .s = stream }, .kind = kind, .part_fn = part, .reduce_fn = reduce, .affine = affine, .act = act, .round = round, .fault = fault };
            x.nh += 1;
        };
        return x;
    }
    pub fn append(x: *Group, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !void {
        for (x.points[0..x.np]) |*item| try list.append(a, item.kernel());
        for (x.experts[0..x.ne]) |*item| try list.append(a, item.kernel());
        for (x.routes[0..x.nr]) |*item| try list.append(a, item.kernel());
        for (x.heads[0..x.nh]) |*item| try list.append(a, item.kernel());
    }
    fn dropCases(x: *Group) void {
        for (x.points[0..x.np]) |*item| item.deinit();
        for (x.experts[0..x.ne]) |*item| item.deinit();
        for (x.routes[0..x.nr]) |*item| item.deinit();
        for (x.heads[0..x.nh]) |*item| item.deinit();
    }
    pub fn destroy(x: *Group) void {
        x.dropCases();
        x.packs.unload();
        x.module.unload();
        x.a.destroy(x);
    }
};
