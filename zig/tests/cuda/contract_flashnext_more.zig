//! Flash Next's newer CUDA kernels under the contract, registered as one group.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const late_k = @import("contract_flashnext_late.zig");
const roll_k = @import("contract_flashnext_roll.zig");
const lanes_k = @import("contract_flashnext_lanes.zig");
const ple_lanes_k = @import("contract_flashnext_ple_lanes.zig");
const wbnorm_k = @import("contract_flashnext_wbnorm.zig");
const topk_k = @import("contract_flashnext_topk.zig");
const hcn_k = @import("contract_flashnext_hcn.zig");
const loop_k = @import("contract_flashnext_loop.zig");
const flash = @import("flashnext");

const g = core.contract.gates;

/// The kernels and their modules, registered in the contract's list; destroyed after the gates have run.
pub const Set = struct {
    a: std.mem.Allocator,
    batch: cuda.Module,
    late_fns: late_k.Fns,
    late: [2]late_k.Late,
    roll_fns: roll_k.Fns,
    roll: roll_k.Roll,
    lanes_fns: lanes_k.Fns,
    lanes: [4]lanes_k.Lanes,
    lanes_ctl: lanes_k.Lanes,
    ple_lanes_fns: ple_lanes_k.Fns,
    ple_lanes: [ple_lanes_k.entries.len]ple_lanes_k.PleLanes,
    glue: flash.Glue,
    wbnorm: [3]wbnorm_k.WbNorm,
    mtp: cuda.Module,
    hcn: *hcn_k.Set,
    topk: topk_k.TopK,
    loop: *loop_k.Set,
    vsplit: *@import("contract_gdn_vsplit.zig").Set,
    wy: *@import("contract_gdn_wy.zig").Set,
    gdn_prompt: *@import("contract_flashnext_gdn_prompt.zig").Set,
    head_screen: *@import("contract_flashnext_head_screen.zig").Set,

    pub fn init(gpu: tc.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel), controls: cuda.Module) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.batch = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_batch);
        errdefer self.batch.unload();
        const b = &self.batch;
        self.late_fns = .{ .front = try b.function("fn_gdn_front"), .front_log = try b.function("fn_gdn_front_log"), .rows_to = try b.function("fn_gdn_rows_to"), .rows_late = try b.function("fn_gdn_rows_late") };
        for (std.enums.values(late_k.Kind), &self.late) |kind, *x| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .kind = kind, .f = &self.late_fns };
        for (&self.late) |*x| try kernels.append(a, x.kernel());
        self.roll_fns = .{ .shift = try b.function("fn_shift_window"), .roll = try b.function("fn_late_roll") };
        self.roll = .{ .rig = .{ .gpu = gpu, .s = s }, .f = &self.roll_fns };
        try kernels.append(a, self.roll.kernel());
        self.lanes_fns = .{ .front = try b.function("fn_gdn_front"), .front_log = try b.function("fn_gdn_front_log"), .rows = try b.function("fn_gdn_rows"), .rows_to = try b.function("fn_gdn_rows_to"), .rows_late = try b.function("fn_gdn_rows_late"), .shift = try b.function("fn_shift_window"), .lanes_keep = try b.function("fn_gdn_lanes_keep"), .lanes_front = try b.function("fn_gdn_lanes_front"), .lanes_chain = try b.function("fn_gdn_lanes_chain"), .lanes_shift = try b.function("fn_gdn_lanes_shift") };
        for (std.enums.values(lanes_k.Kind), &self.lanes) |kind, *x| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .kind = kind, .f = &self.lanes_fns };
        for (&self.lanes) |*x| try kernels.append(a, x.kernel());
        self.lanes_ctl = .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .front, .fault = true, .f = &self.lanes_fns };
        try kernels.append(a, self.lanes_ctl.kernel());
        self.glue = try flash.Glue.load(gpu.d);
        errdefer self.glue.deinit();
        self.ple_lanes_fns = .{
            .ple_conv = self.glue.f.ple_conv,
            .ple_conv_lanes = self.glue.f.ple_conv_lanes,
            .shift = try b.function("fn_shift_window"),
            .ple_shift_lanes = try b.function("fn_ple_shift_lanes"),
            .copy_cols = try b.function("fn_copy_cols"),
            .copy_taps_lanes = try b.function("fn_copy_taps_lanes"),
        };
        for (ple_lanes_k.entries, &self.ple_lanes) |entry, *x| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = entry, .f = &self.ple_lanes_fns };
        for (&self.ple_lanes) |*x| try kernels.append(a, x.kernel());
        for (std.enums.values(wbnorm_k.Mode), &self.wbnorm) |mode, *x| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .mode = mode, .glue = &self.glue };
        for (&self.wbnorm) |*x| try kernels.append(a, x.kernel());
        self.hcn = try hcn_k.Set.init(gpu, s, a, kernels);
        errdefer self.hcn.deinit();
        self.mtp = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_mtp);
        errdefer self.mtp.unload();
        self.topk = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try self.mtp.function("fn_row_topk") };
        try kernels.append(a, self.topk.kernel());
        self.loop = try loop_k.Set.init(gpu, s, a, kernels);
        errdefer self.loop.deinit();
        self.vsplit = try @import("contract_gdn_vsplit.zig").Set.init(gpu, s, a, kernels, controls);
        errdefer self.vsplit.deinit();
        self.gdn_prompt = try @import("contract_flashnext_gdn_prompt.zig").Set.init(gpu, s, b, a, kernels);
        errdefer self.gdn_prompt.deinit();
        self.wy = try @import("contract_gdn_wy.zig").Set.init(gpu, s, a, kernels, self.lanes_fns.rows_to);
        errdefer self.wy.deinit();
        self.head_screen = try @import("contract_flashnext_head_screen.zig").Set.init(gpu, s, a, self.mtp, kernels);
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.late) |*x| x.deinit();
        self.roll.deinit();
        for (&self.lanes) |*x| x.deinit();
        self.lanes_ctl.deinit();
        for (&self.ple_lanes) |*x| x.deinit();
        for (&self.wbnorm) |*x| x.deinit();
        self.hcn.deinit();
        self.topk.deinit();
        self.loop.deinit();
        self.head_screen.deinit();
        self.gdn_prompt.deinit();
        self.wy.deinit();
        self.vsplit.deinit();
        self.mtp.unload();
        self.glue.deinit();
        self.batch.unload();
        self.a.destroy(self);
    }
};
