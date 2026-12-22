//! SM12.1 NemoChonk Pixtral vision encoder CUDA contract suite (all 9 kernels + planted controls).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const elem = @import("contract_nemochonk_vision_elem.zig");
const norm = @import("contract_nemochonk_vision_norm.zig");
const attn = @import("contract_nemochonk_vision_attn.zig");
const limits = @import("contract_limits.zig");
const shard = @import("contract_shard.zig");

const g = core.contract.gates;

const controls_img = struct {
    pub const bytes align(16) = @embedFile("fatbin_contract_controls").*;
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    module: cuda.Module,
    elems: [elem.descs.len]elem.Case = undefined,
    norms: [norm.descs.len]norm.Case = undefined,
    attns: [attn.descs.len]attn.Case = undefined,
    n_elems: usize = 0,
    n_norms: usize = 0,
    n_attns: usize = 0,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, controls: cuda.Module, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const image = try limits.image("nc_vision");
        var module = try cuda.Module.load(gpu.d, image);
        errdefer module.unload();
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.* = .{ .gpa = gpu.gpa, .module = module };
        const start = list.items.len;
        errdefer {
            list.shrinkRetainingCapacity(start);
            set.freeCases();
        }
        for (elem.descs, &set.elems) |d, *item| {
            item.* = try elem.Case.init(gpu, s, module, controls, d);
            set.n_elems += 1;
            try list.append(a, item.kernel());
        }
        for (norm.descs, &set.norms) |d, *item| {
            item.* = try norm.Case.init(gpu, s, module, controls, d);
            set.n_norms += 1;
            try list.append(a, item.kernel());
        }
        for (attn.descs, &set.attns) |d, *item| {
            item.* = try attn.Case.init(gpu, s, module, controls, d);
            set.n_attns += 1;
            try list.append(a, item.kernel());
        }
        return set;
    }

    fn freeCases(set: *Set) void {
        for (set.attns[0..set.n_attns]) |*item| item.deinit();
        for (set.norms[0..set.n_norms]) |*item| item.deinit();
        for (set.elems[0..set.n_elems]) |*item| item.deinit();
    }

    pub fn deinit(set: *Set) void {
        set.freeCases();
        set.module.unload();
        set.gpa.destroy(set);
    }
};

/// Standalone `tf-cuda-test nemochonk-vision-contract`: gates 1-4, controls, and live gate 5 on SM12.1.
pub fn run(gpu: check.Gpu) !void {
    const cap = try gpu.ctx.capability();
    if (cap != 121) {
        std.debug.print("N/A  nemochonk-vision-contract: nc_vision targets sm_121, this GPU is sm_{d}\n", .{cap});
        return;
    }
    if (!@import("contract_options").controls) {
        std.debug.print("FAIL nemochonk-vision-contract: controls are built only with -Dnvcc\n", .{});
        return error.TestFailed;
    }
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var ctl = try cuda.Module.load(gpu.d, &controls_img.bytes);
    defer ctl.unload();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const set = try Set.init(gpu, s, ctl, gpu.gpa, &list);
    defer set.deinit();

    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, list.items, 0x5446_4e43_5649_5331, &tally);
    var cov: shard.Coverage = .{};
    const only = [_][]const u8{"nc_vision"};
    const lim_problems = try limits.live(gpu, &only, .{}, &cov);
    std.debug.print(
        "SUMMARY nemochonk-vision-contract: {d}/{d} kernels passed ({d} failed), {d}/{d} controls red ({d} missed), {d} limits problems\n",
        .{ tally.passed, tally.kernels, tally.failed, tally.caught, tally.controls, tally.missed, lim_problems },
    );
    try check.expect(tally.problems() == 0 and lim_problems == 0, "nemochonk-vision-contract: {d} gate problems, {d} limits problems", .{ tally.problems(), lim_problems });
}
