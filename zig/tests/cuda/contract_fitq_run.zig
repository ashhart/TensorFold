//! FITQ CUDA contract runner: registers all FITQ decode, producer, fused, and routed MoE cases + controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const dec = @import("contract_fitq.zig");
const fuse = @import("contract_fitq_fuse.zig");
const experts = @import("contract_fitq_moe.zig");
const mc = @import("fitq_moe_case.zig");
const g = core.contract.gates;
const fq = cuda.fitq;

/// All FITQ contract registrations (gates 1-4 + planted controls) for `kernel-contract` and `fitq-contract`.
pub const Set = struct {
    gpa: std.mem.Allocator,
    kernels: fq.Kernels,
    mod: cuda.Module,
    kit: mc.Kit,
    cases: [dec.entries.len]dec.Case = undefined,
    fused: [fuse.entries.len]fuse.Case = undefined,
    routed: [experts.entries.len]experts.Case = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var kernels = try fq.Kernels.load(gpu.d);
        errdefer kernels.unload();
        var mod = try cuda.Module.load(gpu.d, cuda.kernels.qwen35);
        errdefer mod.unload();
        set.* = .{
            .gpa = gpu.gpa,
            .kernels = kernels,
            .mod = mod,
            .kit = undefined,
        };
        set.kit = try mc.Kit.init(gpu.d, s, &set.kernels);
        errdefer set.kit.deinit();
        for (dec.entries, &set.cases) |e, *x| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.kernels, .entry = e };
        try fuse.cases(gpu, s, &set.kernels, &set.mod, &set.fused);
        experts.cases(gpu, &set.kit, &set.routed);
        for (&set.cases) |*x| try list.append(a, x.kernel());
        for (&set.fused) |*x| try list.append(a, x.kernel());
        for (&set.routed) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.routed) |*x| x.deinit();
        for (&set.fused) |*x| x.deinit();
        for (&set.cases) |*x| x.deinit();
        set.kit.deinit();
        set.mod.unload();
        set.kernels.unload();
        set.gpa.destroy(set);
    }
};

/// Standalone `tf-cuda-test fitq-contract`: runs every FITQ kernel and planted control through gates 1-4.
pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const set = try Set.init(gpu, s, gpu.gpa, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(gpu.gpa, list.items, 0xF17A, &t);
    std.debug.print("SUMMARY fitq {d} kernels: {d} pass gates 1-4, {d} fail; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.controls, t.caught, t.missed });
    if (t.problems() > 0) return error.TestFailed;
}
