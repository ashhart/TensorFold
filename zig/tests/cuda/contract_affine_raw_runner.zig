const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const raw = @import("contract_affine_raw.zig");

const g = core.contract.gates;

pub fn qualify(gpu: check.Gpu) !void {
    const release_failures_before = cuda.memory.releaseFailureCount();
    const tally = try run(gpu);
    const release_failures_after = cuda.memory.releaseFailureCount();
    if (release_failures_after != release_failures_before) {
        std.debug.print("FAIL lfm2-moe-host-offload: tracked CUDA allocation-release count changed from {d} to {d}\n", .{ release_failures_before, release_failures_after });
        return error.RawContractAllocationReleaseFailed;
    }
    if (tally.kernels != 2 or tally.passed != 2 or tally.failed != 0 or tally.controls != 2 or tally.caught != 2 or tally.missed != 0)
        return error.RawAffineContractFailed;
    std.debug.print("SUMMARY CUDA LFM2 raw affine: {d}/{d} kernels passed, {d}/{d} shifted-pointer controls caught red, 0 failures; exit=0\n", .{ tally.passed, tally.kernels, tally.caught, tally.controls });
}

pub const Registration = struct {
    allocator: std.mem.Allocator,
    general: raw.General = .{},

    pub fn deinit(self: *Registration) void {
        self.general.deinit();
        self.allocator.destroy(self);
    }
};

pub fn register(gpu: check.Gpu, stream: cuda.Stream, modules: *const [10]cuda.Module, kernels: *std.ArrayList(g.Kernel)) !*Registration {
    const a = gpu.gpa;
    const registration = try a.create(Registration);
    registration.* = .{ .allocator = a };
    errdefer a.destroy(registration);
    errdefer registration.general.deinit();
    const capability = try gpu.ctx.capability();
    const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
    try registration.general.init(gpu, stream, modules[8], modules[9], modules[4], sms, capability == 121);
    try registration.general.append(a, kernels);
    return registration;
}

fn run(gpu: check.Gpu) !g.Tally {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.affine8);
    defer mod.unload();
    var prefill_mod = try cuda.Module.load(gpu.d, cuda.kernels.affine_prefill);
    defer prefill_mod.unload();
    var pack_mod = try cuda.Module.load(gpu.d, cuda.kernels.affine4_pack);
    defer pack_mod.unload();
    const capability = try gpu.ctx.capability();
    const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
    var general: raw.General = .{};
    try general.init(gpu, stream, mod, prefill_mod, pack_mod, sms, capability == 121);
    defer general.deinit();
    if (general.len != raw.entries.len) return error.MappedRawContractsUnavailable;
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    try general.append(gpu.gpa, &kernels);
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, kernels.items, 0x5075_6a8, &tally);
    return tally;
}
