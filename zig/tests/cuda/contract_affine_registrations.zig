const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const exact = @import("contract_qmmf_exact.zig");
const raw = @import("contract_affine_raw_runner.zig");

const g = core.contract.gates;

pub const Registrations = struct {
    exact_tiles: *exact.Registrations,
    raw_affine: *raw.Registration,

    pub fn create(
        a: std.mem.Allocator,
        gpu: check.Gpu,
        stream: cuda.Stream,
        lane: cuda.qmmf.Lane,
        capability: u32,
        modules: *const [10]cuda.Module,
        kernels: *std.ArrayList(g.Kernel),
    ) !*Registrations {
        const self = try a.create(Registrations);
        errdefer a.destroy(self);
        const exact_tiles = try exact.Registrations.create(a, gpu, stream, lane, capability, kernels);
        errdefer exact_tiles.destroy(a);
        const raw_affine = try raw.register(gpu, stream, modules, kernels);
        self.* = .{ .exact_tiles = exact_tiles, .raw_affine = raw_affine };
        return self;
    }

    pub fn deinit(self: *Registrations, a: std.mem.Allocator) void {
        self.raw_affine.deinit();
        self.exact_tiles.destroy(a);
        a.destroy(self);
    }
};
