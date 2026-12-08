//! fn_qsa_select_cl (a cluster of CTAs a row) against the same sort-based oracle as fn_qsa_select, and a control.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const g = @import("core").contract.gates;
const qsa_k = @import("contract_qsa_select.zig");

/// Packed and padded scores, then the packed launch one row short (red at gate 3).
pub const Set = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    tests: [3]qsa_k.Select = undefined,
    n: usize = 0,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a, .mod = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_batch) };
        errdefer self.mod.unload();
        if (try gpu.d.currentCapability() < 90) {
            std.debug.print("N/A  fn_qsa_select_cl: clusters need sm_90 or later\n", .{});
            return self;
        }
        const f = try self.mod.function("fn_qsa_select_cl");
        for (&self.tests, 0..) |*t, i| t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .padded = i == 1, .cluster = 8, .short = i == 2 };
        self.n = self.tests.len;
        errdefer for (self.tests[0..self.n]) |*t| t.deinit();
        for (self.tests[0..self.n]) |*t| try list.append(a, t.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (self.tests[0..self.n]) |*t| t.deinit();
        self.mod.unload();
        self.a.destroy(self);
    }
};
