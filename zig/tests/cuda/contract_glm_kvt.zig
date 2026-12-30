//! TF_GLM_KV4's kernels (glm_kvt.cu, glm_kvt_read.cu) under the contract: each registration and its planted control.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const check_ = @import("check.zig");
const rows = @import("contract_glm_kvt_rows.zig");
const store = @import("contract_glm_kvt_store.zig");
const read = @import("contract_glm_kvt_read.zig");

const g = core.contract.gates;
const forms = [_]read.Form{ .{ .kind = .r16, .fp32_weights = false }, .{ .kind = .r24, .fp32_weights = false }, .{ .kind = .near, .fp32_weights = false }, .{ .kind = .r16, .fp32_weights = true }, .{ .kind = .r24, .fp32_weights = true }, .{ .kind = .near, .fp32_weights = true } };
const faults = [forms.len]read.Fault{ .word, .next_head, .late, .bf16_weights, .bf16_weights, .bf16_weights };

/// The registrations, with their images loaded once.
pub const Set = struct {
    kvt: glm.kvt.Kernels,
    k: read.Kernels,
    turns: [4]rows.Turn,
    units: [2]rows.Unit,
    fits: [2]rows.Fit,
    cases: [2 * std.enums.values(store.Which).len]store.Case,
    attends: [2 * forms.len]read.Attend,
    scores: [2]read.Scores,

    const parts = .{ "turns", "units", "fits", "cases", "attends", "scores" };

    pub fn create(a: std.mem.Allocator, gpu: check_.Gpu, s: cuda.Stream, glue: *const glm.glue.Kernels, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const x = try a.create(Set);
        errdefer a.destroy(x);
        x.kvt = try .load(gpu.d);
        errdefer x.kvt.unload();
        x.k = .{ .kvt = &x.kvt, .glue = glue, .mla = try .load(gpu.d), .index = undefined };
        errdefer x.k.mla.unload();
        x.k.index = try .load(gpu.d, cuda.kernels.glm_index, .both);
        errdefer x.k.index.unload();
        const rig: @import("contract_rig.zig").Rig = .{ .gpu = gpu, .s = s };
        for (&x.turns, 0..) |*y, i| y.* = .{ .rig = rig, .k = &x.kvt, .query = i >= 2, .planted = i % 2 == 1 };
        for (&x.units, 0..) |*y, i| y.* = .{ .rig = rig, .k = &x.kvt, .planted = i == 1 };
        for (&x.fits, 0..) |*y, i| y.* = .{ .rig = rig, .k = &x.kvt, .planted = i == 1 };
        for (&x.cases, 0..) |*y, i| y.* = .{ .rig = rig, .k = &x.kvt, .which = std.enums.values(store.Which)[i / 2], .planted = i % 2 == 1 };
        for (&x.attends, 0..) |*y, i| y.* = .init(rig, &x.k, forms[i / 2], if (i % 2 == 0) .none else faults[i / 2]);
        for (&x.scores, 0..) |*y, i| y.* = .init(rig, &x.k, i == 1);
        inline for (parts) |name| for (&@field(x, name)) |*y| try kernels.append(a, y.kernel());
        return x;
    }

    pub fn destroy(x: *Set, a: std.mem.Allocator) void {
        inline for (parts) |name| for (&@field(x, name)) |*y| y.deinit();
        x.k.index.unload();
        x.k.mla.unload();
        x.kvt.unload();
        a.destroy(x);
    }
};
