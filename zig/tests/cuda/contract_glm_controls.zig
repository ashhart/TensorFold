//! Real GLM launches with planted page-table or sparse physical-row mismatches, and TF_GLM_KV_HOST's gather kernels.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const check = @import("check.zig");
const g = @import("core").contract.gates;
const Set = @import("contract_glm_regions.zig").Set;
const kv_host = @import("contract_glm_kv_host.zig");
const loop = @import("contract_glm_loop.zig");
const attend = @import("contract_glm_loop_attend.zig");
const kv_ranks = @import("contract_glm_kv_ranks.zig");
const key_ranks = @import("contract_glm_key_ranks.zig");
const kvt = @import("contract_glm_kvt.zig");

pub const Controls = struct {
    sets: [2]Set, // on interleaved pages, then on TF_GLM_KV_SPLIT's two regions (each launch given the other's table)
    ops: ?cuda.Module, // glm_ops: TF_GLM_KV_HOST's gather kernels and their controls (null: the page cases alone)
    kvh: ?*kv_host.Set = null,
    loop: ?*loop.Set = null, // GLM-5.4's key lists and gate, with their two controls
    attend: ?*attend.Set = null, // its second cycle's attention, with four more
    kvr: ?*kv_ranks.Set = null, // TF_GLM_KV_RANKS' kernels and their controls
    keys: ?*key_ranks.Set = null, // TF_GLM_KV4's: its index keys over the ranks, then its rows and what reads them
    kvt: ?*kvt.Set = null,
    a: ?std.mem.Allocator = null,
    regions: ?*Set = null, // TF_GLM_KV_SPLIT's eight cases on two regions, unplanted, made by append first
    f: glm.glue.Kernels,
    tokens: cuda.Function,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, f: glm.glue.Kernels, tokens: cuda.Function, ops: ?cuda.Module) Controls {
        return .{ .sets = .{ Set.init(gpu, s, f, tokens, false, true), Set.init(gpu, s, f, tokens, true, true) }, .ops = ops, .f = f, .tokens = tokens };
    }

    pub fn deinit(self: *Controls) void {
        for (&self.sets) |*x| x.deinit();
        if (self.attend) |x| x.destroy(self.a.?);
        if (self.kvr) |x| x.destroy(self.a.?);
        if (self.keys) |x| x.destroy(self.a.?);
        if (self.kvt) |x| x.destroy(self.a.?);
        if (self.loop) |x| x.destroy(self.a.?);
        if (self.kvh) |k| k.destroy(self.a.?);
        if (self.regions) |r| r.destroy(self.a.?);
    }

    pub fn append(self: *Controls, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !void {
        self.a = a;
        self.regions = try Set.create(a, self.sets[0].lat.rig.gpu, self.sets[0].lat.rig.s, self.f, self.tokens, kernels);
        for (&self.sets) |*x| try x.append(a, kernels);
        const ops = self.ops orelse return;
        self.kvh = try kv_host.Set.create(a, self.sets[0].lat.rig.gpu, self.sets[0].lat.rig.s, ops, kernels);
        self.loop = try loop.Set.create(a, self.sets[0].lat.rig.gpu, self.sets[0].lat.rig.s, ops, kernels);
        self.attend = try attend.Set.create(a, .{ .gpu = self.sets[0].lat.rig.gpu, .s = self.sets[0].lat.rig.s }, self.f, ops, kernels);
        self.kvr = try kv_ranks.Set.create(a, self.sets[0].lat.rig.gpu, self.sets[0].lat.rig.s, kernels);
        self.keys = try key_ranks.Set.create(a, self.sets[0].lat.rig.gpu, self.sets[0].lat.rig.s, kernels);
        self.kvt = try kvt.Set.create(a, self.sets[0].lat.rig.gpu, self.sets[0].lat.rig.s, &self.f, kernels);
    }
};
