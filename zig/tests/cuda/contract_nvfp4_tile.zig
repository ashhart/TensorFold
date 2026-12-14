//! K64 baseline, K32 candidates, decode waves, 1-warp CTAs, block 32 and NVFP4_NZ5: byte replacements, FP64, controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const fact = @import("contract_nvfp4_fact.zig");
pub const Group = struct {
    a: std.mem.Allocator,
    four: cuda.experts.Nvfp4Experts, // the decode kernels at 4 warps a CTA: the baseline, whatever the environment says
    one: cuda.experts.Nvfp4Experts, // at 1 warp a CTA (TF_NVFP4_DECODE_WARPS=1), under test
    tile: cuda.experts_tile.Tile,
    b32: cuda.experts32.Nvfp4b32Experts,
    b32nz: cuda.experts32.Nvfp4b32Experts, // NVFP4_NZ5's entries
    entries: [entry_kinds.len]fact.Experts,
    const kinds = std.enums.values(fact.Kind);
    const entry_kinds = kinds ++ [_]fact.Kind{ .up, .down, .control };
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, sms: usize, router: cuda.grouped.Router, kernels: *std.ArrayList(core.contract.gates.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        self.a = a;
        self.four = try cuda.experts.Nvfp4Experts.loadWarps(gpu.d, sms, 4);
        errdefer self.four.unload();
        self.one = try cuda.experts.Nvfp4Experts.loadWarps(gpu.d, sms, 1);
        errdefer self.one.unload();
        self.tile = try cuda.experts_tile.Tile.load(gpu.d, sms, .both);
        errdefer self.tile.unload();
        self.b32 = try cuda.experts32.Nvfp4b32Experts.load(gpu.d, sms, .e2m1);
        errdefer self.b32.unload();
        self.b32nz = try cuda.experts32.Nvfp4b32Experts.load(gpu.d, sms, .nz5);
        errdefer self.b32nz.unload();
        self.initEntries(gpu, stream, router);
        errdefer for (&self.entries) |*x| x.deinit();
        for (&self.entries) |*x| try kernels.append(a, try x.kernel());
        return self;
    }
    fn initEntries(self: *Group, gpu: check.Gpu, stream: cuda.Stream, router: cuda.grouped.Router) void {
        for (&self.entries, entry_kinds, 0..) |*x, kind, i| x.* = .{
            .rig = .{ .gpu = gpu, .s = stream },
            .kind = kind,
            .k = &self.four,
            .k1 = &self.one,
            .k32 = &self.b32,
            .k32nz = &self.b32nz,
            .tile = if (i >= kinds.len) &self.tile else null,
            .router = router,
        };
    }
    pub fn destroy(self: *Group) void {
        for (&self.entries) |*x| x.deinit();
        self.b32nz.unload();
        self.b32.unload();
        self.tile.unload();
        self.one.unload();
        self.four.unload();
        self.a.destroy(self);
    }
};

test "nvfp4 K32 registers gate-up, down and a shape control after all FACT kinds" {
    var group: Group = undefined;
    group.initEntries(undefined, undefined, undefined);
    for (group.entries[0..Group.kinds.len], Group.kinds) |*entry, kind| {
        try std.testing.expectEqual(kind, entry.kind);
        try std.testing.expect(entry.tile == null);
    }
    for (group.entries[Group.kinds.len..], [_]fact.Kind{ .up, .down, .control }) |*entry, kind| {
        try std.testing.expect(entry.tile == &group.tile);
        try std.testing.expectEqual(kind, entry.kind);
        const kernel = try entry.kernel();
        try std.testing.expect(if (kind == .control) kernel.control == .shapes else kernel.control == null);
    }
}
