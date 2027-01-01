//! Optional CUDA family MongrelKV controller binding for native Host startup.
const std = @import("std");
const api = @import("engine_api");

/// Bind `F`'s native MongrelKV stage/drop hooks into a `MongrelKvController`, or null when unsupported.
pub fn controller(comptime F: type, comptime Host: type, h: *Host) ?api.MongrelKvController {
    if (comptime !(@hasDecl(F, "mongrelKvStage") and @hasDecl(F, "mongrelKvDrop") and @hasDecl(F, "mongrel_kv_arch"))) {
        return null;
    }
    if (h.served.held != null or h.served.source != null) return null;
    if (comptime @hasDecl(F, "mongrelKvSupported")) {
        if (!F.mongrelKvSupported(h.family)) return null;
    }
    const Wrap = struct {
        fn stage(p: *anyopaque, page: *const api.mongrelkv.StagedPage) anyerror!api.MemorySnapHandle {
            const x = Host.bind(p);
            const r = try F.mongrelKvStage(x.family, page);
            return .{ .saved = r.saved, .at = r.at };
        }
        fn stageSlice(
            p: *anyopaque,
            page: *const api.mongrelkv.StagedPage,
            base_saved: *anyopaque,
            plan: api.mongrelkv.MkkvOverlapPlan,
        ) anyerror!api.MemorySnapHandle {
            const x = Host.bind(p);
            const r = try F.mongrelKvStageSlice(x.family, page, base_saved, plan);
            return .{ .saved = r.saved, .at = r.at };
        }
        fn drop(p: *anyopaque, saved: *anyopaque) void {
            const x = Host.bind(p);
            F.mongrelKvDrop(x.family, saved);
        }
    };
    return .{
        .ctx = h,
        .arch = F.mongrel_kv_arch,
        .stageAndBuild = Wrap.stage,
        .stageAndBuildSlice = if (comptime @hasDecl(F, "mongrelKvStageSlice")) Wrap.stageSlice else null,
        .dropSnap = Wrap.drop,
    };
}

test "mongrelkv: CUDA controller gates honestly on external drafter and family support" {
    const FakeFamily = struct {
        supported: bool = true,
        pub const mongrel_kv_arch: api.mongrelkv.EngineArch = .gemma4;
        pub fn mongrelKvSupported(p: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(p));
            return self.supported;
        }
        pub fn mongrelKvStage(_: *anyopaque, _: *const api.mongrelkv.StagedPage) anyerror!api.MemorySnapHandle {
            return error.UnsupportedArchitecture;
        }
        pub fn mongrelKvDrop(_: *anyopaque, _: *anyopaque) void {}
    };
    const FakeHost = struct {
        family: *anyopaque,
        served: struct {
            held: ?*anyopaque = null,
            source: ?api.DraftSources.Named = null,
        } = .{},
        pub fn bind(p: *anyopaque) *@This() {
            return @ptrCast(@alignCast(p));
        }
    };
    var fam: FakeFamily = .{};
    var host: FakeHost = .{ .family = &fam };
    try std.testing.expect(controller(FakeFamily, FakeHost, &host) != null);

    fam.supported = false;
    try std.testing.expect(controller(FakeFamily, FakeHost, &host) == null);

    fam.supported = true;
    var dummy_held: u8 = 0;
    host.served.held = &dummy_held;
    try std.testing.expect(controller(FakeFamily, FakeHost, &host) == null);

    host.served.held = null;
    host.served.source = .{ .kind = "LiLiCorr", .name = "draft" };
    try std.testing.expect(controller(FakeFamily, FakeHost, &host) == null);
}
