//! Test stand-in for tf-myelin's Muse Glimmer bridge: its `Config` and `BridgeFor(Host)`, no runtime.
const std = @import("std");
const api = @import("myelin_api");
const Allocator = std.mem.Allocator;
const E = Allocator.Error;

pub const Config = struct {
    on: bool = false,
    cache_dir: ?[]const u8 = null,
    no_cache: bool = false,
    model_dir: []const u8 = "",
};

pub const status = "{\"enabled\":true,\"mode\":\"myelin\",\"model\":\"muse_glimmer\"}";

pub fn BridgeFor(comptime Host: type) type {
    return struct {
        const Bridge = @This();
        gpa: Allocator,
        host: *Host,
        cfg: Config,
        steps: u32 = 0,

        pub fn attach(gpa: Allocator, _: std.Io, h: *Host, cfg: Config) !*Bridge {
            const br = try gpa.create(Bridge);
            br.* = .{ .gpa = gpa, .host = h, .cfg = cfg };
            h.host.?.myelin = .{ .api = .{ .ctx = br, .vtable = &vtable }, .has_work = hasWork, .step = step };
            return br;
        }

        pub fn deinit(br: *Bridge) void {
            br.host.host.?.myelin = null;
            br.gpa.destroy(br);
        }

        fn of(ctx: *anyopaque) *Bridge {
            return @ptrCast(@alignCast(ctx));
        }
        fn hasWork(ctx: *anyopaque) bool {
            return of(ctx).steps == 0;
        }
        fn step(ctx: *anyopaque, _: ?*anyopaque, _: *const fn (?*anyopaque) bool) bool {
            of(ctx).steps += 1;
            return true;
        }
        fn text(a: Allocator, s: []const u8) E![]u8 {
            return a.dupe(u8, s);
        }
        fn statusJson(_: *anyopaque, a: Allocator) E![]u8 {
            return text(a, status);
        }
        fn byId(_: *anyopaque, _: Allocator, _: u32) E!?[]u8 {
            return null;
        }
        fn events(_: *anyopaque, a: Allocator, _: u64, _: *u64) E![]u8 {
            return text(a, "");
        }
        fn install(_: *anyopaque, a: Allocator, _: api.MyelinInstallSpec) E![]u8 {
            return text(a, "{}");
        }
        fn target(_: *anyopaque, a: Allocator, _: u32, _: u32) E![]u8 {
            return text(a, "{}");
        }
        fn plain(_: *anyopaque, a: Allocator) E![]u8 {
            return text(a, "{}");
        }
        fn named(_: *anyopaque, a: Allocator, _: []const u8) E![]u8 {
            return text(a, "{}");
        }
        fn fuse(_: *anyopaque, a: Allocator, _: []const u8, _: u32) E![]u8 {
            return text(a, "{}");
        }
        fn pckg(_: *anyopaque, _: Allocator, _: u32, _: u32) E!?[]u8 {
            return null;
        }
        fn none(_: *anyopaque) void {}
        fn mode(_: *anyopaque, _: api.MyelinMode) void {}
        fn flag(_: *anyopaque, _: bool) void {}
        fn shape(_: *anyopaque, _: u32) void {}

        const vtable: api.MyelinApi.VTable = .{
            .status_json = statusJson,
            .source_json = byId,
            .source_open_json = byId,
            .events_sse = events,
            .install_json = install,
            .uninstall_json = target,
            .check_json = target,
            .receipts_json = plain,
            .graph_json = plain,
            .inspect_graph_json = named,
            .fuse_json = fuse,
            .export_pckg_json = pckg,
            .request_profile = none,
            .set_mode = mode,
            .set_continuous = flag,
            .rollback = shape,
            .trigger_step = none,
            .reset = flag,
        };
    };
}
