//! Prompt-cache Store open during CUDA Host openWith (snap_save families).
const api = @import("engine_api");
const nemotron = @import("nemotron");
const snaps = @import("cuda_snaps.zig");
const cuda_disk = @import("cuda_disk.zig");
const kv_pages = @import("cuda_kv_pool.zig");
const Allocator = @import("std").mem.Allocator;

/// Enables opt-in lossless host-RAM snapshot compression for eligible rows-capable host caches.
pub fn attachRamCompression(store: *api.prompt_cache.Store, host_ram: bool, linked_pool: bool) !bool {
    if (!host_ram or linked_pool) return false;
    return store.enableLosslessRam(.auto);
}

/// Opens h.store when the family copies prompt states. Inner errdefers clean a half-open store.
pub fn open(h: anytype, comptime F: type, gpa: Allocator, loaded: anytype, o: api.Open, a: Allocator, io: @import("std").Io, g: anytype, kernels: ?[]const u8, kept: anytype, cache: anytype, share: bool) !void {
    if (@hasDecl(F, "snap_save") and cache > 0 and !kv_pages.ownCache(loaded) and !share) {
        const pc = api.prompt_cache;
        const store = try gpa.create(pc.Store);
        errdefer gpa.destroy(store);
        // rules and budget from the family's snap_* declarations (cuda_snaps.zig)
        const image: ?*const pc.rows.Image = if (F == nemotron.native) &cuda_disk.image else if (comptime @import("cuda_glm_disk.zig").serves(F)) &@import("cuda_glm_disk.zig").image else if (comptime cuda_disk.keptDisk(F)) |K| &K.image else null;
        const copies: pc.Snapshots = .{ .ptr = loaded.target, .vtable = &snaps.Snaps(F, image).vtable };
        const force_intermediate = if (@hasDecl(F, "snap_intermediate_required")) F.snap_intermediate_required(loaded.target) else false;
        var rules = snaps.storeRulesFor(F, o.tp, @import("cuda_startup.zig").rows(F, loaded), force_intermediate);
        if (@hasDecl(F, "snap_reply_compatible")) rules.allow_decoded_reply = F.snap_reply_compatible(loaded.target);
        if (@hasDecl(F, "raw_tail_switch")) {
            const requested = try @import("sys").environment.read(bool, F.raw_tail_switch, false);
            rules.tail = requested and o.tp == 1 and !o.slide and o.drafter == null and (o.mtp_drafts orelse 0) == 0 and o.confidential_keep_seconds == 0;
        }
        store.* = pc.Store.init(gpa, copies, rules, if (@hasDecl(F, "snap_slots")) cache else try snaps.cacheBudget(F, loaded.target, cache));
        if (@hasDecl(F, "snap_link")) F.snap_link(loaded.target, store);
        errdefer {
            if (@hasDecl(F, "snap_link")) F.snap_link(loaded.target, null);
            const disk = store.disk;
            store.deinit();
            if (disk) |rows| rows.deinit();
            h.store = null;
        }
        try kv_pages.store(F, store, loaded, kept); // its snapshot slots, before a disk probe takes one
        _ = try attachRamCompression(store, kept.host and !kept.device, @hasDecl(F, "snap_link"));
        h.store = store;
        if (o.learn_conversations) if (o.learn) |root| {
            if (F == nemotron.native) try cuda_disk.attach(a, io, &g.ctx, o, root, kernels, loaded, store) else if (comptime @import("cuda_glm_disk.zig").serves(F)) try @import("cuda_glm_disk.zig").attach(a, io, &g.ctx, o, root, kernels, loaded, store);
            if (comptime cuda_disk.keptDisk(F)) |K| try cuda_disk.attachKept(K, F.model_type, a, io, &g.ctx, o, root, kernels, loaded, store);
        };
    }
}

test "cuda host store: attachRamCompression defaults off and honors rule and environment opt-ins" {
    const std = @import("std");
    const sys = @import("sys");
    const t = std.testing;
    const Stub = struct {
        fn bytes(_: *anyopaque, at: u32) u64 {
            return @as(u64, at) * 64;
        }
        fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
            return error.Unused;
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {}
        fn drop(_: *anyopaque, _: api.prompt_cache.Saved) void {}
        fn parts(_: *anyopaque, _: u32, _: *std.ArrayList(api.prompt_cache.rows.image.Part), _: Allocator) anyerror!void {}
        fn gather(_: *anyopaque, _: api.prompt_cache.Saved, _: []const api.prompt_cache.rows.image.Range, _: []u8) anyerror!void {}
        fn blank(_: *anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
            return error.Unused;
        }
        fn scatter(_: *anyopaque, _: api.prompt_cache.Saved, _: []const api.prompt_cache.rows.image.Range, _: []const u8) anyerror!void {}
    };
    const img: api.prompt_cache.rows.Image = .{ .parts = Stub.parts, .gather = Stub.gather, .blank = Stub.blank, .scatter = Stub.scatter };
    var dummy: u8 = 0;
    const copies: api.prompt_cache.Snapshots = .{
        .ptr = &dummy,
        .vtable = &.{ .bytes = Stub.bytes, .save = Stub.save, .restore = Stub.restore, .drop = Stub.drop, .rows = &img },
    };

    const env_name = "TF_KV_COMPRESS_LOSSLESS";
    const old = if (sys.getenv(env_name)) |v| try t.allocator.dupeSentinel(u8, v, 0) else null;
    defer if (old) |v| {
        _ = sys.env.setenv(env_name, v, 1);
        t.allocator.free(v);
    } else {
        _ = sys.env.unsetenv(env_name);
    };
    const Case = struct { env: ?[:0]const u8, rule: bool = false, enabled: bool = false };
    for ([_]Case{
        .{ .env = null },
        .{ .env = "0" },
        .{ .env = "1", .enabled = true },
        .{ .env = null, .rule = true, .enabled = true },
        .{ .env = "0", .rule = true },
    }) |case| {
        try t.expectEqual(@as(c_int, 0), if (case.env) |v| sys.env.setenv(env_name, v, 1) else sys.env.unsetenv(env_name));
        var store = api.prompt_cache.Store.init(t.allocator, copies, .{ .lossless_compress = case.rule }, 1 << 20);
        defer store.deinit();
        try t.expect(!try attachRamCompression(&store, false, false));
        try t.expect(!try attachRamCompression(&store, true, true));
        try t.expectEqual(case.enabled, try attachRamCompression(&store, true, false));
        try t.expectEqual(case.enabled, store.family.vtable.compressed_ram);
    }
}
