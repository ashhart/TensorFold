//! Prompt-cache Store open during CUDA Host openWith (snap_save families).
const api = @import("engine_api");
const nemotron = @import("nemotron");
const snaps = @import("cuda_snaps.zig");
const cuda_disk = @import("cuda_disk.zig");
const kv_pages = @import("cuda_kv_pool.zig");
const Allocator = @import("std").mem.Allocator;

/// Opens h.store when the family copies prompt states. Inner errdefers clean a half-open store.
pub fn open(h: anytype, comptime F: type, gpa: Allocator, loaded: anytype, o: api.Open, a: Allocator, io: @import("std").Io, g: anytype, kernels: ?[]const u8, kept: anytype, cache: anytype, share: bool) !void {
    if (@hasDecl(F, "snap_save") and cache > 0 and !kv_pages.ownCache(loaded) and !share) {
        const pc = api.prompt_cache;
        const store = try gpa.create(pc.Store);
        errdefer gpa.destroy(store);
        // rules and budget from the family's snap_* declarations (cuda_snaps.zig)
        const image: ?*const pc.rows.Image = if (F == nemotron.native) &cuda_disk.image else if (comptime @import("cuda_glm_disk.zig").serves(F)) &@import("cuda_glm_disk.zig").image else if (comptime cuda_disk.keptDisk(F)) |K| &K.image else null;
        const copies: pc.Snapshots = .{ .ptr = loaded.target, .vtable = &snaps.Snaps(F, image).vtable };
        var rules = snaps.storeRules(F, o.tp, @import("cuda_startup.zig").rows(F, loaded));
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
        h.store = store;
        if (o.learn_conversations) if (o.learn) |root| {
            if (F == nemotron.native) try cuda_disk.attach(a, io, &g.ctx, o, root, kernels, loaded, store) else if (comptime @import("cuda_glm_disk.zig").serves(F)) try @import("cuda_glm_disk.zig").attach(a, io, &g.ctx, o, root, kernels, loaded, store);
            if (comptime cuda_disk.keptDisk(F)) |K| try cuda_disk.attachKept(K, F.model_type, a, io, &g.ctx, o, root, kernels, loaded, store);
        };
    }
}
