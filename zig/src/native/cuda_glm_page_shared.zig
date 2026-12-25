//! GLM's paged prompt cuts in shared memory: with TF_KV_PAGE_SHM this machine's other servers resume them.
const std = @import("std");
const api = @import("engine_api");
const shared = api.prompt_radix.PageShared;

/// GiB of cuts this process may show, 0 where TF_KV_PAGE_SHM is unset; null for text that is not a whole number.
pub fn gib() ?u32 {
    return std.fmt.parseInt(u16, api.profile.given(.TF_KV_PAGE_SHM) orelse return 0, 10) catch null;
}

/// A --confidential server keeps its prompts to itself.
pub fn wanted(comptime F: type, share: bool, o: api.Open) bool {
    return share and !o.confidential and @import("cuda_glm_disk.zig").serves(F) and (gib() orelse 0) > 0;
}

/// Why the setting cannot be met, or null. Other families do not read it.
pub fn refusal(comptime F: type, share: bool, o: api.Open) ?[]const u8 {
    if (!@import("cuda_glm_disk.zig").serves(F)) return null;
    const n = gib() orelse return "TF_KV_PAGE_SHM takes a whole number of GiB";
    if (n == 0) return null;
    if (@import("builtin").os.tag == .windows) return "TF_KV_PAGE_SHM needs POSIX shared memory";
    if (o.confidential) return "TF_KV_PAGE_SHM shows prompts to other processes, and --confidential keeps them here: serve with one of the two";
    return if (share) null else "TF_KV_PAGE_SHM shares TF_KV_SHARE's pages: set TF_KV_SHARE too";
}

/// Opens this process's segment beside its store, in the folder that all of this user's servers use.
pub fn attach(store: *api.prompt_radix.Store, identity: api.prompt_radix.PageDisk.Identity, codec: api.prompt_radix.PageDisk.Codec) !void {
    if (@import("builtin").os.tag == .windows) return error.SharedPlatform;
    var buf: [64]u8 = undefined;
    const root = try std.fmt.bufPrint(&buf, "/dev/shm/tensorfold-{d}", .{std.c.geteuid()});
    const tier = try shared.Tier.open(store, root, identity, codec, .{ .cap = @as(u64, gib() orelse 0) << 30 });
    tier.external_restore = true;
}
