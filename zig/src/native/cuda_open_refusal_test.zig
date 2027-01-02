//! A flag a registered CUDA family does not serve is refused through the production opener, never ignored.
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda.zig");
const refusals = @import("cuda_refusal.zig");
const family_memory = @import("cuda_family_memory.zig");
const ranked = @import("cuda_open.zig").ranked;

const asks = [_]api.Open{
    .{ .dir = "/missing-refusal-test-checkpoint", .model_type = "", .kv8 = true },
    .{ .dir = "/missing-refusal-test-checkpoint", .model_type = "", .prompt_int8 = true },
    .{ .dir = "/missing-refusal-test-checkpoint", .model_type = "", .loops = 2 },
    .{ .dir = "/missing-refusal-test-checkpoint", .model_type = "", .vision = .{} },
    .{ .dir = "/missing-refusal-test-checkpoint", .model_type = "", .drafter = "/missing-refusal-test-drafter" },
};

/// The registry entry `open` takes for `o` is the first whose model_type matches and whose ranks admit it.
fn takes(comptime i: usize, o: api.Open) bool {
    inline for (cuda.registry, 0..) |G, j| if (j < i and std.mem.eql(u8, o.model_type, G.model_type) and ranked(G, o)) return false;
    return true;
}

test "cuda.open refuses each flag a registered family does not serve, with that family's own reason" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    inline for (cuda.registry, 0..) |F, i| {
        var refused: usize = 0;
        for (asks) |ask| {
            var o = ask;
            o.model_type = F.model_type;
            if (comptime @hasDecl(F, "ranks")) o.tp = F.ranks;
            const f = family_memory.familyOpen(F, o);
            if (!takes(i, o) or try refusals.place(F, a, f) != null) continue;
            // backend-wide refusals come first
            const why = refusals.backend(o) orelse refusals.family(F, f) orelse continue;
            var problem: []const u8 = "";
            try std.testing.expect(try cuda.open(a, std.testing.allocator, std.testing.io, o, &problem) == null);
            try std.testing.expectEqualStrings(why, problem);
            refused += 1;
        }
        if (refused == 0) std.log.warn("{s} refused none of the flags", .{F.model_type});
        try std.testing.expect(refused > 0); // each family refuses at least one of these flags
    }
}

test "a family's own --tp reaches it, and an open without --tp reaches its model_type's family that names no ranks" {
    inline for (cuda.registry, 0..) |F, i| {
        var o: api.Open = .{ .dir = "/missing-refusal-test-checkpoint", .model_type = F.model_type };
        if (comptime @hasDecl(F, "ranks")) o.tp = F.ranks;
        if (!takes(i, o)) std.log.warn("{s} at registry index {d} is never opened", .{ F.model_type, i });
        try std.testing.expect(takes(i, o));
    }
}

test "the CUDA registry lists GLM-5.4 once, for FITQ packs, with no separate drafter" {
    var found: usize = 0;
    inline for (cuda.registry) |F| if (comptime std.mem.eql(u8, F.model_type, "glm_loop")) {
        found += 1;
        try std.testing.expect(!F.takes_drafter and F.formats.len == 1);
        try std.testing.expectEqualStrings("fitq", F.formats[0]);
    };
    try std.testing.expectEqual(@as(usize, 1), found);
}

test "cuda.open refuses each flag combination with an active Inkling 2 Semi-AR drafter before target access" {
    const t = std.testing;
    const F = @import("inkling2").native;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = F.semi_ar_test_header });
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var o: api.Open = .{ .dir = "/missing-refusal-test-checkpoint", .model_type = F.model_type, .drafter = dir };
    var problem: []const u8 = "";
    try t.expect(try cuda.open(a, t.allocator, t.io, o, &problem) == null);
    try t.expectEqualStrings("Inkling 2 Mini on CUDA does not serve SemiARBlockCausalDFlash2 drafters", problem);
    var target: F.Owned = undefined;
    target.model.dflash2_active = false;
    target.boot_pack = null;
    target.kernels.draft = null;
    target.dir = &.{};
    target.weights.c.mtp = null;
    target.model.w = &target.weights;
    try t.expectError(error.SemiARArchitectureUnsupported, F.openDrafter(t.allocator, t.io, &target, dir, 4));
    o.drafts = false;
    try t.expect(!F.refuseDrafter(t.allocator, t.io, o, &problem));
}

test "Inkling 2 Mini: --kv-cache fp8 is refused by its own reason before any read; without it nothing changes" {
    const F = @import("inkling2").native;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const o: api.Open = .{ .dir = "/missing-refusal-test-checkpoint", .model_type = F.model_type, .kv8 = true };
    const why = F.kvHostRefusal(o).?;
    try std.testing.expectStringStartsWith(why, "--kv-cache fp8: Inkling 2 Mini on CUDA keeps BF16 KV caches");
    try std.testing.expectEqualStrings(why, refusals.family(F, family_memory.familyOpen(F, o)).?);
    var problem: []const u8 = "";
    try std.testing.expect(try cuda.open(arena.allocator(), std.testing.allocator, std.testing.io, o, &problem) == null);
    try std.testing.expectEqualStrings(why, problem);
    var plain = o;
    plain.kv8 = false;
    try std.testing.expect(F.kvHostRefusal(plain) == null);
    try std.testing.expect(refusals.family(F, family_memory.familyOpen(F, plain)) == null);
}

test "full GLM's rows over its ranks: --learn-conversations is refused before any read, so the server's default store stays off" {
    const full = @import("glm_cuda").native_dsa;
    const env = @import("sys").env;
    const plain: api.Open = .{ .dir = "/missing-refusal-test-checkpoint", .model_type = full.model_type };
    var learned = plain;
    learned.learn = "/s";
    learned.learn_conversations = true;
    try std.testing.expect(refusals.family(full, learned) == null);
    try std.testing.expectEqual(@as(c_int, 0), env.setenv("TF_GLM_KV_RANKS", "1", 1));
    defer _ = env.unsetenv("TF_GLM_KV_RANKS");
    try std.testing.expectStringStartsWith(refusals.family(full, learned) orelse "", "--learn-conversations: TF_GLM_KV_RANKS");
    try std.testing.expect(refusals.family(full, plain) == null);
    try std.testing.expect(refusals.family(@import("glm_cuda").native, learned) == null); // Flash takes no such cache
}
