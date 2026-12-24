//! #3619's default: a family takes it only where its own refusals accept the flags.
const std = @import("std");
const api = @import("engine_api");
const spill = @import("spill_default.zig");

const Family = struct {
    pub const model_type = "whole";
};

const OnlyConversations = struct {
    pub const model_type = "conv_only";
    pub const cuda_also_model_types = &.{"conv_alias"};
};

const NoDisk = struct {
    pub const model_type = "ram_only";
};

const OneRank = struct {
    pub const model_type = "one_rank";
};

const refusals = struct {
    pub fn family(comptime F: type, o: api.Open) ?[]const u8 {
        if (F == NoDisk and (o.learn != null or o.learn_conversations or o.spill != .off)) return "this family keeps no states on disk";
        if (F == OnlyConversations and o.spill != .off) return "conversations only: serve without --spill-gib";
        if (F == OneRank and o.learn_conversations and o.tp > 1) return "one rank's states on disk only";
        if (o.slide) return "--slide is refused here";
        return null;
    }
};

const registry = [_]type{ Family, OnlyConversations, NoDisk, OneRank };

test "spill default: a family keeping whole and evicted states takes the spilled shape" {
    const o: api.Open = .{ .dir = "d", .model_type = "whole" };
    try std.testing.expectEqual(spill.Shape.spilled, spill.shape(refusals, registry, o));
}

test "spill default: a family refusing evicted spill still takes conversations, by alias too" {
    const o: api.Open = .{ .dir = "d", .model_type = "conv_alias" };
    try std.testing.expectEqual(spill.Shape.conversations, spill.shape(refusals, registry, o));
}

test "spill default: a family refusing the flags takes none, so its serve is untouched" {
    const o: api.Open = .{ .dir = "d", .model_type = "ram_only" };
    try std.testing.expectEqual(spill.Shape.none, spill.shape(refusals, registry, o));
    try std.testing.expectEqual(spill.Shape.none, spill.shape(refusals, registry, .{ .dir = "d", .model_type = "unlisted" }));
}

test "spill default: a TP serve of a one-rank family takes none, as its flags refuse" {
    const o: api.Open = .{ .dir = "d", .model_type = "one_rank", .tp = 4, .rank = 1, .given = .{ .rank = true } };
    try std.testing.expectEqual(spill.Shape.none, spill.shape(refusals, registry, o));
    try std.testing.expectEqual(spill.Shape.none, spill.shape(refusals, registry, .{ .dir = "d", .model_type = "one_rank", .tp = 4 }));
    try std.testing.expectEqual(spill.Shape.spilled, spill.shape(refusals, registry, .{ .dir = "d", .model_type = "one_rank" }));
}

test "spill default: the flags' other refusals still hold when the default engages" {
    const o: api.Open = .{ .dir = "d", .model_type = "whole", .slide = true };
    try std.testing.expectEqual(spill.Shape.spilled, spill.shape(refusals, registry, o));
}

test "spill default: naming a disk flag keeps explicit semantics" {
    try std.testing.expect(spill.requested(true, false, null));
    try std.testing.expect(spill.requested(false, true, null));
    try std.testing.expect(spill.requested(false, false, 0));
    try std.testing.expect(!spill.requested(false, false, null));
}

test "spill default: the flags written match --learn-conversations and --spill-gib" {
    var o: api.Open = .{ .dir = "d", .model_type = "m" };
    spill.flags(&o, "/root", .conversations);
    try std.testing.expectEqualStrings("/root", o.learn.?);
    try std.testing.expect(o.learn_conversations and o.automatic_spill);
    try std.testing.expectEqual(api.prompt_cache.rows.Spill.off, o.spill);
    spill.flags(&o, "/root", .spilled);
    try std.testing.expectEqual(api.prompt_cache.rows.Spill.evicted, o.spill);
}

const vol = spill.volume;
const cli = @import("cli.zig");

test "spill volume: tmpfs and ramfs magics are RAM; ext4, xfs, btrfs, overlayfs and NFS are not" {
    try std.testing.expectEqual(vol.Volume.tmpfs, vol.classify(0x01021994));
    try std.testing.expectEqual(vol.Volume.ramfs, vol.classify(0x858458f6));
    try std.testing.expectEqual(vol.Volume.ramfs, vol.classify(0xffffffff_858458f6)); // a 32-bit long, sign-extended
    for ([_]u64{ 0xef53, 0x58465342, 0x9123683e, 0x794c7630, 0x6969, 0, 0x01021995, 0x1994 }) |m|
        try std.testing.expectEqual(vol.Volume.other, vol.classify(m));
    try std.testing.expect(vol.ram(.tmpfs) and vol.ram(.ramfs) and !vol.ram(.other) and !vol.ram(.unknown));
}

const Fake = struct {
    var asked: [8][]const u8 = undefined;
    var n: usize = 0;
    var store: [8][64]u8 = undefined;
    var at: []const u8 = "/srv/h"; // the nearest existing directory
    var answer: vol.Answer = .{ .magic = 0x01021994 };

    fn probe(path: [:0]const u8) vol.Answer {
        @memcpy(store[n][0..path.len], path);
        asked[n] = store[n][0..path.len];
        n += 1;
        return if (std.mem.eql(u8, path, at)) answer else .missing;
    }

    fn reset(dir: []const u8, a: vol.Answer) void {
        n = 0;
        at = dir;
        answer = a;
    }
};

test "spill volume: a spill directory not made yet takes its nearest existing ancestor's filesystem" {
    Fake.reset("/srv/h", .{ .magic = 0x01021994 });
    try std.testing.expectEqual(vol.Volume.tmpfs, vol.resolve("/srv/h/.cache/tensorfold/spilled", Fake.probe));
    const want = [_][]const u8{ "/srv/h/.cache/tensorfold/spilled", "/srv/h/.cache/tensorfold", "/srv/h/.cache", "/srv/h" };
    try std.testing.expectEqual(want.len, Fake.n);
    for (want, Fake.asked[0..Fake.n]) |w, got| try std.testing.expectEqualStrings(w, got);
    Fake.reset("/srv/h/.cache/tensorfold/spilled", .{ .magic = 0xef53 }); // made already, on ext4: one question
    try std.testing.expectEqual(vol.Volume.other, vol.resolve("/srv/h/.cache/tensorfold/spilled", Fake.probe));
    try std.testing.expectEqual(@as(usize, 1), Fake.n);
    Fake.reset("/", .{ .magic = 0x858458f6 }); // a ramfs root (initramfs)
    try std.testing.expectEqual(vol.Volume.ramfs, vol.resolve("/srv/h/.cache/tensorfold/spilled", Fake.probe));
}

test "spill volume: a failed statfs, no existing ancestor or a relative or empty root is unknown" {
    Fake.reset("/srv/h", .failed);
    try std.testing.expectEqual(vol.Volume.unknown, vol.resolve("/srv/h/.cache", Fake.probe));
    Fake.reset("/nowhere", .{ .magic = 0x01021994 });
    try std.testing.expectEqual(vol.Volume.unknown, vol.resolve("/srv/h/.cache", Fake.probe));
    try std.testing.expectEqual(vol.Volume.unknown, vol.resolve("home/.cache", Fake.probe));
    try std.testing.expectEqual(vol.Volume.unknown, vol.resolve("", Fake.probe));
}

test "spill volume: statfs on Linux reads procfs's magic, and a missing path under it walks up to /proc" {
    if (!vol.probed) return error.SkipZigTest;
    try std.testing.expectEqual(@as(u64, 0x9fa0), (vol.linuxStatfs("/proc")).magic); // PROC_SUPER_MAGIC
    try std.testing.expect(vol.linuxStatfs("/proc/tf-7447-missing/spilled") == .missing);
    try std.testing.expectEqual(vol.Volume.other, vol.of("/proc/tf-7447-missing/spilled"));
}

test "spill default: a RAM-backed default root writes no flags and says why; other volumes write them" {
    for ([_]vol.Volume{ .tmpfs, .ramfs }) |v| {
        var o: api.Open = .{ .dir = "d", .model_type = "m" };
        const line = spill.take(&o, "/root", .spilled, v).?;
        try std.testing.expect(o.learn == null and !o.learn_conversations and !o.automatic_spill and o.spill == .off);
        try std.testing.expect(std.mem.indexOf(u8, line, @tagName(v)) != null and std.mem.indexOf(u8, line, "#7447") != null);
        try std.testing.expect(std.mem.indexOfScalar(u8, line, '\n') == null);
    }
    for ([_]vol.Volume{ .other, .unknown }) |v| {
        var o: api.Open = .{ .dir = "d", .model_type = "m" };
        var want: api.Open = o;
        spill.flags(&want, "/root", .spilled);
        try std.testing.expect(spill.take(&o, "/root", .spilled, v) == null);
        try std.testing.expectEqualDeep(want, o);
    }
}

test "spill default: --prompt-cache-disk and --spill-gib name the disk themselves, so no volume check applies" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const named = try cli.parse(a, &.{ "m", "--prompt-cache-disk", "/dev/shm/cache" }, &u);
    try std.testing.expect(spill.requested(named.learn, named.learn_conversations, named.spill_gib));
    try std.testing.expect(spill.requested(false, false, 4)); // --spill-gib 4 (a native engine's flag)
    const plain = try cli.parse(a, &.{"m"}, &u);
    try std.testing.expect(!spill.requested(plain.learn, plain.learn_conversations, plain.spill_gib));
}
