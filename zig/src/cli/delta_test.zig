//! `delta` end to end in a temporary folder: packs made and applied, models found in the cache, and the refusals.
const std = @import("std");
const builtin = @import("builtin");
const delta = @import("delta.zig");
const locks = @import("sys").folder_lock;
const tfdelta = @import("tfdelta");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const t = std.testing;
const io = t.io;

const shard = "model.safetensors";
const table = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[128],\"data_offsets\":[0,256]}}";
const Weights = [8 + table.len + 256]u8;
const rev_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const rev_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

/// A weight file with one tensor. `flip` changes bits of its last byte.
fn weights(flip: u8) Weights {
    var out: Weights = undefined;
    std.mem.writeInt(u64, out[0..8], table.len, .little);
    @memcpy(out[8..][0..table.len], table);
    for (out[8 + table.len ..], 0..) |*byte, i| byte.* = @truncate((i *% 167) ^ (i >> 3) | 1);
    out[out.len - 1] ^= flip;
    return out;
}

/// The models `old` and `new` in a temporary folder, and what the last command printed.
const Case = struct {
    a: Allocator,
    tmp: t.TmpDir,
    base: []const u8,
    env: std.process.Environ.Map,
    out: []const u8 = "",
    err: []const u8 = "",

    fn init(a: Allocator) !Case {
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        var c: Case = .{ .a = a, .tmp = tmp, .base = try tmp.dir.realPathFileAlloc(io, ".", a), .env = .init(a) };
        try c.env.put("HF_HUB_CACHE", try c.path("/hub"));
        try c.model("old", 0);
        try c.model("new", 0x80);
        try c.write("new/added.txt", "new file\n");
        return c;
    }

    fn model(c: *Case, folder: []const u8, flip: u8) !void {
        try c.write(try c.join(folder, "config.json"), "{}\n");
        try c.write(try c.join(folder, shard), &weights(flip));
    }

    fn join(c: *Case, folder: []const u8, name: []const u8) ![]const u8 {
        return std.mem.concat(c.a, u8, &.{ folder, "/", name });
    }

    fn path(c: *Case, rel: []const u8) ![]const u8 {
        return std.mem.concat(c.a, u8, &.{ c.base, rel });
    }

    fn write(c: *Case, rel: []const u8, data: []const u8) !void {
        if (std.fs.path.dirname(rel)) |folder| try c.tmp.dir.createDirPath(io, folder);
        try c.tmp.dir.writeFile(io, .{ .sub_path = rel, .data = data });
    }

    fn read(c: *Case, rel: []const u8) ![]const u8 {
        return c.tmp.dir.readFileAlloc(io, rel, c.a, .limited(1 << 20));
    }

    fn digest(c: *Case, rel: []const u8) !tfdelta.Digest {
        const dir = try c.tmp.dir.openDir(io, rel, .{});
        defer dir.close(io);
        return tfdelta.digestOf(t.allocator, io, dir);
    }

    /// Runs one command and returns its exit code. A word that starts with '/' is a path in the temporary folder.
    fn run(c: *Case, words: []const []const u8) !u8 {
        const args = try c.a.alloc([]const u8, words.len);
        for (args, words) |*arg, word| arg.* = if (word.len > 0 and word[0] == '/') try c.path(word) else word;
        var out: Io.Writer.Allocating = .init(c.a);
        var err: Io.Writer.Allocating = .init(c.a);
        const code = try delta.run(t.allocator, io, &out.writer, &err.writer, &c.env, args);
        c.out = out.written();
        c.err = err.written();
        return code;
    }

    /// The JSON a command printed on one line.
    fn json(c: *Case) !std.json.ObjectMap {
        try t.expectEqual(1, std.mem.count(u8, c.out, "\n"));
        return (try std.json.parseFromSliceLeaky(std.json.Value, c.a, c.out, .{})).object;
    }

    /// The command fails with `code` and a sentence with `text`, as JSON and as text, and leaves no file behind.
    fn refused(c: *Case, code: []const u8, text: []const u8, words: []const []const u8) !void {
        errdefer std.debug.print("not refused with {s}: {s}{s}\n", .{ code, c.out, c.err });
        const before = try c.listing();
        try t.expectEqual(1, try c.run(try std.mem.concat(c.a, []const u8, &.{ words, &.{"--json"} })));
        const said = try c.json();
        const sentence = said.get("error").?.string;
        try t.expect(!said.get("ok").?.bool);
        try t.expectEqualStrings(code, said.get("code").?.string);
        try has(sentence, text);
        try t.expectEqual(1, try c.run(words));
        try t.expectEqualStrings("", c.out);
        try has(c.err, sentence);
        try t.expectEqualStrings(before, try c.listing());
    }

    /// Every name in the temporary folder, hidden ones too.
    fn listing(c: *Case) ![]const u8 {
        const dir = try c.tmp.dir.openDir(io, ".", .{ .iterate = true });
        defer dir.close(io);
        var names: std.ArrayList([]const u8) = .empty;
        var it = dir.iterate();
        while (try it.next(io)) |entry| try names.append(c.a, try std.mem.concat(c.a, u8, &.{ entry.name, "\n" }));
        std.mem.sort([]const u8, names.items, {}, struct {
            fn less(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.less);
        return std.mem.concat(c.a, u8, names.items);
    }

    fn deinit(c: *Case) void {
        c.tmp.cleanup();
    }
};

fn has(text: []const u8, part: []const u8) !void {
    if (std.mem.indexOf(u8, text, part) != null) return;
    std.debug.print("missing \"{s}\" in:\n{s}\n", .{ part, text });
    return error.TestExpectedText;
}

test "a pack builds the new model beside the old one, and both commands agree on its digest" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try Case.init(arena.allocator());
    defer c.deinit();
    const old = try c.digest("old");
    const new = std.fmt.bytesToHex(try c.digest("new"), .lower);

    try t.expectEqual(0, try c.run(&.{ "diff", "/old", "/new", "-o", "/rev2.tfdelta", "--json" }));
    const made = try c.json();
    try t.expect(made.get("ok").?.bool);
    try t.expectEqualStrings(&new, made.get("target_sha256").?.string);
    try t.expectEqualStrings(&std.fmt.bytesToHex(old, .lower), made.get("source_sha256").?.string);
    try t.expectEqual((try c.read("rev2.tfdelta")).len, @as(usize, @intCast(made.get("pack_bytes").?.integer)));
    try t.expectEqual(1, made.get("patched").?.object.get("ops").?.integer);
    try t.expectEqual(0, made.get("missing_weight_files").?.integer);

    try t.expectEqual(0, try c.run(&.{ "apply", "/old", "/rev2.tfdelta", "--expect", &new, "--out", "/built", "--json" }));
    const built = try c.json();
    try t.expectEqualStrings(&new, built.get("target_sha256").?.string);
    try t.expect(built.get("expected").?.bool);
    try t.expectEqual(3, built.get("files").?.integer);
    const got = std.fmt.bytesToHex(try c.digest("built"), .lower);
    try t.expectEqualStrings(&new, &got);
    const kept = try c.digest("old");
    try t.expectEqualSlices(u8, &old, &kept);
    try t.expectEqualStrings("built\nnew\nold\nrev2.tfdelta\n", try c.listing());
}

test "the text shows what travels, both digests, and how to build the model" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try Case.init(arena.allocator());
    defer c.deinit();
    const old = std.fmt.bytesToHex(try c.digest("old"), .lower);
    const new = std.fmt.bytesToHex(try c.digest("new"), .lower);
    const wants = [_][]const u8{
        \\wrote BASE/rev2.tfdelta: 777B for a model of 335B
        \\               parts       model        pack
        \\  unchanged        2         70B          0B
        \\  patched          1        256B          8B
        \\  new              1          9B         13B
        \\digest of BASE/old: OLD
        \\digest of BASE/new: NEW
        \\to build it: tensorfold delta apply BASE/old BASE/rev2.tfdelta -o NEW --expect NEW
        \\
        ,
        \\built BASE/built: 335B, every file checked (3)
        \\digest of BASE/built: NEW
        \\checked against the pack's own digest, which rules out damage but not a swapped pack; --expect takes a digest you trust
        \\
    };
    const runs = [_][]const []const u8{
        &.{ "diff", "/old", "/new", "-o", "/rev2.tfdelta" },
        &.{ "apply", "/old", "/rev2.tfdelta", "-o", "/built" },
    };
    for (runs, wants) |words, want| {
        try t.expectEqual(0, try c.run(words));
        var text = try std.mem.replaceOwned(u8, c.a, want, "-o NEW", "-o TARGET");
        for ([_][2][]const u8{ .{ "BASE", c.base }, .{ "OLD", &old }, .{ "NEW", &new }, .{ "TARGET", "NEW" } }) |change| {
            text = try std.mem.replaceOwned(u8, c.a, text, change[0], change[1]);
        }
        try t.expectEqualStrings(text, c.out);
    }
}

test "a model the pack does not start from is refused by the file at fault" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try Case.init(arena.allocator());
    defer c.deinit();
    const apply = [_][]const u8{ "apply", "/old", "/rev2.tfdelta", "-o", "/built" };
    const start = std.fmt.bytesToHex(try c.digest("old"), .lower);
    try t.expectEqual(0, try c.run(&.{ "diff", "/old", "/new", "-o", "/rev2.tfdelta" }));
    try c.write("old/" ++ shard, &weights(1));
    try c.refused("WrongBase", "its " ++ shard ++ " is missing or differs", &apply);
    try has(c.err, &start);
    try c.write("old/" ++ shard, &weights(0));
    try c.tmp.dir.deleteFile(io, "old/config.json");
    try c.refused("WrongBase", "its config.json is missing", &apply);
    try c.write("old/config.json", "{}\n");
    // The pack makes `new`, so a digest from elsewhere that names another model stops it.
    const expecting = try std.mem.concat(c.a, []const u8, &.{ &apply, &.{ "--expect", &start } });
    try c.refused("WrongTarget", "not the one --expect names", expecting);
    try t.expectEqual(0, try c.run(&apply));
}

test "a pack that is missing, damaged or no pack is refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try Case.init(arena.allocator());
    defer c.deinit();
    try t.expectEqual(0, try c.run(&.{ "diff", "/old", "/new", "-o", "/rev2.tfdelta" }));
    const whole = try c.read("rev2.tfdelta");
    const newer = try c.a.dupe(u8, whole);
    newer[8] = 2;
    // The first payload byte: opening the pack does not read it, building does.
    const damaged = try c.a.dupe(u8, whole);
    damaged[128] ^= 1;
    const packs = [_]struct { ?[]const u8, []const u8, []const u8 }{
        .{ null, "FileNotFound", "there is no pack" },
        .{ "not a pack", "NotDeltaPack", "is not a .tfdelta pack" },
        .{ newer, "UnsupportedPackVersion", "newer format" },
        .{ damaged, "CorruptPack", "is damaged" },
        .{ whole[0 .. whole.len - 1], "CorruptPack", "is damaged" },
    };
    for (packs) |pack| {
        const bytes, const code, const text = pack;
        if (bytes) |data| try c.write("bad.tfdelta", data);
        try c.refused(code, text, &.{ "apply", "/old", "/bad.tfdelta", "-o", "/built" });
    }
}

test "nothing already there is replaced, and a leftover is named" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try Case.init(arena.allocator());
    defer c.deinit();
    const diff = [_][]const u8{ "diff", "/old", "/new", "-o", "/rev2.tfdelta" };
    try t.expectEqual(0, try c.run(&diff));
    const pack = try c.read("rev2.tfdelta");
    try c.refused("DestinationExists", "rev2.tfdelta is already there", &diff);
    try t.expectEqualStrings(pack, try c.read("rev2.tfdelta"));
    try c.write("built/mine.txt", "mine");
    try c.refused("DestinationExists", "built is already there", &.{ "apply", "/old", "/rev2.tfdelta", "-o", "/built" });
    try t.expectEqualStrings("mine", try c.read("built/mine.txt"));
    try c.write(".next.partial/config.json", "{}");
    try c.refused("StagingExists", "/.next.partial is there", &.{ "apply", "/old", "/rev2.tfdelta", "-o", "/next/" });
    try t.expectEqualStrings("{}", try c.read(".next.partial/config.json"));

    // A result inside a model would change that model.
    try c.write("old/sub/a.txt", "a");
    const old = try c.digest("old");
    for ([_][]const u8{ "/old/p.tfdelta", "/old/sub/p.tfdelta", "/new/p.tfdelta" }) |out| {
        try c.refused("OutputInsideModel", "would land inside the model", &.{ "diff", "/old", "/new", "-o", out });
    }
    const after = try c.digest("old");
    try t.expectEqualSlices(u8, &old, &after);
    // A folder beside the model may start with the model's name.
    try c.tmp.dir.createDirPath(io, "old-packs");
    try t.expectEqual(0, try c.run(&.{ "diff", "/old", "/new", "-o", "/old-packs/p.tfdelta" }));
    try c.refused("UnsupportedPath", "plain, visible name", &.{ "diff", "/old", "/new", "-o", "/.hidden" });
    try c.refused("FileNotFound", "/none for the result cannot be opened", &.{ "diff", "/old", "/new", "-o", "/none/p.tfdelta" });
}

test "a model id finds its cached snapshot, and one that is not cached is refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try Case.init(arena.allocator());
    defer c.deinit();
    const cached = "hub/models--Org--Flash/";
    try c.model(cached ++ "snapshots/" ++ rev_a, 0);
    try c.model(cached ++ "snapshots/" ++ rev_b, 0x40);
    try c.write(cached ++ "refs/main", rev_a);
    try t.expectEqual(0, try c.run(&.{ "diff", "Org/Flash", "Org/Flash@" ++ rev_b, "-o", "/rev2.tfdelta", "--json" }));
    const made = try c.json();
    for ([_][]const u8{ "source_sha256", "target_sha256" }, [_][]const u8{ rev_a, rev_b }) |key, revision| {
        const want = std.fmt.bytesToHex(try c.digest(try c.join(cached ++ "snapshots", revision)), .lower);
        try t.expectEqualStrings(&want, made.get(key).?.string);
    }
    try t.expectEqual(0, try c.run(&.{ "apply", "Org/Flash@main", "/rev2.tfdelta", "-o", "/built", "--json" }));
    try t.expect(!(try c.json()).get("expected").?.bool);
    for ([_][]const u8{ "Org/Other", "Org/Flash@dev" }) |named| {
        try c.refused("FileNotFound", try std.mem.concat(c.a, u8, &.{ "tensorfold pull ", named }), &.{ "diff", named, "/new", "-o", "/p.tfdelta" });
    }
    try c.refused("FileNotFound", "there is no folder", &.{ "diff", "/gone", "/new", "-o", "/p.tfdelta" });
    try c.refused("FileNotFound", "there is no folder", &.{ "diff", "Org/Flash@../x", "/new", "-o", "/p.tfdelta" });
}

test "a model being changed is refused, and other readers are not in the way" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try Case.init(arena.allocator());
    defer c.deinit();
    const diff = [_][]const u8{ "diff", "/old", "/new", "-o", "/rev2.tfdelta" };
    for ([_][]const u8{ "/old", "/new" }) |folder| {
        const writer = try locks.hold(c.a, try c.path(folder), true);
        defer writer.release();
        try c.refused("Busy", "is changing", &diff);
    }
    const reader = try locks.hold(c.a, try c.path("/old"), false);
    defer reader.release();
    try t.expectEqual(0, try c.run(&diff));
    // The command let go of both folders.
    const writer = try locks.hold(c.a, try c.path("/new"), true);
    writer.release();
}

test "a folder no pack can hold is refused by the name at fault" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try Case.init(arena.allocator());
    defer c.deinit();
    const diff = [_][]const u8{ "diff", "/old", "/new", "-o", "/rev2.tfdelta" };
    try c.write("new/sub/na\u{ef}ve.txt", "");
    try c.refused("UnsupportedPath", "sub/na\u{ef}ve.txt", &diff);
    try c.tmp.dir.deleteTree(io, "new/sub");
    try c.write("old/" ++ shard ++ ".tensorfold-rollback", "");
    try c.refused("UnsupportedPath", "tensorfold slide rollback", &diff);
    try c.tmp.dir.createDirPath(io, "empty");
    try c.refused("EmptyCheckpoint", "holds no files", &.{ "diff", "/new", "/empty", "-o", "/rev2.tfdelta" });
    try c.refused("NotDir", "is a file", &.{ "diff", "/old/" ++ shard, "/new", "-o", "/rev2.tfdelta" });
    // Windows has no such names, and lets only some accounts create links.
    if (builtin.os.tag == .windows) return;
    try c.write("new/\x1b[2J", "");
    try c.refused("UnsupportedPath", "\\x1b[2J.", &.{ "diff", "/new", "/new", "-o", "/rev2.tfdelta" });
    try c.tmp.dir.deleteFile(io, "new/\x1b[2J");
    try c.tmp.dir.symLink(io, "../old", "new/linked", .{ .is_directory = true });
    try c.refused("UnsupportedEntry", "holds linked", &.{ "diff", "/new", "/new", "-o", "/rev2.tfdelta" });
}

test "weight files that are missing or cut short are pointed out" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var c = try Case.init(arena.allocator());
    defer c.deinit();
    const map = "{\"weight_map\":{\"a\":\"" ++ shard ++ "\",\"b\":\"x.safetensors\",\"c\":\"x.safetensors\",\"d\":\"y.safetensors\"}}";
    try c.write("new/model.safetensors.index.json", map);
    try c.write("new/cut.safetensors", "\xff");
    try t.expectEqual(0, try c.run(&.{ "diff", "/old", "/new", "-o", "/rev2.tfdelta" }));
    try has(c.err, "new lacks 2 of the weight files its index names");
    try has(c.out, "as when a copy stops early: 1\n");
    // An index that does not read is a file like any other.
    for ([_][]const u8{ map, "{" }, [_]i64{ 2, 0 }, [_][]const u8{ "/rev3.tfdelta", "/rev4.tfdelta" }) |index, missing, out| {
        try c.write("new/model.safetensors.index.json", index);
        try t.expectEqual(0, try c.run(&.{ "diff", "/old", "/new", "-o", out, "--json" }));
        const said = try c.json();
        try t.expectEqual(missing, said.get("missing_weight_files").?.integer);
        try t.expectEqual(1, said.get("unreadable_weight_files").?.integer);
    }
}

test "words are taken in any order, and wrong ones are explained" {
    var why: delta.Refusal = .{};
    const digest: [64]u8 = @splat('C');
    const letters: [64]u8 = @splat('z');
    const apply = delta.parseArgs(&.{ "apply", "-o=NEW", "OLD", "--json", "P", "--expect=sha256:" ++ digest }, &why).?.apply;
    try t.expectEqualStrings("OLD", apply.old);
    try t.expectEqualStrings("P", apply.pack);
    try t.expectEqualStrings("NEW", apply.out);
    try t.expectEqualSlices(u8, &@as(tfdelta.Digest, @splat(0xcc)), &apply.expect.?);
    try t.expect(apply.json);
    const diff = delta.parseArgs(&.{ "diff", "A", "--out", "P", "B" }, &why).?.diff;
    try t.expectEqualStrings("A", diff.old);
    try t.expectEqualStrings("B", diff.new);
    try t.expectEqualStrings("P", diff.out);
    try t.expect(!diff.json);
    try t.expect(delta.parseArgs(&.{ "diff", "A", "-h" }, &why).? == .help);

    const wrong = [_]struct { []const []const u8, []const u8 }{
        .{ &.{}, "diff or apply comes first" },
        .{ &.{"patch"}, "patch is neither diff nor apply" },
        .{ &.{ "diff", "A", "-o", "P" }, "diff takes two models, OLD and NEW" },
        .{ &.{ "apply", "A", "-o", "B" }, "apply takes the model OLD and a pack" },
        .{ &.{ "diff", "A", "B", "C", "-o", "P" }, "C is one path too many" },
        .{ &.{ "diff", "A", "B" }, "-o says where the pack goes" },
        .{ &.{ "apply", "A", "P" }, "-o says where the new model goes" },
        .{ &.{ "diff", "A", "B", "-o" }, "-o takes a path" },
        .{ &.{ "diff", "A", "B", "-o", "--json" }, "-o takes a path" },
        .{ &.{ "diff", "A", "B", "-o", "P", "--out=Q" }, "-o is given twice" },
        .{ &.{ "diff", "A", "B", "-o", "P", "--expect", &digest }, "--expect belongs to apply" },
        .{ &.{ "apply", "A", "P", "-o", "B", "--expect", "2c" }, "2c is no SHA-256 digest: --expect takes 64 hex digits" },
        .{ &.{ "apply", "A", "P", "-o", "B", "--expect", &letters }, "zz is no SHA-256 digest: --expect takes 64 hex digits" },
        .{ &.{ "apply", "A", "P", "-o", "B", "--expect", &digest, "--expect", &digest }, "--expect is given twice" },
        .{ &.{ "diff", "A", "B", "-o", "P", "--output", "Q" }, "--output is not an option of tensorfold delta" },
        .{ &.{ "diff", "", "B", "-o", "P" }, "a path is empty" },
    };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    for (wrong) |case| {
        const words, const text = case;
        var out: Io.Writer.Allocating = .init(arena.allocator());
        var err: Io.Writer.Allocating = .init(arena.allocator());
        try t.expectEqual(2, try delta.run(t.allocator, io, &out.writer, &err.writer, null, words));
        try t.expectEqualStrings("", out.written());
        try has(err.written(), text);
        try has(err.written(), delta.usage);
    }
    var out: Io.Writer.Allocating = .init(arena.allocator());
    var err: Io.Writer.Allocating = .init(arena.allocator());
    try t.expectEqual(0, try delta.run(t.allocator, io, &out.writer, &err.writer, null, &.{"--help"}));
    try t.expectEqualStrings(delta.usage, out.written());
}
