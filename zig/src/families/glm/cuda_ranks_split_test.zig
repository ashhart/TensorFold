//! TF_GLM_KV_SPLIT, TF_GLM_KV_RANKS and TF_GLM_KV4: read from the environment, and agreed by every rank.
const std = @import("std");
const ranks = @import("cuda_ranks.zig");
const Settings = ranks.Settings;
const Fingerprint = ranks.Fingerprint;
const mismatch = ranks.mismatch;
const hashBytes = ranks.hashBytes;

fn splitOn(name: [:0]const u8) ?[]const u8 {
    return if (std.mem.eql(u8, name, "TF_GLM_KV_SPLIT")) "1" else null;
}

fn splitBad(name: [:0]const u8) ?[]const u8 {
    return if (std.mem.eql(u8, name, "TF_GLM_KV_SPLIT")) "yes" else null;
}

fn splitWord(name: [:0]const u8) ?[]const u8 {
    return if (std.mem.eql(u8, name, "TF_GLM_KV_SPLIT")) "off" else null;
}

test "TF_GLM_KV_SPLIT: off by default, 0, off, 1 or on, refused otherwise by name, and every rank must agree" {
    var problem: []const u8 = "";
    try std.testing.expectError(error.BadSetting, Settings.read(&splitBad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_KV_SPLIT: 0, off, 1 or on", problem);
    try std.testing.expect(!(try Settings.read(&splitWord, &problem)).kv_split);
    const h: [32]u8 = @splat(0);
    const unset = struct {
        fn get(_: [:0]const u8) ?[]const u8 {
            return null;
        }
    }.get;
    const all = [_]Fingerprint{
        Fingerprint.of(2, 0, try Settings.read(&unset, &problem), 8192, true, h, h, hashBytes("/m")),
        Fingerprint.of(2, 1, try Settings.read(&splitOn, &problem), 8192, true, h, h, hashBytes("/m")),
    };
    const m = mismatch(&all) orelse return error.RanksAgree; // a rank that ignores the switch would serve unsplit
    try std.testing.expectEqualStrings("kv_split", @tagName(m.field));
    try std.testing.expectEqual(@as(usize, 1), m.rank);
}

test "TF_GLM_KV_RANKS and TF_GLM_KV4: a rank alone with it is refused by its name" {
    const env = struct {
        fn off(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn kv_ranks(name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_GLM_KV_RANKS")) "1" else null;
        }
        fn kvt(name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_GLM_KV4")) "tfq4.5" else null;
        }
    };
    const odd = struct {
        fn field(comptime get: *const fn ([:0]const u8) ?[]const u8) ![]const u8 {
            var problem: []const u8 = "";
            const h: [32]u8 = @splat(0);
            const all = [_]Fingerprint{
                Fingerprint.of(3, 0, try Settings.read(&env.off, &problem), 8192, true, h, h, hashBytes("/m")),
                Fingerprint.of(3, 1, try Settings.read(get, &problem), 8192, true, h, h, hashBytes("/m")),
            };
            return @tagName((mismatch(&all) orelse return error.RanksAgree).field);
        }
    }.field;
    try std.testing.expectEqualStrings("kv_ranks", try odd(&env.kv_ranks));
    try std.testing.expectEqualStrings("kvt", try odd(&env.kvt));
    try std.testing.expectEqual(@as(usize, 360), @sizeOf(Fingerprint)); // as before: an older build sends as much, and its layout is refused
}
