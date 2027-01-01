//! Verified equivalent-math `encoder_tag` groups synced to `utq` `equivalent_encoder_tags.json`.

const std = @import("std");
const shard = @import("shard.zig");

/// Pinned equivalent-math `encoder_tag` groups (63 tags across 3 groups from `utq` `v0.3.0` @ `60690ac1942a`).
pub const groups = [_][]const []const u8{
    &.{
        "9a943af0416e",       "ee1f8ecd311a",       "180aba4c4653",       "209d0f568086",
        "de42930961bd",       "c82de46bd64d",       "545b740d5cdf",       "692bc2f7981b",
        "c71ae8e72619",       "ccde124368bc",       "4f9c0118c5cd",       "6e17efa7f874",
        "316ed74d7ed4",       "e006d5b231b6",       "e638ad2e2aa5",       "5c606fa222bd",
        "metal_552a6ed66e88", "metal_a4b3fdc5e2e1", "metal_ca398fdde7a3", "metal_bbc4873f7c48",
        "metal_7f6ecabe7b0f", "metal_da26998b2e1f", "metal_032fbd7bdc62", "metal_54866f221b0c",
        "metal_6e11d629bb00", "metal_86db15daf1e8", "metal_ff2741e34ce0", "metal_452d3f4939cc",
        "metal_f0bc949d7842", "metal_b1d8d656b03a", "metal_8e70bdced0e9", "metal_e4d86893c880",
        "metal_d53208c42628", "metal_d471c8442241", "520f0f836785",       "metal_ed8e13288bd9",
        "a0aa7f9dfa69",       "metal_6b79057c1f5a", "237a5d4de1e0",       "metal_ce31ca634f6a",
    },
    &.{
        "06690f57d415", "3b6aa7e69e72", "ed55de902003", "7ee658cfb9d0",
        "185d710a87e2", "c05597651ee3", "757f9a13464d", "d412b4dafd5c",
        "766eb8b1dd8c", "c57f348b3c70", "137edd42b440", "bb31ea092f72",
        "512dc5aeecf7",
    },
    &.{
        "metal_9c4152df5267", "metal_70f617b78418", "metal_8aac8fe2d36d",
        "metal_e7fff7fd1eb8", "metal_5f0a3ee9b97a", "metal_ac3c37db3f10",
        "metal_f69b13c16f0c", "metal_0ba69d858c6a", "metal_c4473a6e1f7e",
        "metal_8af6e58e81e5",
    },
};

fn inGroup(tag: []const u8, group: []const []const u8) bool {
    for (group) |item| if (std.mem.eql(u8, item, tag)) return true;
    return false;
}

fn isEquivalent(items: anytype, comptime extract: anytype) bool {
    if (items.len == 0) return false;
    var first: []const u8 = "";
    var all_equal = true;
    for (items, 0..) |item, i| {
        const raw = extract(item) orelse return false;
        const tag = std.mem.trim(u8, raw, " \t\r\n");
        if (tag.len == 0) return false;
        if (i == 0) {
            first = tag;
        } else if (!std.mem.eql(u8, first, tag)) {
            all_equal = false;
        }
    }
    if (all_equal) return true;
    for (groups) |allowed| {
        var ok = true;
        for (items) |item| {
            const tag = std.mem.trim(u8, extract(item).?, " \t\r\n");
            if (!inGroup(tag, allowed)) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

/// Returns true iff every tag is non-empty and all match or share one equivalent-math group.
pub fn tagsEquivalent(tags: []const []const u8) bool {
    return isEquivalent(tags, struct {
        fn get(raw: []const u8) ?[]const u8 {
            return raw;
        }
    }.get);
}

/// Returns true iff every shard has a non-empty `encoder_tag` and all match or share one group.
pub fn equivalent(shards: []const *const shard.ShardInfo) bool {
    return isEquivalent(shards, struct {
        fn get(si: *const shard.ShardInfo) ?[]const u8 {
            return si.metadata.get("encoder_tag");
        }
    }.get);
}

test "encoder_tags: within-group mixes pass and cross-group mixes fail closed" {
    try std.testing.expectEqual(@as(usize, 3), groups.len);
    try std.testing.expectEqual(@as(usize, 40), groups[0].len);
    try std.testing.expectEqual(@as(usize, 13), groups[1].len);
    try std.testing.expectEqual(@as(usize, 10), groups[2].len);

    // Same-group equivalence across all three groups.
    try std.testing.expect(tagsEquivalent(&.{ "9a943af0416e", "metal_ce31ca634f6a" }));
    try std.testing.expect(tagsEquivalent(&.{ "c05597651ee3", "bb31ea092f72", "512dc5aeecf7" }));
    try std.testing.expect(tagsEquivalent(&.{ "metal_ac3c37db3f10", "metal_8af6e58e81e5" }));
    try std.testing.expect(tagsEquivalent(&.{ "custom_tag_x", "custom_tag_x" }));

    // Cross-group mixes must fail closed.
    try std.testing.expect(!tagsEquivalent(&.{ "9a943af0416e", "512dc5aeecf7" }));
    try std.testing.expect(!tagsEquivalent(&.{ "512dc5aeecf7", "metal_8af6e58e81e5" }));
    try std.testing.expect(!tagsEquivalent(&.{ "metal_ce31ca634f6a", "metal_8af6e58e81e5" }));
    try std.testing.expect(!tagsEquivalent(&.{ "512dc5aeecf7", "" }));
}
