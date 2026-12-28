//! Planted controls for Ling's sparse MLA attention: one source edit each, at the gate that must report it.
const std = @import("std");
const contract = @import("contract");

pub const function = "tf_ling_mla_sparse_attend";
pub const launch = "metal ling csa " ++ function;

pub const Mutation = enum {
    none,
    inf_score,
    second_block,
    trailing_second,

    pub fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => launch,
            .inf_score => "control: metal ling csa sparse_attend, a +inf score weighs 1",
            .second_block => "control: metal ling csa sparse_attend, a pair's second block is its first",
            .trailing_second => "control: metal ling csa sparse_attend, trailing keys after an odd count are not found",
        };
    }

    pub fn gate(m: Mutation) ?contract.gates.Gate {
        return switch (m) {
            .none => null,
            .inf_score => .nonfinite,
            .second_block, .trailing_second => .shapes,
        };
    }

    const Edit = struct { from: []const u8, to: []const u8 };

    fn edit(m: Mutation) Edit {
        return switch (m) {
            .none => unreachable,
            .inf_score => .{ .from = "p = s > m ? 1.0f + (s - s) : x;", .to = "p = s > m ? 1.0f : x;" },
            .second_block => .{ .from = "top[first + 1u] : first + 1u", .to = "top[first] : first" },
            .trailing_second => .{ .from = "first + 1u == blocks ? complete", .to = "first + 1u == blocks ? 0u" },
        };
    }
};

pub fn apply(a: std.mem.Allocator, text: []const u8, m: Mutation) ![]u8 {
    if (m == .none) return a.dupe(u8, text);
    const e = m.edit();
    if (std.mem.count(u8, text, e.from) != 1) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, text, e.from, e.to);
}

test "ling sparse attention source control: each edit hits once, and the launch is registered" {
    const a = std.testing.allocator;
    const plain = @import("ling_metal").csa_indexer;
    for (std.enums.values(Mutation)) |m| {
        if (m == .none) continue;
        const edited = try apply(a, plain, m);
        defer a.free(edited);
        try std.testing.expectError(error.ControlEditMissing, apply(a, edited, m));
    }
    var launches: usize = 0;
    for (contract.registry.all_metal) |d| if (std.mem.eql(u8, d.name, launch)) {
        launches += 1;
    };
    try std.testing.expectEqual(@as(usize, 1), launches);
}
