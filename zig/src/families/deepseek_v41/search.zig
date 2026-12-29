//! How a decode window orders its index search and what runs beside it: two switches, the same bytes always.

const std = @import("std");
const block = @import("block.zig");
const late = @import("search_late.zig");
const env = @import("sys").environment;

const log = std.log.scoped(.dsv41);

pub const Late = late.Late;
/// side: the head weights (ix_wp) stay on the early branch; main: they follow the query.
pub const ReindexFirst = enum(u8) { off, side, main };

pub const Settings = struct {
    /// TF_DSV41_REINDEX_FIRST: a layer that searches older keys takes its query on main, in front of wq_b
    reindex_first: ReindexFirst = .off,
    /// TF_DSV41_L2PF_O_LATE: where a search layer's O prefetch leaves (search_late.zig)
    late: late.Late = .off,
    /// Whether any switch is on: only then the ranks compare them, and only then a program can differ.
    pub fn any(s: Settings) bool {
        return !std.meta.eql(s, Settings{});
    }

    /// The boot frame both ranks compare while a switch is on: "DSV4SRCH", every value hashed.
    pub fn wire(s: Settings) [2]i64 {
        var h = std.hash.Wyhash.init(184);
        inline for (comptime std.meta.fieldNames(Settings)) |name| {
            h.update(name);
            var text: [64]u8 = undefined;
            h.update(std.fmt.bufPrint(&text, "={any};", .{@field(s, name)}) catch unreachable);
        }
        return .{ 0x4453563453524348, @bitCast(h.final()) };
    }
};

/// Set once at startup (cuda_model.zig), after both ranks agreed; outside block.Options, which names sessions.
pub var set: Settings = .{};

pub fn read() !Settings {
    var s: Settings = .{};
    s.reindex_first = @fromBackingInt(@intCast(try env.read(u8, "TF_DSV41_REINDEX_FIRST", 0)));
    s.late = @fromBackingInt(@intCast(try env.read(u8, "TF_DSV41_L2PF_O_LATE", 0)));
    return s;
}

/// Before the buffer plan: a switch that cannot act here is turned off, with the reason; what acts is logged.
pub fn install(o: block.Options, l2pf: bool) void {
    const branches: ?[]const u8 = if (o.front_stage) "a front stage hands its layers on" else if (!o.branches) "it needs TF_DSV41_BRANCHES=1" else null;
    if (set.reindex_first != .off) {
        say(o.rank, "REINDEX_FIRST", branches, "layers that search older keys: the query on main in front of wq_b, the head weights on the {s}", .{if (set.reindex_first == .side) "early branch" else "main stream behind it"});
        if (branches != null) set.reindex_first = .off;
    }
    if (set.late != .off) {
        const why: ?[]const u8 = branches orelse if (!l2pf) "it needs TF_DSV41_L2PF=1" else null;
        say(o.rank, "L2PF_O_LATE", why, "prefetch after search scores ({t})", .{set.late});
        if (why != null) set.late = .off;
    }
}

fn say(rank: u32, comptime name: []const u8, why: ?[]const u8, comptime does: []const u8, args: anytype) void {
    if (rank != 0 or @import("builtin").is_test) return;
    if (why) |x| log.warn("search: TF_DSV41_" ++ name ++ " has no effect, {s}", .{x}) else log.info("search: " ++ does ++ " (TF_DSV41_" ++ name ++ ")", args);
}
