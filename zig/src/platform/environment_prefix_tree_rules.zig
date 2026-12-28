//! The prefix_tree_cow serving ledger's opt-in rows: bookkeeping only, default off.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TENSORFOLD_PREFIX_TREE", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 books in-flight fills' shared prompt blocks on the prefix_tree_cow ledger; default 0 keeps no ledger)" },
    .{ .name = "TENSORFOLD_PREFIX_TREE_PAGES", .scope = .common, .kind = .u32, .trim = " \t", .first_digit = true, .min = 1, .forms = "a whole page count from 1 to 4294967295 (default 4096; the ledger's token-block pool)" },
};
