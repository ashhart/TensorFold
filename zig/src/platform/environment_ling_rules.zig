//! Ling's settings: the TP ranks in their original startup-table position, then the attention opt-in.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_LING_RANK", .scope = .cuda, .kind = .u32, .max = 1, .forms = "0 or 1 (this rank of TF_LING_WORLD)" },
    .{ .name = "TF_LING_WORLD", .scope = .cuda, .kind = .u32, .min = 1, .max = 2, .forms = "1 or 2 (Ling's ranks)" },
    .{ .name = "TF_LING_MLA_FAST", .scope = .cuda, .kind = .flag, .forms = "0 or 1" },
};
