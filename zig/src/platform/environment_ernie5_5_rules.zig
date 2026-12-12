//! ERNIE 5.5's TF_ERNIE55_* registry rows, split from environment.zig's stock table to keep it under the 600-line cap.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_ERNIE55_L2PF", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 reads no weights into L2 beside ERNIE 5.5's gathers at two ranks)" },
    .{ .name = "TF_ERNIE55_PDL", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 launches ERNIE 5.5's decode qmmf linears plain, not dependent)" },
    .{ .name = "TF_ERNIE55_HEAD_HALVES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 runs ERNIE 5.5's greedy verify windows at two ranks through the whole head on both, with the same tokens)" },
};
