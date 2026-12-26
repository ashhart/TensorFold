//! ERNIE 5.5's TF_ERNIE55_* registry rows, split from environment.zig's stock table to keep it under the 600-line cap.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_ERNIE55_BATCH_FFN", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 1, 0 disables shared DSpark verification at two ranks)" },
    .{ .name = "TF_ERNIE55_CONFIDENCE", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 1; 0 skips the DSpark draft's confidence head and leaves greedy verify rows to the depth rule's own rates, with the same tokens)" },
    .{ .name = "TF_ERNIE55_L2PF", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 1 on sm_121, 0 elsewhere; 1 prefetches a rank's next weights during short calls with a peer)" },
    .{ .name = "TF_ERNIE55_PDL", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 launches ERNIE 5.5's decode qmmf linears plain, not dependent)" },
    .{ .name = "TF_ERNIE55_HEAD_HALVES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 runs ERNIE 5.5's greedy verify windows at two ranks through the whole head on both, with the same tokens)" },
    .{ .name = "TF_ERNIE55_DRAFT_HALVES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 runs a DSpark block's head and Markov picks whole on rank 0 at two ranks, not on each rank's half of the vocabulary, with the same drafts)" },
};
