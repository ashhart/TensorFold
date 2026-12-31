test {
    _ = @import("draft/draft.zig");
    _ = @import("draft/hybrid_verifier_test.zig");
    _ = @import("sampling_test.zig");
    _ = @import("sampling_proposal_test.zig");
    _ = @import("logprob_test.zig");
    _ = @import("logprob_lanes_test.zig");
    _ = @import("logprob_pieces_test.zig");
    _ = @import("dsv41_serve");
    _ = @import("serve_knobs_test.zig");
    _ = @import("calib_pass_test.zig");
    _ = @import("dspark_full_markov_test.zig");
}

test {
    _ = @import("draft/review_release_test.zig");
}
