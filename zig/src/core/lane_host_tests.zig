//! The lane host retains both landed and series lifecycle regressions.

test {
    _ = @import("lane_host_test.zig");
    _ = @import("lane_rounds_test.zig");
    _ = @import("lane_halt_test.zig");
    _ = @import("lane_host_end_test.zig");
    _ = @import("lane_host_score_test.zig");
    _ = @import("lane_host_step_borrow_test.zig");
    _ = @import("lane_host_admit_borrow_test.zig");
    _ = @import("lane_host_lend_test.zig");
    _ = @import("lane_review_test.zig");
    _ = @import("lane_init_test.zig");
    _ = @import("lane_failure_review_test.zig");
    _ = @import("lane_host_first_test.zig");
    _ = @import("lane_host_prefix_join_test.zig");
}

test {
    _ = @import("lane_host_score_exit_test.zig");
    _ = @import("lane_host_score_stress_test.zig");
    _ = @import("lane_host_grammar_test.zig");
}

test {
    _ = @import("lane_host_interior_test.zig");
    _ = @import("lane_host_gpu_seconds_test.zig");
}

test {
    _ = @import("memory_pressure_test.zig");
    _ = @import("lane_host_pressure_test.zig");
}

test {
    _ = @import("lane_activity_test.zig");
    _ = @import("lane_remote_test.zig");
    _ = @import("lane_remote_keep_test.zig");
    _ = @import("lane_remote_provenance_test.zig");
    _ = @import("lane_remote_cut_test.zig");
    _ = @import("lane_export_cancel_test.zig");
    _ = @import("lane_host_flush_test.zig");
    _ = @import("lane_trace.zig");
    _ = @import("lane_host_decode_share_test.zig");
    _ = @import("lane_host_srpt.zig");
    _ = @import("lane_host_env.zig");
    _ = @import("lane_host_frame_test.zig");
    _ = @import("lane_host_fetch.zig");
    _ = @import("lane_host_cache_queue_test.zig");
    _ = @import("rows_flush_retain_test.zig");
}

test {
    _ = @import("lane_host_live_chunk_test.zig");
    _ = @import("lane_memory_test.zig");
    _ = @import("lane_wait_reason_test.zig");
    _ = @import("wait_reason.zig");
}
