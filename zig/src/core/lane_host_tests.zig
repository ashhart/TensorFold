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
    _ = @import("lane_host_mem_governor_test.zig");
}

test {
    _ = @import("lane_activity_test.zig");
    _ = @import("lane_host_flush_test.zig");
    _ = @import("lane_host_shared_test.zig");
    _ = @import("rows_flush_retain_test.zig");
    _ = @import("rows_others_test.zig");
    _ = @import("lane_stall.zig");
}

test {
    _ = @import("lane_host_live_chunk_test.zig");
    _ = @import("lane_memory_test.zig");
    _ = @import("lane_wait_reason_test.zig");
    _ = @import("wait_reason.zig");
    _ = @import("lane_remote_test.zig");
    _ = @import("lane_remote_keep_test.zig");
    _ = @import("lane_remote_provenance_test.zig");
    _ = @import("lane_remote_cut_test.zig");
    _ = @import("lane_remote_salt_test.zig");
    _ = @import("lane_remote_room_test.zig");
}

test {
    _ = @import("lane_host_scope_test.zig");
    _ = @import("lane_host_scope_read_test.zig");
}

test {
    _ = @import("lane_host_backend_why_test.zig");
    _ = @import("lane_host_idle_warm_test.zig");
    _ = @import("lane_host_held_warm_test.zig");
    _ = @import("lane_host_warm_cache_test.zig");
    _ = @import("lane_host_phase_test.zig");
    _ = @import("lane_host_cancel_oom_test.zig");
    _ = @import("agent_loop/wiring_test.zig");
    _ = @import("agent_loop/prefix_tree_ledger_test.zig");
    _ = @import("agent_loop/agent_loop_test.zig");
    _ = @import("agent_loop/scheduling_test.zig");
}
