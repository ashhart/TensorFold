//! Row-store host regressions, kept separate from the storage owner.

test {
    _ = @import("active_kv_spill_test.zig");
    _ = @import("active_kv_spill_policy_test.zig");
    _ = @import("rows_forget_test.zig");
    _ = @import("handover_stores.zig");
    _ = @import("handover_bundle.zig");
    _ = @import("handover_bundle_test.zig");
    _ = @import("handover_copy.zig");
    _ = @import("rows_image.zig");
    _ = @import("rows_chain.zig");
    _ = @import("rows_file.zig");
    _ = @import("rows_write.zig").io;
    _ = @import("rows_test.zig");
    _ = @import("rows_spill_test.zig");
    _ = @import("rows_isolation_test.zig");
    _ = @import("rows_expiry_test.zig");
    _ = @import("rows_borrowed_test.zig");
    _ = @import("rows_async_test.zig");
    _ = @import("rows_close_test.zig");
    _ = @import("rows_stage_test.zig");
    _ = @import("rows_slice_test.zig");
    _ = @import("rows_capture_test.zig");
    _ = @import("rows_select_test.zig");
    _ = @import("rows_spill_safety_test.zig");
    _ = @import("rows_recall_select_test.zig");
    _ = @import("rows_serial_test.zig");
    _ = @import("rows_fallback_test.zig");
    _ = @import("rows_charge_test.zig");
    _ = @import("rows_over_test.zig");
    _ = @import("rows_pool_select_test.zig");
    _ = @import("rows_prefetch.zig");
    _ = @import("rows_prefetch_stack_test.zig");
    _ = @import("rows_refusal_test.zig");
    _ = @import("rows_reclaim_test.zig");
    _ = @import("rows_startup_fault_test.zig");
    _ = @import("rows_drop_test.zig");
    _ = @import("cache_salt_key.zig"); // and its disk test
    _ = @import("rows_restore_burst_test.zig");
    _ = @import("rows_image_note_test.zig");
    _ = @import("rows_tier_test.zig");
    _ = @import("rows_cadence_test.zig");
    _ = @import("rows_cadence_floor_test.zig");
    _ = @import("rows_cadence_audit_test.zig");
    _ = @import("rows_cadence_slice_test.zig");
    _ = @import("rows_point_test.zig");
}
