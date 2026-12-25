//! Compile-only root of the core Metal blocks' contract suites: every hook analysed, nothing run.
comptime {
    _ = &@import("metal_core_rows.zig").Suite.create;
    _ = &@import("metal_core_glue.zig").Suite.create;
    _ = &@import("metal_core_fp4.zig").Suite.create;
    _ = &@import("metal_core_sel.zig").Suite.create;
    _ = &@import("metal_page_skip.zig").Suite.create;
}
