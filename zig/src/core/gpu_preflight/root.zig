//! GPU preflight: PCIe tensor-parallel host checks, the VRAM limit planner and the autotune scratch arena.
pub const pcie_check = @import("pcie_check.zig");
pub const vram_budget = @import("vram_budget.zig");
pub const scratch_arena = @import("scratch_arena.zig");

test {
    _ = pcie_check;
    _ = vram_budget;
    _ = scratch_arena;
    _ = @import("gpu_preflight_test.zig");
    _ = @import("pcie_cmdline_test.zig");
}
