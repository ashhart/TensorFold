//! Single source of truth for Qwen4 MoE Metal dispatch geometry; zero imports so any build graph can embed it.
pub const Size = struct { width: usize, height: usize = 1, depth: usize = 1 };

// Route runs one 32-lane SIMD group per row; the kernel rejects every other grid shape.
pub const routeUseGroups: bool = false;
pub const routeLanes: usize = 32;
pub fn routeThreads() Size {
    return .{ .width = routeLanes };
}
pub fn routeGrid(rows: usize) Size {
    return .{ .width = rows * routeLanes };
}

pub const mixUseGroups: bool = false;
pub fn mixThreads() Size {
    return .{ .width = 128 };
}
pub fn mixGrid(width: usize, rows: usize) Size {
    return .{ .width = width, .height = rows };
}
