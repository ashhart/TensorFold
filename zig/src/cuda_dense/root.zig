//! The shared CUDA dense-decoder engine: a recipe's layers over paged GQA attention, lanes, draws and the host decls.
pub const recipe = @import("recipe.zig");
pub const pages = @import("pages.zig");
pub const rope = @import("rope.zig");
pub const kernels = @import("kernels.zig");
pub const bf16_weights = @import("bf16_weights.zig");
pub const model = @import("model.zig");
pub const pass = @import("pass.zig");
pub const images = @import("images.zig");
pub const draws = @import("draws.zig");
pub const backend = @import("backend.zig");
pub const native = @import("native.zig");
pub const dflash2 = @import("dflash2.zig");
pub const dflash2_ops = @import("dflash2_ops.zig");
pub const nvfp4_draft = @import("nvfp4_draft.zig");
pub const dflash2_attention = @import("dflash2_attention.zig");

pub const Native = native.Native;
pub const Pass = pass.Pass;
pub const Geometry = recipe.Geometry;
pub const check = recipe.check;

test {
    _ = recipe;
    _ = pages;
    _ = rope;
    _ = kernels;
    _ = model;
    _ = pass;
    _ = images;
    _ = draws;
    _ = @import("snapshot.zig");
    _ = backend;
    _ = native;
    _ = dflash2;
    _ = dflash2_ops;
    _ = nvfp4_draft;
    _ = dflash2_attention;
    _ = @import("dflash2_attention_test.zig");
    _ = @import("dflash2_stack_test.zig");
    _ = @import("tap_rows.zig");
    _ = @import("native_test.zig");
    _ = @import("put_test.zig");
    _ = @import("device_fail_test.zig");
    _ = @import("images_test.zig");
    _ = @import("images_lane_test.zig");
    _ = @import("dflash2_join_test.zig");
}
