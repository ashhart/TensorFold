//! The TFP6 A8 images a Vulkan bundle supplies, the prepare variants the build compiles, and the bundles' constructor.

pub const Shaders = struct {
    prepare_bf16: []align(4) const u8,
    prepare_bf16_sg: ?[]align(4) const u8 = null,
    prepare_f32: []align(4) const u8,
    prepare_f32_sg: ?[]align(4) const u8 = null,
    project_bf16: []align(4) const u8,
    project_f32: []align(4) const u8,
};

/// One tfq6_a8_prepare.comp image: its embedded bundle name, its file in a probe directory and its glslang defines.
pub const Prepare = struct { name: []const u8, file: []const u8, defines: []const []const u8 };

/// Every prepare image with its -DSUBGROUP_FOLD twin: BF16 activations by default, f32 ones under ACT_F32.
pub const prepares = [_]Prepare{
    .{ .name = "tfq6_prepare_bf16", .file = "prep-bf16.spv", .defines = &.{} },
    .{ .name = "tfq6_prepare_bf16_sg", .file = "prep-bf16-sg.spv", .defines = &.{"-DSUBGROUP_FOLD"} },
    .{ .name = "tfq6_prepare_f32", .file = "prep-f32.spv", .defines = &.{"-DACT_F32"} },
    .{ .name = "tfq6_prepare_f32_sg", .file = "prep-f32-sg.spv", .defines = &.{ "-DACT_F32", "-DSUBGROUP_FOLD" } },
};

/// An embedded bundle's operator images, both subgroup prepares included; Ops.init still picks them only when opted in.
pub fn embedded(comptime image: type) Shaders {
    return .{
        .prepare_bf16 = &image.tfq6_prepare_bf16,
        .prepare_bf16_sg = &image.tfq6_prepare_bf16_sg,
        .prepare_f32 = &image.tfq6_prepare_f32,
        .prepare_f32_sg = &image.tfq6_prepare_f32_sg,
        .project_bf16 = &image.tfq6_project_bf16,
        .project_f32 = &image.tfq6_project_f32,
    };
}
