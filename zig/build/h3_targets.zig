const std = @import("std");
pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, sources: *std.Build.Module, test_step: *std.Build.Step) void {
    // H3 video VAE decoder/encoder CLIs (our fork's h3-vae-zig work)
    const h3_kernels = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/h3/kernels.zig") });
    const h3_core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    h3_core.addImport("core", h3_core); // self-import: checkpoint_metal.zig reads @import("core").safetensors
    const ckpt_metal_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/checkpoint_metal.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = h3_core }, .{ .name = "kernel_sources", .module = sources } } });
    const frags_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/frags.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });

    const h3_vae_video_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/h3/vae_video.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core", .module = h3_core },
            .{ .name = "frags", .module = frags_mod },
            .{ .name = "checkpoint_metal", .module = ckpt_metal_mod },
            .{ .name = "h3_kernels", .module = h3_kernels },
            .{ .name = "kernel_sources", .module = sources },
        },
    });
    const vae_video_config = b.addRunArtifact(b.addTest(.{ .root_module = h3_vae_video_mod, .filters = &.{"video vae config:"} }));
    b.step("test-h3-vae-video-config", "The video VAE config admission against the published MiniMax-H3 fixture, and every difference refused").dependOn(&vae_video_config.step);
    test_step.dependOn(&vae_video_config.step);
    const h3_vae_decode = b.addExecutable(.{ .name = "tf-h3-vae-decode", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/h3_vae_decode.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "vae", .module = h3_vae_video_mod },
        },
    }) });
    b.step("tf-h3-vae-decode", "The H3 video VAE decoder against the render latents: frames to RGB").dependOn(&b.addInstallArtifact(h3_vae_decode, .{}).step);

    const h3_audio = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/vae_audio.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "core", .module = h3_core }, .{ .name = "checkpoint_metal", .module = ckpt_metal_mod } } });
    const h3_audio_decode = b.addExecutable(.{ .name = "tf-h3-audio-decode", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/h3_audio_decode.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "vae_audio", .module = h3_audio },
        },
    }) });
    b.step("tf-h3-audio-decode", "The H3 audio VAE BigVGAN decoder: latents to WAV").dependOn(&b.addInstallArtifact(h3_audio_decode, .{}).step);

    const h3_vae_encode = b.addExecutable(.{ .name = "tf-h3-vae-encode", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/h3_vae_encode.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "vae_encoder", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/h3/vae_encoder.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "metal", .module = metal },
                },
            }) },
            .{ .name = "metal", .module = metal },
            .{ .name = "vae", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/h3/vae_video.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "metal", .module = metal },
                    .{ .name = "core", .module = h3_core },
                    .{ .name = "frags", .module = frags_mod },
                    .{ .name = "checkpoint_metal", .module = ckpt_metal_mod },
                    .{ .name = "h3_kernels", .module = h3_kernels },
                    .{ .name = "kernel_sources", .module = sources },
                },
            }) },
        },
    }) });
    b.step("tf-h3-vae-encode", "The H3 video VAE CNN encoder: frames to latent moments").dependOn(&b.addInstallArtifact(h3_vae_encode, .{}).step);

    const h3_media = b.addExecutable(.{ .name = "tf-h3-media", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/h3_media.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "vae", .module = h3_vae_video_mod },
            .{ .name = "vae_audio", .module = h3_audio },
        },
    }) });
    b.step("tf-h3-media", "The H3 rows-to-media decoder: DiT rows to RGB frames plus stereo WAV").dependOn(&b.addInstallArtifact(h3_media, .{}).step);
}
