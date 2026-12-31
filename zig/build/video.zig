//! libtfvideo: video input's optional runtime library (tf_video.c over the static FFmpeg build_ffmpeg.sh installs).

const std = @import("std");

/// The FFmpeg release the decoder is written and checked against (its frames against PyAV's).
pub const pinned = "9.0.2";

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, host_tests: *std.Build.Step) void {
    const encode = b.step(
        "test-video-encode-host",
        "Pure-Zig y4m out and the incremental libtfvideo RGB24 encoder, with no FFmpeg build or device",
    );
    const y4m_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/y4m_test.zig"),
        .target = b.graph.host,
    }) });
    encode.dependOn(&b.addRunArtifact(y4m_tests).step);
    const enc_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tfvideo_enc_test.zig"),
        .target = b.graph.host,
        .link_libc = true,
    }) });
    encode.dependOn(&b.addRunArtifact(enc_tests).step);
    host_tests.dependOn(encode);
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/video_library.zig"),
        .target = b.graph.host,
        .link_libc = true,
    }) });
    const run = b.addRunArtifact(tests);
    b.step("test-video-library-host", "Video candidate order with a recording opener, without real libraries").dependOn(&run.step);
    host_tests.dependOn(&run.step);
    const seek_mod = b.createModule(.{ .target = b.graph.host, .link_libc = true });
    seek_mod.addCSourceFile(.{ .file = b.path("zig/tests/mem_seek_test.c"), .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined" } });
    const seek = b.addExecutable(.{ .name = "tf-mem-seek-test", .root_module = seek_mod });
    const seek_run = b.addRunArtifact(seek);
    b.step("test-video-memory-seek-host", "Checked FFmpeg memory seeks at signed integer extremes").dependOn(&seek_run.step);
    host_tests.dependOn(&seek_run.step);
    const cross = b.step("check-video-layout-linux", "Compile the Linux video probe and stub without execution");
    const exports = b.step("check-video-exports-linux", "Link a planted Linux stub as `video` links; read its exports");
    inline for (.{ .aarch64, .x86_64 }) |arch| {
        const linux = b.resolveTargetQuery(.{ .cpu_arch = arch, .os_tag = .linux, .abi = .gnu });
        const probe = layoutProbe(b, linux);
        _ = probe.getEmittedBin();
        cross.dependOn(&probe.step);
        const stub = b.createModule(.{ .target = linux, .link_libc = true });
        stub.addCSourceFile(.{ .file = b.path("zig/tests/tfvideo_stub.c"), .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" } });
        const lib = b.addLibrary(.{ .name = "tfvideo", .linkage = .dynamic, .root_module = stub });
        _ = lib.getEmittedBin();
        cross.dependOn(&lib.step);
        const planted = b.createModule(.{ .target = linux, .link_libc = true });
        for ([_][]const u8{ "zig/tests/tfvideo_stub.c", "zig/tests/tfvideo_planted.c" }) |c|
            planted.addCSourceFile(.{ .file = b.path(c), .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" } });
        const scripted = b.addLibrary(.{ .name = "tfvideo", .linkage = .dynamic, .root_module = planted });
        scripted.link_gc_sections = false;
        exportOnlyTfVideo(b, scripted);
        const check = b.addSystemCommand(&.{ "python3", "tools/zig/check_tfvideo_exports.py" });
        check.addArtifactArg(scripted);
        exports.dependOn(&check.step);
    }
    if (b.graph.host.result.os.tag == .linux) {
        const layout = b.addSystemCommand(&.{ "python3", "tools/zig/test_tfvideo_layout.py", "--probe" });
        layout.addArtifactArg(layoutProbe(b, b.graph.host));
        b.step("test-video-layout-linux", "Temporary bin/lib layout with an owned stub, no FFmpeg or GPU").dependOn(&layout.step);
    }
    const step = b.step(
        "video",
        "libtfvideo (video input) over FFmpeg " ++ pinned ++ ": -Dffmpeg=PREFIX from tools/zig/build_ffmpeg.sh",
    );
    const prefix = b.option(
        []const u8,
        "ffmpeg",
        "A static FFmpeg " ++ pinned ++ " install (tools/zig/build_ffmpeg.sh PREFIX), for `zig build video`",
    ) orelse {
        step.dependOn(&b.addFail("zig build video needs -Dffmpeg=PREFIX: " ++
            "tools/zig/build_ffmpeg.sh PREFIX builds FFmpeg " ++ pinned ++ " there").step);
        return;
    };
    const root: std.Build.LazyPath = .{ .cwd_relative = prefix };
    const mod = b.createModule(.{ .target = target, .optimize = .ReleaseFast, .link_libc = true });
    mod.addIncludePath(root.path(b, "include"));
    mod.addCSourceFile(.{ .file = b.path("zig/src/video/tf_video.c"), .flags = &.{ "-std=c11", "-Wall" } });
    mod.addCSourceFile(.{ .file = b.path("zig/src/video/tf_video_av.c"), .flags = &.{ "-std=c11", "-Wall" } });
    for ([_][]const u8{
        "libavformat.a",
        "libavcodec.a",
        "libswscale.a",
        "libavutil.a",
    }) |a| mod.addObjectFile(root.path(b, b.pathJoin(&.{ "lib", a })));
    if (!linkEncoderLibs(b, mod, step, prefix)) return;
    mod.linkSystemLibrary("m", .{});
    const lib = b.addLibrary(.{ .name = "tfvideo", .linkage = .dynamic, .root_module = mod });
    exportOnlyTfVideo(b, lib);
    step.dependOn(&b.addInstallArtifact(lib, .{ .dest_dir = .{ .override = .{ .custom = "native/lib" } } }).step);
}

/// The external codecs a static FFmpeg archive leaves to the final link, named one a line in the prefix manifest.
fn linkEncoderLibs(b: *std.Build, mod: *std.Build.Module, step: *std.Build.Step, prefix: []const u8) bool {
    const list = b.pathJoin(&.{ prefix, "lib", "tfvideo-encoders.txt" });
    const text = std.Io.Dir.cwd().readFileAlloc(b.graph.io, list, b.allocator, .limited(4096)) catch return true;
    var names = std.mem.tokenizeAny(u8, text, " \t\r\n");
    while (names.next()) |name| {
        const flags = switch (b.runFallible(&.{ "pkg-config", "--libs", "--static", name }, .{ .stderr_behavior = .ignore })) {
            .success => |out| out,
            else => {
                step.dependOn(&b.addFail(b.fmt(
                    "zig build video: FFmpeg at {s} carries {s} but pkg-config cannot find it; install its dev package or rebuild FFmpeg without it",
                    .{ prefix, name },
                )).step);
                return false;
            },
        };
        var words = std.mem.tokenizeAny(u8, flags, " \t\r\n");
        while (words.next()) |word| {
            if (std.mem.startsWith(u8, word, "-l")) {
                mod.linkSystemLibrary(word[2..], .{});
            } else if (std.mem.startsWith(u8, word, "-L")) {
                mod.addLibraryPath(.{ .cwd_relative = word[2..] });
            }
        }
    }
    return true;
}

fn layoutProbe(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Step.Compile {
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/tfvideo_layout.zig"), .target = target, .link_libc = true });
    root.addImport("tfvideo", b.createModule(.{ .root_source_file = b.path("zig/src/core/tfvideo.zig"), .target = target, .link_libc = true }));
    return b.addExecutable(.{ .name = "tfvideo-layout", .root_module = root });
}

/// ELF exports only tf_video_*: FFmpeg's x86_64 assembly then reaches its C tables PC-relative inside the library.
fn exportOnlyTfVideo(b: *std.Build, lib: *std.Build.Step.Compile) void {
    if (lib.rootModuleTarget().ofmt != .elf) return;
    lib.setVersionScript(b.addWriteFiles().add("tfvideo.map", "{ global: tf_video_*; local: *; };\n"));
}
