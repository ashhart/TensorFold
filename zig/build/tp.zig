//! Tensor parallelism's build: Linux host tests, and on Linux the `tf-tp-test` GPU runner with the mailbox kernel.

const std = @import("std");

/// The CUDA runtime without the engine's kernels (tp only needs the driver, memory, streams and NCCL).
pub fn runtime(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const options = @import("cuda_runtime.zig").kernelOptions(b, false, null);
    const cuda = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    cuda.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    cuda.addOptions("kernel_options", options);
    cuda.addImport("stagger", b.createModule(.{ .root_source_file = b.path("zig/src/core/stagger.zig"), .target = target, .optimize = optimize }));
    return cuda;
}

/// verbs.zig as its own module; a compilation that also builds fabric.zig passes this one in (a file has one module).
pub fn verbsModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/fabric/verbs.zig"), .target = target, .optimize = optimize, .link_libc = true });
}

var tp_verbs: std.AutoHashMapUnmanaged(*std.Build.Module, *std.Build.Module) = .empty;
var tp_modules: std.AutoHashMapUnmanaged(struct { cuda: *std.Build.Module, verbs: *std.Build.Module }, *std.Build.Module) = .empty;

/// The `tp` module over `cuda` (an engine passes its own runtime module), one per cuda module; verbs for RoCE.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module) *std.Build.Module {
    const verbs = tp_verbs.getOrPut(b.allocator, cuda) catch @panic("OOM");
    if (!verbs.found_existing) verbs.value_ptr.* = verbsModule(b, target, optimize);
    return moduleWith(b, target, optimize, cuda, verbs.value_ptr.*);
}

/// Same as `module`, using a verbs module the caller already owns; one per (cuda, verbs), so families share it.
pub fn moduleWith(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, verbs: *std.Build.Module) *std.Build.Module {
    const slot = tp_modules.getOrPut(b.allocator, .{ .cuda = cuda, .verbs = verbs }) catch @panic("OOM");
    if (slot.found_existing) return slot.value_ptr.*;
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/tp/tp.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("cuda", cuda);
    m.addImport("verbs", verbs);
    slot.value_ptr.* = m;
    return m;
}

/// mailbox.cu as a fatbin: one SM for `-Dgpu`, or sm_80/86/89/120/121 and compute_90 PTX for dev builds.
fn mailboxFatbin(b: *std.Build, nvcc: []const u8, sm: ?[]const u8) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ nvcc, "-fatbin", "-O3", "-std=c++17" });
    if (sm) |arch| {
        run.addArg(b.fmt("-gencode=arch=compute_{s},code=sm_{s}", .{ arch, arch }));
    } else {
        run.addArgs(&.{ "-gencode=arch=compute_80,code=sm_80", "-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_89,code=sm_89", "-gencode=arch=compute_120,code=sm_120", "-gencode=arch=compute_121,code=sm_121", "-gencode=arch=compute_90,code=compute_90" });
    }
    run.addArg("-o");
    const out = run.addOutputFileArg("tp_mailbox.fatbin");
    run.addFileArg(b.path("zig/src/fabric/tp/mailbox.cu"));
    for ([_][]const u8{ "mailbox_common.cuh", "mailbox_ep32.cuh", "mailbox_moe_wb.cuh", "mailbox_ce.cuh", "mailbox_n.cuh", "tp_wait.cuh", "roce_device.cuh" }) |hdr| {
        _ = run.addFileInput(b.path(b.fmt("zig/src/fabric/tp/{s}", .{hdr})));
    }
    return out;
}

/// `pub const mailbox: []const u8`, the fatbin's bytes or empty.
fn kernelModule(b: *std.Build, image: ?std.Build.LazyPath) *std.Build.Module {
    const wf = b.addWriteFiles();
    if (image) |file| {
        _ = wf.addCopyFile(file, "tp_mailbox.fatbin");
        // the driver takes 8-byte aligned images (Module.load refuses others); @embedFile alone promises nothing
        return b.createModule(.{ .root_source_file = wf.add("tp_kernel.zig", "const bytes align(16) = @embedFile(\"tp_mailbox.fatbin\").*;\npub const mailbox: []const u8 = &bytes;\n") });
    }
    return b.createModule(.{ .root_source_file = wf.add("tp_kernel.zig", "pub const mailbox: []const u8 = \"\";\n") });
}

var mailbox_image: ?std.Build.LazyPath = null;
var mailbox_module: ?*std.Build.Module = null;

/// Mailbox fatbin (-Dtp-fatbin / -Dtp-nvcc / -Dnvcc), built once; null without nvcc or when sms includes sm_70.
fn mailboxImage(b: *std.Build, opts: @import("options.zig").Tp) ?std.Build.LazyPath {
    if (mailbox_image == null) {
        const cuda_opts = @import("options.zig").cuda(b);
        const nvcc = opts.nvcc orelse cuda_opts.nvcc;
        var has_sm70 = false;
        var it = std.mem.tokenizeScalar(u8, cuda_opts.sms, ',');
        while (it.next()) |tok| {
            if (std.mem.eql(u8, std.mem.trim(u8, tok, " "), "70")) has_sm70 = true;
        }
        mailbox_image = if (opts.fatbin) |p| b.graph.cwdRelativePath(p) else if (nvcc != null and !has_sm70) mailboxFatbin(b, nvcc.?, null) else null;
    }
    return mailbox_image;
}

/// Pre-configure `tp_kernel` for `-Dgpu` product builds so `mailboxModule` does not re-declare `-Dnvcc`.
pub fn configureProduct(b: *std.Build, nvcc: ?[]const u8, sm: []const u8) void {
    const sm_num = std.fmt.parseInt(u32, sm, 10) catch 0;
    mailbox_image = if (nvcc != null and sm_num >= 80) mailboxFatbin(b, nvcc.?, sm) else null;
    mailbox_module = kernelModule(b, mailbox_image);
}

/// `tp_kernel`: the mailbox fatbin's bytes (or empty), one module for every runner on RoCE.
pub fn mailboxModule(b: *std.Build) *std.Build.Module {
    if (mailbox_module) |m| return m;
    mailbox_module = kernelModule(b, mailboxImage(b, @import("options.zig").tp(b)));
    return mailbox_module.?;
}

pub fn add(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step, opts: @import("options.zig").Tp) void {
    const host = b.graph.host;
    const suite_cuda = runtime(b, host, .debug);
    const suite_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/fabric/tp/suite_host.zig"),
        .target = host,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = suite_cuda }, .{ .name = "tp", .module = module(b, host, .debug, suite_cuda) } },
    }) }));
    b.step("test-tp-suite-host", "Ring omissions reach the actual GPU suite without device work").dependOn(&suite_host.step);
    if (host.result.os.tag != .windows) {
        const fate_host = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/tp/fate_lifetime_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "cuda", .module = runtime(b, host, .debug) }} });
        b.step("test-tp-fate-host", "Failure hooks and their owners survive concurrent shutdown without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fate_host })).step);
    }
    const cli_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/tp/gpu_cli.zig"), .target = host, .optimize = optimize }) }));
    const cli_step = b.step("test-tp-cli", "TP runner command validation (no GPU)");
    cli_step.dependOn(&cli_tests.step);
    test_step.dependOn(&cli_tests.step);
    const portable = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/tp/portable_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "cuda", .module = runtime(b, host, .debug) }} });
    const test_module = if (host.result.os.tag == .linux) module(b, host, .debug, runtime(b, host, .debug)) else portable;
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = test_module }));
    @import("rank_secret_host.zig").steps(b, host, test_module);
    const tp_step = b.step("test-tp", "TP bootstrap, failure, settings and in-process transport tests");
    tp_step.dependOn(&tests.step);
    const rank_auth = b.createModule(.{ .root_source_file = b.path("zig/src/platform/rank_auth.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const rank_auth_tests = b.addRunArtifact(b.addTest(.{ .root_module = rank_auth }));
    b.step("test-rank-auth-host", "The rank links' key proof over loopback: ranks, strangers, replays and key files").dependOn(&rank_auth_tests.step);
    const rank_seal = b.createModule(.{ .root_source_file = b.path("zig/src/platform/rank_seal.zig"), .target = host, .optimize = .debug, .link_libc = true });
    b.step("test-rank-seal-host", "Rank record encryption, tamper refusal and key files without sockets").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = rank_seal })).step);
    const link_seal = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/tp/link_seal.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const link_seal_tests = b.addRunArtifact(b.addTest(.{ .root_module = link_seal }));
    b.step("test-link-seal-host", "--encrypt-link's sealed slots: round trip, tamper and replay refusal, nonces, lengths").dependOn(&link_seal_tests.step);
    tp_step.dependOn(&link_seal_tests.step);
    test_step.dependOn(&link_seal_tests.step);
    tp_step.dependOn(&rank_auth_tests.step);
    test_step.dependOn(&rank_auth_tests.step);
    tp_step.dependOn(cli_step);
    tp_step.dependOn(&suite_host.step);
    const mail = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/tp/mailbox_emulate_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "cuda", .module = runtime(b, host, .debug) }} });
    const mail_run = b.addRunArtifact(b.addTest(.{ .root_module = mail }));
    b.step("test-tp-mailbox-host", "Mailbox layout, rank-order sums and flag/epoch protocol for 2 to 8 CPU ranks").dependOn(&mail_run.step);
    if (host.result.os.tag != .linux) tp_step.dependOn(&mail_run.step);
    const multi_root = module(b, host, .debug, runtime(b, host, .debug));
    multi_root.root_source_file = b.path("zig/src/fabric/tp/roce_multi_host.zig");
    const multi = b.addRunArtifact(b.addTest(.{ .root_module = multi_root }));
    multi.has_side_effects = true;
    b.step("test-roce-multi-host", "Frozen two-rank posts and multirank fake-verbs byte and completion contracts").dependOn(&multi.step);
    tp_step.dependOn(&multi.step);
    const integration = b.addRunArtifact(b.addTest(.{ .root_module = multi_root, .filters = &.{ "relay family world:", "relay ceiling:", "relay suite:" } }));
    b.step("test-roce-integration-host", "Family world, ring-only references and exact ceiling routes without devices").dependOn(&integration.step);
    const focused = b.addRunArtifact(b.addTest(.{ .root_module = multi_root, .filters = &.{
        "relay: a held", "relay sums:", "relay: dropped", "relay: real", "relay topology:", "relay custody:", "relay probe vote:",
    } }));
    focused.has_side_effects = true;
    b.step("test-roce-relay-controls-host", "Relay custody, fault and round-once controls without devices").dependOn(&focused.step);
    const bulk_plan = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/tp/roce_bulk_plan.zig"), .target = host, .optimize = .debug });
    const bulk_plan_run = b.addRunArtifact(b.addTest(.{ .root_module = bulk_plan }));
    const bulk_cuda_run = b.addRunArtifact(b.addTest(.{ .root_module = runtime(b, host, .debug), .filters = &.{ "BulkChannel", "BulkLayout", "rank_fold" } }));
    const bulk_step = b.step("test-roce-bulk-host", "Bulk RoCE dual-HCA planner, simulator, and BulkChannel host API/ABI tests without devices");
    bulk_step.dependOn(&bulk_plan_run.step);
    bulk_step.dependOn(&bulk_cuda_run.step);
    tp_step.dependOn(&bulk_plan_run.step);
    tp_step.dependOn(&bulk_cuda_run.step);
    if (host.result.os.tag != .windows) test_step.dependOn(&multi.step);
    // the bootstrap and failure tests run over POSIX sockets: Windows checks only the Linux compile below
    if (host.result.os.tag != .windows) test_step.dependOn(&tests.step);
    const linux = b.resolveTargetQuery(.{ .cpu_arch = host.result.cpu.arch, .os_tag = .linux, .abi = .gnu });
    const check_cuda = runtime(b, linux, .debug);
    const object = b.addObject(.{ .name = "tp_host_compile", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/tp_compile.zig"),
        .target = linux,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = check_cuda }, .{ .name = "tp", .module = module(b, linux, .debug, check_cuda) } },
    }) });
    tests.step.dependOn(&object.step);
    if (host.result.os.tag == .windows) test_step.dependOn(&object.step);
    if (target.result.os.tag != .linux) return;
    const image = mailboxImage(b, opts);
    const cuda = runtime(b, target, optimize);
    const runner = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/tp/gpu_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    runner.addImport("cuda", cuda);
    runner.addImport("tp", module(b, target, optimize, cuda));
    runner.addImport("tp_kernel", mailboxModule(b));
    const exe = b.addExecutable(.{ .name = "tf-tp-test", .root_module = runner });
    if (host.result.os.tag == .linux and target.query.isNative()) {
        const cli = @import("../src/fabric/tp/gpu_cli.zig");
        for (cli.invalid) |args| {
            const check = b.addRunArtifact(exe);
            check.addArgs(args);
            check.setEnvironmentVariable("TF_TP_WORLD", "invalid");
            check.expectExitCode(2);
            check.expectStdErrEqual(cli.usage);
            cli_step.dependOn(&check.step);
            test_step.dependOn(&check.step);
        }
        if (image == null) {
            const kernel = b.addRunArtifact(exe);
            kernel.addArg("kernel");
            kernel.setEnvironmentVariable("TF_TP_WORLD", "invalid");
            kernel.expectExitCode(1);
            kernel.expectStdErrEqual("mailbox kernel 0 B\n");
            cli_step.dependOn(&kernel.step);
            test_step.dependOn(&kernel.step);
        }
    }
    b.installArtifact(exe);
    b.step("tf-tp-test", "TP on 2 to 16 GPUs: bootstrap, every collective bit-exact, graph capture, fail-fast, latency").dependOn(&b.addInstallArtifact(exe, .{}).step);
}
