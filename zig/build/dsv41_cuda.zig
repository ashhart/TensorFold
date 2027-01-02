const std = @import("std");
const shared = @import("dsv41_shared.zig");
const units = @import("dsv41_units.zig");
pub fn runtime(b: *std.Build, target: std.Build.ResolvedTarget, images: bool) *std.Build.Module {
    return runtimeAt(b, target, .Debug, images);
}
pub fn runtimeAt(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, images: bool) *std.Build.Module {
    const options = @import("cuda_runtime.zig").kernelOptions(b, images, null);
    const cuda = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    cuda.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    cuda.addOptions("kernel_options", options);
    cuda.addImport("stagger", b.createModule(.{ .root_source_file = b.path("zig/src/core/stagger.zig"), .target = target, .optimize = optimize }));
    if (images) {
        const empty = b.addWriteFiles().add("compile-only.fatbin", "SYNTHETIC-COMPILE-ONLY");
        const all = @import("cuda.zig").kernels;
        for (all) |k| cuda.addAnonymousImport(b.fmt("fatbin_{s}", .{k.name}), .{ .root_source_file = empty });
    }
    return cuda;
}
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, file: []const u8, images: bool) *std.Build.Module {
    return moduleAt(b, target, .Debug, file, images);
}
/// `module` with the runtime, kernel and family modules at `optimize`.
pub fn moduleAt(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, file: []const u8, images: bool) *std.Build.Module {
    const cuda = runtimeAt(b, target, optimize, images);
    const opts = b.addOptions();
    opts.addOption(bool, "with_kernels", images);
    opts.addOption(u32, "family_scope", 41);
    const dk = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/kernels.zig"), .target = target, .optimize = optimize, .link_libc = true });
    dk.addImport("cuda", cuda);
    dk.addOptions("dsv41_kernel_options", opts);
    const empty = b.addWriteFiles().add("compile-only-dsv41.fatbin", "SYNTHETIC-COMPILE-ONLY");
    for (units.units ++ units.optional ++ units.release) |k| dk.addAnonymousImport(b.fmt("dsv41_fatbin_{s}", .{k.name}), .{ .root_source_file = empty });
    return assemble(b, target, optimize, file, cuda, dk);
}
/// The family's root `file` over the runtime `cuda` and kernel module `dk`, every family module at `optimize`.
pub fn assemble(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, file: []const u8, cuda: *std.Build.Module, dk: *std.Build.Module) *std.Build.Module {
    const m = shared.moduleAt(b, target, optimize, file);
    m.addImport("cuda", cuda);
    m.addImport("dsv41_kernels", dk);
    const tp = @import("tp.zig").module(b, target, optimize, cuda);
    m.addImport("tp", tp);
    m.addImport("tp_kernel", @import("tp.zig").mailboxModule(b)); // --encrypt-link's RoCE kernels (-Dtp-nvcc)
    m.addImport("fabric", b.createModule(.{
        .root_source_file = b.path("zig/src/fabric/fabric.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "verbs", .module = tp.import_table.get("verbs").? }},
    }));
    m.addImport("kv", @import("dsv41_state.zig").kvModuleAt(b, target, optimize, cuda, tp));
    @import("dsv41_draft.zig").addImportsAt(b, m, target, optimize);
    return m;
}
pub fn steps(b: *std.Build) void {
    const load_kv = b.step("test-dsv41-load-kv-host", "Boot form equality and KV plan accounting in Debug and ReleaseSafe");
    const focused = b.step("test-dsv41-load-kv-focused", "Form, pipeline ownership and KV accounting controls without network dependencies");
    inline for (.{ .debug, .safe }) |mode| {
        const suite = moduleAt(b, b.graph.host, mode, "load_kv_test.zig", false);
        const tests = b.addRunArtifact(b.addTest(.{ .root_module = suite }));
        tests.setCwd(b.path("."));
        load_kv.dependOn(&tests.step);
        const controls = b.addRunArtifact(b.addTest(.{ .root_module = suite, .filters = &.{ "parallel forms:", "load pipeline:", "boot plan", "auto KV:", "autoTokens:", "autoDiscreteTokens:" } }));
        controls.setCwd(b.path("."));
        focused.dependOn(&controls.step);
    }
    const prepared_admission = b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, "prepared_admission_test.zig", false), .filters = &.{"prepared admission:"} }));
    prepared_admission.setCwd(b.path("."));
    b.step("test-dsv41-prepared-admission-host", "Prepared pack ownership through actual CUDA admission refusals").dependOn(&prepared_admission.step);
    @import("dsv41_latent_q2.zig").steps(b);
    const real = @import("dsv41_images.zig").images(b, b.option([]const u8, "dsv41-nvcc", "Optional family nvcc compiler"), b.option([]const u8, "dsv41-fatbins", "Optional complete family prebuilt image directory"));
    _ = @import("dsv41_images.zig").module(b, b.graph.host, .Debug, runtime(b, b.graph.host, false), null);
    const check_target = b.resolveTargetQuery(.{ .cpu_arch = b.graph.host.result.cpu.arch, .os_tag = .linux, .abi = .gnu });
    const heads_check = b.addExecutable(.{ .name = "tf-dsv41-prefill-heads", .root_module = module(b, check_target, "prefill_heads_check.zig", false) });
    b.step("dsv41-prefill-heads", "Build the AOT-only padded attention comparison for Linux, never run").dependOn(&b.addInstallArtifact(heads_check, .{}).step);
    const pf_contract = b.addExecutable(.{ .name = "tf-dsv41-prefill-contract", .root_module = module(b, check_target, "prefill_contract.zig", false) });
    b.step("dsv41-prefill-contract", "Build the AOT-only prefill core contract (gates 1-4, controls) for Linux, never run").dependOn(&b.addInstallArtifact(pf_contract, .{}).step);
    const pf_contract_host = b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, "prefill_contract.zig", false) }));
    b.step("test-dsv41-prefill-contract-host", "The prefill core contract's registrations and controls without devices").dependOn(&pf_contract_host.step);
    b.step("test-dsv41-serve-line-host", "The DeepSeek start-up line names the resolved serving settings").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/serve_line.zig"), .target = b.graph.host }) })).step);
    const planner = module(b, b.graph.host, "cuda_test.zig", false);
    @import("dsv41_sampling_contract.zig").catalog(b, planner);
    b.top_level_steps.get("test-dsv41-non-bos-guard-host").?.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = planner, .filters = &.{"non-BOS CUDA:"} })).step);
    b.step("test-dsv41-bounds-host", "DeepSeek resource bounds and real wrapper controls without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = planner, .filters = &.{"DeepSeek bounds:"} })).step);
    const binding_tests = b.addRunArtifact(b.addTest(.{ .root_module = planner.import_table.get("dsv41_kernels").? }));
    const common_tests = b.addRunArtifact(b.addTest(.{ .root_module = planner.import_table.get("cuda").? }));
    const host = b.addRunArtifact(b.addTest(.{ .root_module = planner }));
    const host_step = b.step("test-dsv41-cuda-host", "DeepSeek launch plans and binding contracts without device calls");
    const chunk_keys = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/chunk_keys_test.zig"), .target = b.graph.host }) }));
    b.step("test-dsv41-chunk-keys-host", "DeepSeek prefill rows' cached keys and rings under every chunk split, faults planted").dependOn(&chunk_keys.step);
    host_step.dependOn(&chunk_keys.step);
    host_step.dependOn(&host.step);
    host_step.dependOn(&binding_tests.step);
    host_step.dependOn(&common_tests.step);
    const plans = b.step("test-dsv41-cuda-plans-host", "DeepSeek launch and binding checks without the shared socket tests");
    plans.dependOn(&host.step);
    plans.dependOn(&binding_tests.step);
    const sm_module = module(b, b.graph.host, "cuda_test.zig", true).import_table.get("dsv41_kernels").?;
    const sm_test = b.addTest(.{ .root_module = sm_module, .filters = &.{ "DeepSeek refuses pre-cluster GPUs", "DeepSeek release kernels refuse" } });
    const sm_run = b.addRunArtifact(sm_test);
    b.step("test-dsv41-sm-host", "Check SM refusal before image load with a fake driver and inert images").dependOn(&sm_run.step);
    const k16 = b.createModule(.{ .root_source_file = b.path("zig/dsv41_dense3_k16_host.zig"), .target = b.graph.host, .optimize = .Debug });
    k16.addImport("exl3_format", b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_format.zig"), .target = b.graph.host }));
    k16.addImport("exl3_prepare", b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_prepare.zig"), .target = b.graph.host }));
    const k16_run = b.addRunArtifact(b.addTest(.{ .root_module = k16 }));
    b.step("test-dsv41-dense3-k16-host", "dense3 K2=16 streaming fragments against the stored-byte EXL3 oracle, planted faults").dependOn(&k16_run.step);
    host_step.dependOn(&k16_run.step);
    const records_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/dsv41_dense3_k16_records_host.zig"), .target = b.graph.host, .optimize = .Debug });
    records_module.addImport("gpu_memory", @import("gpu_memory.zig").module(b, b.graph.host));
    const k16_records = b.addRunArtifact(b.addTest(.{ .root_module = records_module }));
    b.step("test-dsv41-dense3-k16-records-host", "Both pending registry joins and unmeasured compiler profiles").dependOn(&k16_records.step);
    host_step.dependOn(&k16_records.step);
    const forms = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_prepare.zig"), .target = b.graph.host, .optimize = .Debug }) }));
    host_step.dependOn(&forms.step);
    const coal4 = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/coal4_test.zig"), .target = b.graph.host, .optimize = .Debug }) }));
    b.step("test-dsv41-coal4-host", "Coal4 opt-in MoE coalescing: off is byte-identical, free-ride rule, grouped scatter exactness").dependOn(&coal4.step);
    host_step.dependOn(&coal4.step);
    const drem = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/drem_test.zig"), .target = b.graph.host, .optimize = .Debug }) }));
    b.step("test-dsv41-drem-host", "DREM opt-in doomed draft-row masking: off is byte-identical, kept rows commit the exact stream").dependOn(&drem.step);
    host_step.dependOn(&drem.step);
    @import("dsv41_hotbp.zig").steps(b);
    const target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu });
    const cross = b.addTest(.{ .root_module = module(b, target, "cuda_test.zig", true) });
    _ = cross.getEmittedBin();
    b.step("compile-dsv41-cuda", "Emit Linux CUDA binding bodies with synthetic nonexecuted images").dependOn(&cross.step);
    const consumers_base = module(b, target, "cuda_test.zig", true);
    const consumers = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_compile.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    });
    const cuda_mod = consumers_base.import_table.get("cuda").?;
    consumers.addImport("cuda", cuda_mod);
    consumers.addImport("core", consumers_base.import_table.get("core").?);
    consumers.addImport("diffusion_cuda", @import("diffusion_cuda.zig").module(b, target, .Debug, cuda_mod));
    consumers.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    const controls = b.addOptions();
    controls.addOption(bool, "controls", true);
    consumers.addOptions("contract_options", controls);
    consumers.addAnonymousImport("fatbin_glm_kv_ranks", .{ .root_source_file = b.addWriteFiles().add("compile-glm_kv_ranks", "SYNTHETIC-COMPILE-ONLY") });
    consumers.addAnonymousImport("fatbin_hy4_fitq2", .{ .root_source_file = b.addWriteFiles().add("compile-hy4_fitq2", "SYNTHETIC-COMPILE-ONLY") });
    consumers.addAnonymousImport("fatbin_h3", .{ .root_source_file = b.addWriteFiles().add("compile-h3", "SYNTHETIC-COMPILE-ONLY") });
    consumers.addAnonymousImport("fatbin_clef_cuda", .{ .root_source_file = b.addWriteFiles().add("compile-clef", "SYNTHETIC-COMPILE-ONLY") });
    for ([_][]const u8{ "h3_image_decoder", "h3_image_prompt", "thor_union", "thor_vl1_mask", "ling_glue", "ling_act", "nc_exl3_dense", "nc_exl3_moe_dec", "nc_exl3_moe_prefill", "nc_tp", "nc_dsa_topk_par", "nc_head_screen", "nc_vision", "muse_glimmer_vision", "muse_glimmer_dflash2" }) |n| consumers.addAnonymousImport(b.fmt("fatbin_{s}", .{n}), .{ .root_source_file = b.addWriteFiles().add(b.fmt("compile-{s}", .{n}), "SYNTHETIC-COMPILE-ONLY") });
    consumers.addAnonymousImport("fatbin_contract_controls", .{ .root_source_file = b.addWriteFiles().add("compile-controls", "SYNTHETIC-COMPILE-ONLY") });
    @import("qwen_contract.zig").q4wide(b, consumers, consumers.import_table.get("cuda").?);
    @import("cuda_contract_deepseek.zig").inert(b, consumers);
    const consumer_object = b.addObject(.{ .name = "contract-consumers", .root_module = consumers });
    _ = consumer_object.getEmittedBin();
    b.step("compile-cuda-contract-consumers", "Emit both real resource consumers with synthetic nonexecuted images").dependOn(&consumer_object.step);
    const catalog = b.addExecutable(.{ .name = "dsv41-catalog", .root_module = module(b, b.graph.host, "catalog.zig", false) });
    const record = b.addRunArtifact(catalog);
    const output = record.captureStdOut(.{});
    b.step("emit-dsv41-catalog", "Record symbol resolution without CUDA device work").dependOn(&b.addInstallFile(output, "dsv41-launches.txt").step);
    const runner_base = module(b, target, "cuda_test.zig", true);
    const runner = b.addExecutable(.{ .name = "tf-dsv41-test", .root_module = runnerModule(b, target, runner_base.import_table.get("cuda").?, runner_base.import_table.get("dsv41_kernels").?) });
    _ = runner.getEmittedBin();
    b.step("compile-dsv41-runner", "Emit the supplied device fixture runner with nonexecuted synthetic images").dependOn(&runner.step);
    const gpu = b.step("dsv41-test", "Install tf-dsv41-test for this host over the family images (-Ddsv41-nvcc or -Ddsv41-fatbins)");
    const im = real orelse return gpu.dependOn(&b.addFail("dsv41-test needs -Ddsv41-nvcc=PATH or -Ddsv41-fatbins=DIR").step);
    // the family's images only: the runner's commands launch no runtime kernels
    const cuda = runtime(b, b.graph.host, false);
    const dk = @import("dsv41_images.zig").module(b, b.graph.host, .Debug, cuda, im);
    gpu.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-dsv41-test", .root_module = runnerModule(b, b.graph.host, cuda, dk) }), .{}).step);
}

/// tests/cuda/dsv41_main.zig over `cuda` and `dk`, plus `tp` and the family's `partition.zig` for the exchanges.
fn runnerModule(b: *std.Build, target: std.Build.ResolvedTarget, cuda: *std.Build.Module, dk: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/dsv41_main.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "dsv41_kernels", .module = dk }, .{ .name = "tp", .module = @import("tp.zig").module(b, target, .Debug, cuda) }, .{ .name = "dsv41_partition", .module = shared.module(b, target, "partition.zig") } },
    });
}
