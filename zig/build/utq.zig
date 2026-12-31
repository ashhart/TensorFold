//! CPU-only UTQ inspection and conformance targets.

const std = @import("std");

const fixture_dir = "zig/tests/fixtures/utq_v1";

const tracked_fixtures = [_][]const u8{
    "luts.bin",
    "luts.sha256",
    "manifest.json",
    "negative/neg_bpw_x2_1.safetensors",
    "negative/neg_bpw_x2_13.safetensors",
    "negative/neg_bpw_x2_17.safetensors",
    "negative/neg_bpw_x2_mismatch.safetensors",
    "negative/neg_broken_signs_alias.safetensors",
    "negative/neg_codebook_map_conflict.safetensors",
    "negative/neg_invalid_abi_flags/model-utq-L000.safetensors",
    "negative/neg_invalid_abi_flags/model.safetensors.index.json",
    "negative/neg_invalid_abi_flags/utq_config.json",
    "negative/neg_invalid_pair_r2_cb1.safetensors",
    "negative/neg_invalid_pair_r2_cb2.safetensors",
    "negative/neg_invalid_pair_r5_cb2.safetensors",
    "negative/neg_min_reader_version_99/model-utq-L000.safetensors",
    "negative/neg_min_reader_version_99/model.safetensors.index.json",
    "negative/neg_min_reader_version_99/utq_config.json",
    "negative/neg_orig_shape_oob.safetensors",
    "negative/neg_path_traversal/model-utq-L000.safetensors",
    "negative/neg_path_traversal/model.safetensors.index.json",
    "negative/neg_path_traversal/utq_config.json",
    "negative/neg_shard_min_reader_version_99.safetensors",
    "negative/neg_shard_unknown_required_feature.safetensors",
    "negative/neg_signs_alias_wrong_dtype.safetensors",
    "negative/neg_truncated_payload.safetensors",
    "negative/neg_unknown_cb_id.safetensors",
    "negative/neg_unknown_required_feature/model-utq-L000.safetensors",
    "negative/neg_unknown_required_feature/model.safetensors.index.json",
    "negative/neg_unknown_required_feature/utq_config.json",
    "positive/edge_embedding_tied.json",
    "positive/edge_embedding_tied.safetensors",
    "positive/edge_moe_e4.json",
    "positive/edge_moe_e4.safetensors",
    "positive/edge_padded_orig_shape.json",
    "positive/edge_padded_orig_shape.safetensors",
    "positive/edge_signs_alias_pair.json",
    "positive/edge_signs_alias_pair.safetensors",
    "positive/edge_unaligned_reader.json",
    "positive/edge_unaligned_reader.safetensors",
    "positive/pair_cb0_r02.json",
    "positive/pair_cb0_r02.safetensors",
    "positive/pair_cb0_r03.json",
    "positive/pair_cb0_r03.safetensors",
    "positive/pair_cb0_r04.json",
    "positive/pair_cb0_r04.safetensors",
    "positive/pair_cb0_r05.json",
    "positive/pair_cb0_r05.safetensors",
    "positive/pair_cb0_r06.json",
    "positive/pair_cb0_r06.safetensors",
    "positive/pair_cb0_r07.json",
    "positive/pair_cb0_r07.safetensors",
    "positive/pair_cb1_r08.json",
    "positive/pair_cb1_r08.safetensors",
    "positive/pair_cb1_r09.json",
    "positive/pair_cb1_r09.safetensors",
    "positive/pair_cb1_r10.json",
    "positive/pair_cb1_r10.safetensors",
    "positive/pair_cb1_r11.json",
    "positive/pair_cb1_r11.safetensors",
    "positive/pair_cb1_r12.json",
    "positive/pair_cb1_r12.safetensors",
    "positive/pair_cb1_r13.json",
    "positive/pair_cb1_r13.safetensors",
    "positive/pair_cb1_r14.json",
    "positive/pair_cb1_r14.safetensors",
    "positive/pair_cb1_r15.json",
    "positive/pair_cb1_r15.safetensors",
    "positive/pair_cb1_r16.json",
    "positive/pair_cb1_r16.safetensors",
    "positive/pair_cb2_r08.json",
    "positive/pair_cb2_r08.safetensors",
    "positive/pair_cb2_r09.json",
    "positive/pair_cb2_r09.safetensors",
    "positive/pair_cb2_r10.json",
    "positive/pair_cb2_r10.safetensors",
    "positive/pair_cb2_r11.json",
    "positive/pair_cb2_r11.safetensors",
    "positive/pair_cb2_r12.json",
    "positive/pair_cb2_r12.safetensors",
    "positive/pair_cb2_r13.json",
    "positive/pair_cb2_r13.safetensors",
    "positive/pair_cb2_r14.json",
    "positive/pair_cb2_r14.safetensors",
    "positive/pair_cb2_r15.json",
    "positive/pair_cb2_r15.safetensors",
    "positive/pair_cb2_r16.json",
    "positive/pair_cb2_r16.safetensors",
};

pub fn wire(b: *std.Build, parent: *std.Build.Step) void {
    const inspect = b.addExecutable(.{
        .name = "utq-inspect",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tools/utq_inspect.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseSafe,
            .imports = &.{.{ .name = "utq_format", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/core/utq/utq.zig"),
                .target = b.graph.host,
                .optimize = .ReleaseSafe,
            }) }},
        }),
    });
    const run = b.addRunArtifact(inspect);
    run.addPassthruArgs();
    b.step("utq-inspect", "Inspect a UTQ shard header or verify a checkpoint directory on CPU").dependOn(&run.step);
    const step = b.step("test-utq-format", "UTQ v1 format, pinned LUTs, and 48-vector L1/L2/L3 conformance suite");
    parent.dependOn(step);
    const valid = b.addRunArtifact(inspect);
    valid.addArg("shard");
    valid.addFileArg(b.path(fixture_dir ++ "/positive/edge_signs_alias_pair.safetensors"));
    valid.expectExitCode(0);
    step.dependOn(&valid.step);
    const invalid = b.addRunArtifact(inspect);
    invalid.addArg("shard");
    invalid.addFileArg(b.path(fixture_dir ++ "/negative/neg_truncated_payload.safetensors"));
    invalid.expectExitCode(1);
    invalid.expectStdErrMatch("InvalidDataOffsets");
    step.dependOn(&invalid.step);

    const directory = b.addRunArtifact(inspect);
    directory.addArg("dir");
    directory.addDirectoryArg(b.path(fixture_dir ++ "/negative/neg_unknown_required_feature"));
    directory.expectExitCode(1);
    directory.expectStdErrMatch("UnsupportedRequiredFeature");
    step.dependOn(&directory.step);

    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseFast }) |mode| {
        const unit_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/utq/utq.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        const unit_run = b.addRunArtifact(b.addTest(.{ .root_module = unit_mod }));
        step.dependOn(&unit_run.step);

        const conf_mod = b.createModule(.{
            .root_source_file = b.path("zig/tests/utq_conformance_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "utq_format", .module = unit_mod }},
        });
        const conf_run = b.addRunArtifact(b.addTest(.{ .root_module = conf_mod }));
        inline for (tracked_fixtures) |f| conf_run.addFileInput(b.path(fixture_dir ++ "/" ++ f));
        conf_run.setCwd(b.path("."));
        step.dependOn(&conf_run.step);
    }

    const plan_step = b.step("test-utq-plan", "UTQ backend-independent checkpoint tensor plan and budget tests");
    parent.dependOn(plan_step);
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseFast }) |mode| {
        const utq_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/utq/utq.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        const plan_test_mod = b.createModule(.{
            .root_source_file = b.path("zig/tests/utq_plan_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "utq_format", .module = utq_mod }},
        });
        const plan_run = b.addRunArtifact(b.addTest(.{ .root_module = plan_test_mod }));
        inline for (tracked_fixtures) |f| plan_run.addFileInput(b.path(fixture_dir ++ "/" ++ f));
        plan_run.setCwd(b.path("."));
        plan_step.dependOn(&plan_run.step);
    }

    const q4_step = b.step("test-qwen4-utq-admission", "Qwen4 UTQ CPU admission, role/shape checks, competing markers, and budgets");
    parent.dependOn(q4_step);
    const utq_core_shim = b.addWriteFiles().add("utq_core_shim.zig", "pub const utq = @import(\"utq_format\");\n");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseFast }) |mode| {
        const utq_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/core/utq/utq.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        const core_shim = b.createModule(.{
            .root_source_file = utq_core_shim,
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "utq_format", .module = utq_mod }},
        });
        const q4_plan_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/families/qwen4/utq_plan.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "core", .module = core_shim }},
        });
        const q4_test_mod = b.createModule(.{
            .root_source_file = b.path("zig/tests/qwen4_utq_admission_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{
                .{ .name = "core", .module = core_shim },
                .{ .name = "qwen4_utq_plan", .module = q4_plan_mod },
            },
        });
        const q4_run = b.addRunArtifact(b.addTest(.{ .root_module = q4_test_mod }));
        q4_step.dependOn(&q4_run.step);
    }

    const utq_dbg = b.createModule(.{
        .root_source_file = b.path("zig/src/core/utq/utq.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    @import("utq_metal.zig").wire(b, parent, utq_dbg);
}
