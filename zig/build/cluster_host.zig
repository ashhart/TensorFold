//! Cluster membership, bring-up, and config validate on the build host with no GPU.
const std = @import("std");

pub fn steps(b: *std.Build, test_optimize: std.builtin.OptimizeMode) void {
    const host = b.graph.host;
    const fabric = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = host, .optimize = test_optimize, .link_libc = true });
    fabric.addImport("verbs", @import("tp.zig").verbsModule(b, host, .debug));
    const canon = @import("cuda_engines.zig").canonModule(b, host, .debug);
    const bringup = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/bringup.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "fabric", .module = fabric }, .{ .name = "canon", .module = canon } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = bringup }));
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host, .link_libc = true });
    core.addImport("core", core);
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host));
    core.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = host, .link_libc = true }));
    const validate = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/validate.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "fabric", .module = fabric }, .{ .name = "canon", .module = canon }, .{ .name = "core", .module = core } } });
    const validate_run = b.addRunArtifact(b.addTest(.{ .root_module = validate, .filters = &.{"config validate:"} }));
    const step = b.step("test-cluster-membership-host", "Cluster membership, bring-up, and config validate, without a GPU");
    step.dependOn(&run.step);
    step.dependOn(&validate_run.step);
    const exe = b.addExecutable(.{ .name = "tf-config-validate", .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/validate_main.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "fabric", .module = fabric }, .{ .name = "canon", .module = canon }, .{ .name = "core", .module = core } } }) });
    b.step("tf-config-validate", "Validate a cluster.json without planning or probes").dependOn(&b.addInstallArtifact(exe, .{}).step);
    const canon_mod = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/canon.zig"), .target = host });
    const exchange = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/exchange.zig"), .target = host, .imports = &.{.{ .name = "canon", .module = canon_mod }} });
    const peers = b.step("test-cluster-exchange-host", "A peer's exchange parts and the canonical tree they must tile, without a GPU");
    peers.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = exchange })).step);
    peers.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = canon_mod })).step);
    const mesh_mod = @import("mesh.zig").module(b, host, .debug, canon_mod);
    const mesh_run = b.addRunArtifact(b.addTest(.{ .root_module = mesh_mod }));
    b.step("test-mesh-shard-host", "Mesh group and weighted uneven shard partition/cover checks, without a GPU").dependOn(&mesh_run.step);
    peers.dependOn(&mesh_run.step);
    const glm_pair = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/glm_pair_plan.zig"),
        .target = host,
        .imports = &.{ .{ .name = "canon", .module = canon_mod }, .{ .name = "mesh", .module = mesh_mod } },
    });
    const glm_pair_run = b.addRunArtifact(b.addTest(.{ .root_module = glm_pair }));
    b.step("test-glm-pair-uneven-host", "GLM-5.3 uneven 2-Mac TP canonical reduction and draft/loop policy, without a GPU").dependOn(&glm_pair_run.step);
    peers.dependOn(&glm_pair_run.step);
    const placement_cal_step = b.step(
        "test-cluster-placement-cal-host",
        "Empirical 1-vs-4 layer calibration, exact SWA/hybrid KV sizing, and chunked prefill fitter",
    );
    for ([_][]const u8{
        "zig/src/cluster/placement_cal.zig",
        "zig/src/cluster/swa_budget.zig",
        "zig/src/cluster/prefill_fitter.zig",
    }) |root| {
        const m = b.createModule(.{
            .root_source_file = b.path(root),
            .target = host,
            .optimize = test_optimize,
            .link_libc = true,
        });
        placement_cal_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    }
    const plan_cal_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/plan.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "canon", .module = canon_mod }, .{ .name = "core", .module = core } },
    });
    placement_cal_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = plan_cal_mod })).step);
    const budget_cal_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/budget.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "canon", .module = canon_mod }, .{ .name = "core", .module = core } },
    });
    placement_cal_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = budget_cal_mod })).step);
    const handoff = b.step("test-fabric-handoff-host", "A KV handoff's manifest and frames from the other node, without a GPU");
    const prefill = b.createModule(.{ .root_source_file = b.path("zig/tests/fabric_handoff.zig"), .target = host, .link_libc = true, .imports = &.{.{ .name = "fabric", .module = fabric }} });
    b.step("test-prefill-roundtrip-host", "Remote-prefix producer/decoder round trips and accounting without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = prefill })).step);
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = host, .link_libc = true });
    const fuzz = b.createModule(.{ .root_source_file = b.path("zig/src/link_fuzz_test.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "sys", .module = sys }, .{ .name = "canon", .module = canon_mod } } });
    b.step("test-link-fuzz-host", "Every peer-frame decoder on mutants of a valid frame, under an allocation cap").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fuzz })).step);
    const pull = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/pull.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "canon", .module = canon }, .{ .name = "core", .module = core } } });
    b.step("test-cluster-pull-host", "Shard pulls between fake nodes: only the source's chunks, on any link, without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pull })).step);
    for ([_][]const u8{ "zig/src/fabric/manifest.zig", "zig/src/fabric/decoder.zig" }) |root| {
        const m = b.createModule(.{ .root_source_file = b.path(root), .target = host, .link_libc = true });
        handoff.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    }
    const ergo_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ergo/ergo.zig"),
        .target = host,
        .imports = &.{ .{ .name = "canon", .module = canon_mod }, .{ .name = "config_fields", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/config_fields.zig"), .target = host }) } },
    });
    const ergo_run = b.addRunArtifact(b.addTest(.{ .root_module = ergo_mod }));
    b.step("test-ergo-host", "Ergo 1.1T MXFP4 config, layout, row invariance, and 176/80 canonical pair tests, without a GPU").dependOn(&ergo_run.step);
    peers.dependOn(&ergo_run.step);
    const sp_plan_mod = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/sp_plan.zig"), .target = host });
    const sp_plan_run = b.addRunArtifact(b.addTest(.{ .root_module = sp_plan_mod }));
    const mcdma_sp_mod = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/mcdma_sp.zig"), .target = host, .link_libc = true });
    const mcdma_sp_run = b.addRunArtifact(b.addTest(.{ .root_module = mcdma_sp_mod }));
    const sp_step = b.step("test-sp-plan-host", "Sequence-parallel prefill planner conservation and lossless BF16 MCDMA collectives, without a GPU");
    sp_step.dependOn(&sp_plan_run.step);
    sp_step.dependOn(&mcdma_sp_run.step);
    peers.dependOn(&sp_plan_run.step);
    peers.dependOn(&mcdma_sp_run.step);
    const link_rec_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/fabric/link_recovery_test.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "verbs", .module = @import("tp.zig").verbsModule(b, host, .debug) }},
    });
    const link_rec_run = b.addRunArtifact(b.addTest(.{ .root_module = link_rec_mod }));
    const two_sided_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/fabric_link_recovery_test.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "fabric", .module = fabric }, .{ .name = "canon", .module = canon_mod } },
    });
    const two_sided_run = b.addRunArtifact(b.addTest(.{ .root_module = two_sided_mod }));
    const mcdma_link_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/mcdma_link_test.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "fabric", .module = fabric }, .{ .name = "canon", .module = canon }, .{ .name = "core", .module = core } },
    });
    const mcdma_link_run = b.addRunArtifact(b.addTest(.{ .root_module = mcdma_link_mod }));
    step.dependOn(&mcdma_link_run.step);
    const lanes = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "canon", .module = canon } },
    });
    const disagg_tcp_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/disagg_tcp_test.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "fabric", .module = fabric }, .{ .name = "canon", .module = canon }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes } },
    });
    const revision_run = b.addRunArtifact(b.addTest(.{ .root_module = disagg_tcp_mod, .filters = &.{"tcp revision:"} }));
    b.step("test-cluster-disagg-resources-host", "TCP handover worker, chunk and atomic sink regressions without sockets").dependOn(&revision_run.step);
    const disagg_tcp_run = b.addRunArtifact(b.addTest(.{ .root_module = disagg_tcp_mod }));
    const cli_host_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/cli.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "fabric", .module = fabric }, .{ .name = "canon", .module = canon }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes } },
    });
    const cli_host_run = b.addRunArtifact(b.addTest(.{ .root_module = cli_host_mod }));
    b.step("test-cluster-disagg-cli-host", "TCP cluster CLI admission and peer launch regressions without sockets").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cli_host_mod, .filters = &.{ "cli_test.", "launch_test." } })).step);
    const pair_host_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/pair_test.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "fabric", .module = fabric }, .{ .name = "canon", .module = canon }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes } },
    });
    const pair_host_run = b.addRunArtifact(b.addTest(.{ .root_module = pair_host_mod }));
    b.step("test-cluster-pair-host", "2-command cluster pairing, 0600 storage, SHA-256 verification, and cluster up tests without a GPU").dependOn(&pair_host_run.step);
    const disagg_step = b.step("test-cluster-disagg-tcp-host", "Authenticated TCP disaggregated Prefill->Decode handover, auth/fault gates, and CLI admission, without a GPU");
    disagg_step.dependOn(&disagg_tcp_run.step);
    disagg_step.dependOn(&cli_host_run.step);
    step.dependOn(&disagg_tcp_run.step);
    step.dependOn(&cli_host_run.step);
    step.dependOn(&pair_host_run.step);
    const rec_step = b.step("test-fabric-link-recovery-host", "USB4/Thunderbolt/RDMA fabric and TwoSided cluster link-flap recovery tests without a GPU");
    rec_step.dependOn(&link_rec_run.step);
    rec_step.dependOn(&two_sided_run.step);
    rec_step.dependOn(&mcdma_link_run.step);
    peers.dependOn(&link_rec_run.step);
    peers.dependOn(&two_sided_run.step);
    const roce_wire = b.step(
        "test-fabric-roce-wire-host",
        "Persistent QP/MR pool, inline GPU barriers, DriverKit RoCEv2, pipelined TCP, and per-hop negotiation",
    );
    for ([_][]const u8{
        "zig/src/fabric/rdma_pool.zig",
        "zig/src/fabric/inline_barrier.zig",
        "zig/src/fabric/driverkit_roce.zig",
    }) |root| {
        const m = b.createModule(.{
            .root_source_file = b.path(root),
            .target = host,
            .optimize = test_optimize,
            .link_libc = true,
        });
        roce_wire.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    }
    const coll_inline = b.createModule(.{
        .root_source_file = b.path("zig/src/fabric/collective.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
    });
    roce_wire.dependOn(&b.addRunArtifact(b.addTest(.{
        .root_module = coll_inline,
        .filters = &.{"collective inline barrier:"},
    })).step);
    for ([_][]const u8{
        "zig/src/cluster/pipelined_wire.zig",
        "zig/src/cluster/hop_transport.zig",
    }) |root| {
        const m = b.createModule(.{
            .root_source_file = b.path(root),
            .target = host,
            .optimize = test_optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "fabric", .module = fabric }},
        });
        roce_wire.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    }
    const tcp_wire_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cluster/tcp_link.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "fabric", .module = fabric }, .{ .name = "canon", .module = canon } },
    });
    roce_wire.dependOn(&b.addRunArtifact(b.addTest(.{
        .root_module = tcp_wire_mod,
        .filters = &.{"tcp_link:"},
    })).step);
}
