//! One std-only `tfq3_format` module (the TFQ3 records) for every build consumer; its file has a single module owner.

const std = @import("std");

/// `test-tfq3-format` under `parent`, then the module for every module the declared steps compile.
pub fn wire(b: *std.Build, parent: ?*std.Build.Step) void {
    if (parent) |p| {
        const tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/tfq3_format.zig"), .target = b.graph.host }) });
        const step = b.step("test-tfq3-format", "TFQ3 records: field offsets, sizes and bytes against the copies they replaced");
        step.dependOn(&b.addRunArtifact(tests).step);
        p.dependOn(step);

        const tests5 = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/tfq5_format.zig"), .target = b.graph.host }) });
        const step5 = b.step("test-tfq5-format", "TFQ5 PWV5/TFP5 format, frozen vectors, matvec ref, and corruption checks");
        step5.dependOn(&b.addRunArtifact(tests5).step);
        p.dependOn(step5);

        const fake_metal = b.createModule(.{ .root_source_file = b.path("zig/src/core/tfq5_metal_grouped_fake_metal.zig"), .target = b.graph.host });
        const metal_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
        const grouped = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("zig/src/core/tfq5_metal_grouped_test.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseSafe,
            .imports = &.{ .{ .name = "metal", .module = fake_metal }, .{ .name = "kernel_sources", .module = metal_sources } },
        }) });
        const step_grouped = b.step("test-tfq5-metal-grouped-host", "TFQ5 Metal MoE grouped by expert: plan, replayed bytes, weight reads and encode");
        step_grouped.dependOn(&b.addRunArtifact(grouped).step);
        p.dependOn(step_grouped);

        const tests6 = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/tfq6_format.zig"), .target = b.graph.host }) });
        const step6 = b.step("test-tfq6-format", "TFQ6 zero-LUT format checks, A16/A8 references and corruption controls");
        step6.dependOn(&b.addRunArtifact(tests6).step);
        p.dependOn(step6);

        const tests_tp = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/tfq_tp.zig"), .target = b.graph.host }) });
        const step_tp = b.step("test-tfq-tp", "TFQ3/TFQ4/TFQ5 128-aligned Tensor Parallel sharding reconstruction checks");
        step_tp.dependOn(&b.addRunArtifact(tests_tp).step);
        p.dependOn(step_tp);
    }
    var seen_steps: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
    var seen_mods: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    var per_target: std.StringHashMapUnmanaged(*std.Build.Module) = .empty;
    var w: Walk = .{ .b = b, .seen_steps = &seen_steps, .seen_mods = &seen_mods, .per_target = &per_target };
    for (b.top_level_steps.values()) |top| w.step(&top.step);
}

const Walk = struct {
    b: *std.Build,
    seen_steps: *std.AutoHashMapUnmanaged(*std.Build.Step, void),
    seen_mods: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
    per_target: *std.StringHashMapUnmanaged(*std.Build.Module),

    fn step(w: *Walk, s: *std.Build.Step) void {
        if ((w.seen_steps.getOrPut(w.b.allocator, s) catch @panic("OOM")).found_existing) return;
        if (s.cast(std.Build.Step.Compile)) |compile| w.module(compile.root_module, compile.root_module.resolved_target);
        for (s.dependencies.items) |dep| w.step(dep);
    }

    fn module(w: *Walk, m: *std.Build.Module, inherited: ?std.Build.ResolvedTarget) void {
        if ((w.seen_mods.getOrPut(w.b.allocator, m) catch @panic("OOM")).found_existing) return;
        const target = m.resolved_target orelse inherited orelse w.b.graph.host;
        // only TensorFold's own sources see it; the module itself and generated modules do not
        if (m.root_source_file) |root| if (root == .src_path and !m.import_table.contains("tfq3_format") and !std.mem.endsWith(u8, root.src_path.sub_path, "core/tfq3_format.zig"))
            m.addImport("tfq3_format", w.format(target));
        for (m.import_table.values()) |dep| w.module(dep, target);
    }

    fn format(w: *Walk, target: std.Build.ResolvedTarget) *std.Build.Module {
        const key = target.result.zigTriple(w.b.allocator) catch @panic("OOM");
        const slot = w.per_target.getOrPut(w.b.allocator, key) catch @panic("OOM");
        if (!slot.found_existing) slot.value_ptr.* = w.b.createModule(.{ .root_source_file = w.b.path("zig/src/core/tfq3_format.zig"), .target = target });
        return slot.value_ptr.*;
    }
};
