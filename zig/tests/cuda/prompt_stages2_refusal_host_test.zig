//! The stages2 contract registration without a GPU: an occupancy refusal is one FAIL line, never the run's abort.
const std = @import("std");
const core = @import("core");
const stages2 = @import("contract_qmm_prefill_stages2.zig");
const g = core.contract.gates;
const t = std.testing;

fn blank() stages2.Registrations {
    return .{ .affine = undefined, .module = undefined, .good = undefined, .shifted = undefined };
}

test "Qwen stages2 registration: an occupancy refusal registers one failing kernel and the run ends red" {
    const a = t.allocator;
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var r = blank();
    try r.appendAfter(error.PromptStages2Occupancy, a, &kernels);
    try t.expectEqual(@as(usize, 1), kernels.items.len);
    const k = kernels.items[0];
    try t.expectEqualStrings("cuda qmm_prefill stages2 exact Qwen prompt", k.spec.name);
    try t.expectEqual(@as(?anyerror, error.PromptStages2Occupancy), k.init_error);
    try t.expect(k.control == null);
    g.quiet = true;
    defer g.quiet = false;
    var tally: g.Tally = .{};
    try g.runAll(a, kernels.items, 1, &tally);
    try t.expectEqual(@as(usize, 1), tally.kernels);
    try t.expectEqual(@as(usize, 1), tally.failed);
    try t.expectEqual(@as(usize, 0), tally.passed);
    try t.expect(tally.problems() > 0);
}

test "Qwen stages2 registration: another enable error still aborts, and two CTAs register the kernel and its control" {
    const a = t.allocator;
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var r = blank();
    try t.expectError(error.PromptStages2RequiresGb10, r.appendAfter(error.PromptStages2RequiresGb10, a, &kernels));
    try t.expectEqual(@as(usize, 0), kernels.items.len);
    try r.appendAfter({}, a, &kernels);
    try t.expectEqual(@as(usize, 2), kernels.items.len);
    try t.expectEqualStrings("cuda qmm_prefill stages2 exact Qwen prompt", kernels.items[0].spec.name);
    try t.expect(kernels.items[0].init_error == null and kernels.items[0].control == null);
    try t.expectEqual(@as(?g.Gate, .shapes), kernels.items[1].control);
    try t.expect(kernels.items[1].init_error == null);
}
