//! Pinned checks of `tfq5_moe_down_rmsnorm_sum_bf16` beside its gates: precise rsqrt and the ACT_IN clamp finding.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");
const moe = @import("metal_tfq5_moe.zig");

const c = contract.spec;
const g = contract.gates;

/// What one run with NaN in row 0's ACT_IN showed, counted over the outputs.
const Clamp = struct {
    row0: usize,
    rest: usize,
    /// Row 0 outputs that float64 makes NaN and the GPU makes finite: the finding itself.
    row0_masked: usize = 0,
    /// Later outputs that are not finite in float64 or on the GPU.
    rest_nonfinite: usize = 0,
    /// Later outputs whose bytes differ from the separate kernels' on the same inputs.
    rest_differ: usize = 0,
    want0: f64,
    got0: f64,

    fn exact(s: Clamp) bool {
        return s.row0_masked == s.row0 and s.rest_nonfinite == 0 and s.rest_differ == 0;
    }
};

fn clampCase(a: std.mem.Allocator, p: *moe.Probe, shape: c.Shape, seed: u64) !Clamp {
    if (!try p.prepare(shape, .nonfinite, seed)) return error.ActInClampRefused;
    defer p.drop();
    try p.run();
    const n = p.count();
    const want = try a.alloc(f64, n);
    defer a.free(want);
    const mag = try a.alloc(f64, n);
    defer a.free(mag);
    try p.reference(want, mag);
    const out = try a.dupe(u8, try p.rig.outputBytes());
    defer a.free(out);
    const split = try p.replaced();

    var s: Clamp = .{ .row0 = shape.n, .rest = n - shape.n, .want0 = want[0], .got0 = c.read(.bf16, out, 0) };
    for (want, 0..) |w, i| {
        const got = c.classOf(c.read(.bf16, out, i));
        if (i < shape.n) {
            if (c.classOf(w) == .nan and got == .finite) s.row0_masked += 1;
            continue;
        }
        if (c.classOf(w) != .finite or got != .finite) s.rest_nonfinite += 1;
        if (!std.mem.eql(u8, out[2 * i ..][0..2], split[2 * i ..][0..2])) s.rest_differ += 1;
    }
    return s;
}

/// Reruns gate 1's own input for the finding's entry, then K = 4,096; anything but the finding's signature is an error.
fn clampSignature(a: std.mem.Allocator, p: *moe.Probe, seed: u64, tag: []const u8) !void {
    const sp = moe.specFor(.act_in_clamp, .none);
    const fixture = g.inputSeed(seed, sp.name, null);
    for (sp.served) |served| {
        var shape = served;
        shape.rows = std.math.clamp(shape.rows, 5, 8);
        const s = try clampCase(a, p, shape, fixture);
        const verdict: []const u8 = if (s.exact()) tag else "FAIL";
        std.debug.print("{s} {s} at {d}x{d}x{d}, ACT_IN[0] = NaN\n", .{ verdict, sp.name, shape.rows, shape.n, shape.k });
        std.debug.print("  row 0 col 0: float64 {d} (class {t}), GPU {d} (class {t})\n", .{ s.want0, c.classOf(s.want0), s.got0, c.classOf(s.got0) });
        std.debug.print("  row 0: {d}/{d} NaN in float64 and finite on the GPU (expected all)\n", .{ s.row0_masked, s.row0 });
        std.debug.print("  rows 1..4: {d}/{d} not finite, {d}/{d} off the separate kernels' bytes (expected 0, 0)\n", .{ s.rest_nonfinite, s.rest, s.rest_differ, s.rest });
        if (!s.exact()) return error.ActInClampSignature;
    }
}

/// Minimal GPU reproducer for the known ACT_IN NaN clamp finding in `tfq5_rowblk_dot_fused`.
pub fn reproActInClamp(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, seed: u64) !void {
    const split = try moe.Split.init(a, device);
    defer split.deinit();
    var probe = try moe.Probe.init(a, device, queue, .act_in_clamp, .none, split);
    defer probe.deinit();
    try clampSignature(a, &probe, seed, "REPRO");
}

/// The checks this kernel runs after the gates, on the run's seed; a kind `--only` left out is skipped.
pub fn gates(suite: *moe.Suite, seed: u64) !void {
    try preciseRsqrt(suite);
    if (suite.probe(.act_in_clamp)) |p| try clampSignature(suite.a, p, seed, "PASS known-finding");
}

/// Seeds 15 and 29 at 2x8192x256: the kernel equals the separate kernels' bytes, and with a fast rsqrt it does not.
fn preciseRsqrt(suite: *moe.Suite) !void {
    const p = suite.probe(.uniform) orelse return;
    defer p.drop();

    const sp = moe.specFor(.uniform, .none);
    const list = try c.shapes(suite.a, sp);
    defer suite.a.free(list);
    const target = c.Shape{ .rows = 2, .n = 8192, .k = 256 };
    const si: usize = for (list, 0..) |sh, idx| {
        if (std.meta.eql(sh, target)) break idx;
    } else return error.PreciseRsqrtShapeMissing;

    const pinned_seeds = [_]u64{ 15, 29 };
    var splits: [pinned_seeds.len][]u8 = undefined;
    var saved: usize = 0;
    defer for (splits[0..saved]) |sb| suite.a.free(sb);
    for (pinned_seeds, 0..) |base_seed, ci| {
        const case_seed = g.inputSeed(base_seed, sp.name, null) + si;
        if (!try p.prepare(target, .random, case_seed)) return error.PreciseRsqrtRefused;
        try p.run();
        const fused = try suite.a.dupe(u8, try p.rig.outputBytes());
        defer suite.a.free(fused);
        const split = try p.replaced();
        if (!std.mem.eql(u8, fused, split)) {
            const at = std.mem.indexOfDiff(u8, fused, split).?;
            std.debug.print("FAIL precise-rsqrt tfq5_moe_down_rmsnorm_sum_bf16: seed {d} at 2x8192x256 differs at byte {d}\n", .{ base_seed, at });
            return error.PreciseRsqrtMismatch;
        }
        splits[ci] = try suite.a.dupe(u8, split);
        saved += 1;
    }

    const fast_needle = "tg_inv_rms[0] = precise::rsqrt(total_sq / float(H) + P.eps);";
    const fast_repl = "tg_inv_rms[0] = rsqrt(total_sq / float(H) + P.eps);";
    if (std.mem.indexOf(u8, mlx_k.tfq5, fast_needle) == null) return error.ControlEditMissing;
    const fast_src = try std.mem.replaceOwned(u8, suite.a, mlx_k.tfq5, fast_needle, fast_repl);
    defer suite.a.free(fast_src);
    const fast_pipe = try rig_.pipelineWith(suite.device, fast_src, "tfq5_moe_down_rmsnorm_sum_bf16", moe.tfq5_opts);
    defer fast_pipe.deinit();

    const saved_pipe = p.pipe;
    p.pipe = fast_pipe;
    defer p.pipe = saved_pipe;
    var control_diffs: [pinned_seeds.len]usize = undefined;
    for (pinned_seeds, 0..) |base_seed, ci| {
        const case_seed = g.inputSeed(base_seed, sp.name, null) + si;
        if (!try p.prepare(target, .random, case_seed)) return error.PreciseRsqrtRefused;
        try p.run();
        const fast_out = try p.rig.outputBytes();
        control_diffs[ci] = std.mem.indexOfDiff(u8, fast_out, splits[ci]) orelse {
            std.debug.print("FAIL precise-rsqrt control tfq5_moe_down_rmsnorm_sum_bf16: fast rsqrt did not diverge on seed {d}\n", .{base_seed});
            return error.PreciseRsqrtControlMissed;
        };
    }
    std.debug.print("PASS precise-rsqrt tfq5_moe_down_rmsnorm_sum_bf16: bit-equal at 2x8192x256 for seeds 15 and 29 (fast-rsqrt control diverges at bytes {d} and {d})\n", .{ control_diffs[0], control_diffs[1] });
}
