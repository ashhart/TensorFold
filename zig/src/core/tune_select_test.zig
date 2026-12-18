//! The opt-in recipe selector: stock by default, signature matching, fail-closed refusals, order-free ties, OOM.
const std = @import("std");
const tune_profile = @import("tune_profile.zig");
const sel = @import("tune_select.zig");
const t = std.testing;
const Override = tune_profile.Override;
const Profile = tune_profile.Profile;

const base_sha = "5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c5c";
const other_sha = "a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7";

const sig: sel.Signature = .{
    .device_fingerprint = "apple-m4-max-40c",
    .checkpoint_id = "qwen4-35b-a3b",
    .backend = .metal,
    .binary_version = "1.9.0+8ce1799",
    .baseline_logit_sha256 = base_sha,
};

const auto: sel.Options = .{ .mode = .auto };

/// A recipe measured against `sig` at `gain`, exact-verified; each test then breaks one thing.
fn recipe(gain: f64, ovs: []const Override) Profile {
    return .{
        .device_fingerprint = sig.device_fingerprint,
        .checkpoint_id = sig.checkpoint_id,
        .binary_version = sig.binary_version,
        .baseline_logit_sha256 = base_sha,
        .exact_verified = true,
        .overrides = ovs,
        .median_gain_pct = gain,
        .measured_at_utc = "2026-12-15T00:00:00Z",
    };
}

const metal4 = [_]Override{.{ .name = "TF_METAL4", .value = "1" }};
const prefetch = [_]Override{.{ .name = "TF_LOAD_PREFETCH", .value = "4" }};
const both = [_]Override{ .{ .name = "TF_METAL4", .value = "1" }, .{ .name = "TF_LOAD_PREFETCH", .value = "4" } };

test "tune select: stock is the default, so no recipe applies until auto is asked for" {
    const fast = [_]Profile{recipe(40, &metal4)};
    try t.expectEqual(@as(sel.Choice, .stock), sel.pick(sig, &fast, .{}));
    try t.expectEqual(sel.Mode.stock, (sel.Options{}).mode);
    const user = [_]Override{.{ .name = "TF_LOAD_PREFETCH", .value = "8" }};
    const applied = sel.apply(t.allocator, sig, &fast, .{}, &user);
    defer applied.deinit(t.allocator);
    try t.expect(!applied.owned and @intFromPtr(applied.overrides.ptr) == @intFromPtr(&user) and applied.choice == .stock);
    // negative control: the same candidate is taken once auto is asked for
    try t.expectEqual(sel.Choice{ .recipe = 0 }, sel.pick(sig, &fast, auto));
    try t.expectEqual(@as(sel.Choice, .stock), sel.pick(sig, &.{}, auto));
}

test "tune select: a recipe matches only this device, checkpoint and backend" {
    var other_device = recipe(60, &metal4);
    other_device.device_fingerprint = "apple-m4-pro-20c";
    var other_checkpoint = recipe(55, &metal4);
    other_checkpoint.checkpoint_id = "qwen4-8b";
    const cuda_knob = [_]Override{.{ .name = "TF_CUDA_SCHED", .value = "spin" }};
    const on_cuda = recipe(50, &cuda_knob);
    try t.expectEqual(sel.Verdict.other_device, sel.judge(sig, other_device, 2));
    try t.expectEqual(sel.Verdict.other_checkpoint, sel.judge(sig, other_checkpoint, 2));
    try t.expectEqual(sel.Verdict.other_backend, sel.judge(sig, on_cuda, 2));
    const set = [_]Profile{ other_device, other_checkpoint, on_cuda, recipe(5, &prefetch) };
    try t.expectEqual(sel.Choice{ .recipe = 3 }, sel.pick(sig, &set, auto));
    var cuda_sig = sig;
    cuda_sig.backend = .cuda;
    try t.expectEqual(sel.Verdict.eligible, sel.judge(cuda_sig, on_cuda, 2));
    try t.expectEqual(sel.Verdict.other_backend, sel.judge(cuda_sig, recipe(9, &metal4), 2));
    // a signature without a concrete backend takes only knobs every backend reads
    var any = sig;
    any.backend = .all;
    try t.expectEqual(sel.Verdict.other_backend, sel.judge(any, recipe(9, &metal4), 2));
    try t.expectEqual(sel.Verdict.eligible, sel.judge(any, recipe(9, &prefetch), 2));
}

test "tune select: unverified, stale, lossy, invalid and malformed recipes are refused however fast" {
    var unverified = recipe(90, &metal4);
    unverified.exact_verified = false;
    var stale_binary = recipe(90, &metal4);
    stale_binary.binary_version = "1.8.9+0ffc327";
    var stale_baseline = recipe(90, &metal4);
    stale_baseline.baseline_logit_sha256 = other_sha;
    const rows = [_]Override{.{ .name = "TF_PROMPT_ROWS", .value = "512" }};
    const ane = [_]Override{ .{ .name = "TF_METAL4", .value = "1" }, .{ .name = "TF_ANE_COLUMNS", .value = "64" } };
    const unknown = [_]Override{.{ .name = "TF_NOT_A_KNOB", .value = "1" }};
    const bad_value = [_]Override{.{ .name = "TF_METAL4", .value = "2" }};
    const twice = [_]Override{ .{ .name = "TF_METAL4", .value = "1" }, .{ .name = "TF_METAL4", .value = "0" } };
    var schema = recipe(90, &metal4);
    schema.schema_version = tune_profile.current_schema_version + 1;
    var bad_sha = recipe(90, &metal4);
    bad_sha.baseline_logit_sha256 = "5c";
    const cases = [_]struct { p: Profile, want: sel.Verdict }{
        .{ .p = unverified, .want = .not_exact_verified },
        .{ .p = stale_binary, .want = .stale_binary },
        .{ .p = stale_baseline, .want = .stale_baseline },
        .{ .p = recipe(90, &rows), .want = .lossy_override },
        .{ .p = recipe(90, &ane), .want = .lossy_override },
        .{ .p = recipe(90, &unknown), .want = .invalid_override },
        .{ .p = recipe(90, &bad_value), .want = .invalid_override },
        .{ .p = recipe(90, &twice), .want = .malformed },
        .{ .p = schema, .want = .malformed },
        .{ .p = bad_sha, .want = .malformed },
        .{ .p = recipe(std.math.nan(f64), &metal4), .want = .malformed },
        .{ .p = recipe(std.math.inf(f64), &metal4), .want = .malformed },
        .{ .p = recipe(90, &.{}), .want = .no_overrides },
        .{ .p = recipe(1.9, &metal4), .want = .insufficient_gain },
    };
    var refused: [cases.len]Profile = undefined;
    for (cases, &refused) |c, *r| {
        try t.expectEqual(c.want, sel.judge(sig, c.p, auto.min_gain_pct));
        r.* = c.p;
    }
    try t.expectEqual(@as(sel.Choice, .stock), sel.pick(sig, &refused, auto));
    // a slower verified recipe beside them is the one taken
    var with_good: [cases.len + 1]Profile = undefined;
    @memcpy(with_good[0..cases.len], &refused);
    with_good[cases.len] = recipe(3, &prefetch);
    try t.expectEqual(sel.Choice{ .recipe = cases.len }, sel.pick(sig, &with_good, auto));
    const verdicts = try sel.explain(t.allocator, sig, &with_good, auto);
    defer t.allocator.free(verdicts);
    for (cases, verdicts[0..cases.len]) |c, v| try t.expectEqual(c.want, v);
    try t.expectEqual(sel.Verdict.eligible, verdicts[cases.len]);
}

test "tune select: a recipe must beat stock, whatever floor the caller passes" {
    for ([_]f64{ 0, -3 }) |gain| {
        try t.expectEqual(sel.Verdict.insufficient_gain, sel.judge(sig, recipe(gain, &metal4), -10));
    }
    try t.expectEqual(sel.Verdict.eligible, sel.judge(sig, recipe(0.5, &metal4), 0));
    try t.expectEqual(sel.Verdict.insufficient_gain, sel.judge(sig, recipe(50, &metal4), std.math.nan(f64)));
    try t.expectEqual(sel.Verdict.eligible, sel.judge(sig, recipe(2, &metal4), 2));
    // the baseline digest compares without regard to hex case
    var upper = recipe(9, &metal4);
    upper.baseline_logit_sha256 = "5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C5C";
    try t.expectEqual(sel.Verdict.eligible, sel.judge(sig, upper, 2));
}

fn same(x: []const Override, y: []const Override) bool {
    if (x.len != y.len) return false;
    for (x) |ov| {
        const hit = for (y) |o| {
            if (std.mem.eql(u8, o.name, ov.name) and std.mem.eql(u8, o.value, ov.value)) break true;
        } else false;
        if (!hit) return false;
    }
    return true;
}

test "tune select: the fastest recipe wins, ties break by content, and candidate order never changes the pick" {
    const swapped = [_]Override{ .{ .name = "TF_LOAD_PREFETCH", .value = "4" }, .{ .name = "TF_METAL4", .value = "1" } };
    const prefetch8 = [_]Override{.{ .name = "TF_LOAD_PREFETCH", .value = "8" }};
    const pool = [_]Profile{ recipe(12, &both), recipe(12, &prefetch8), recipe(12, &prefetch), recipe(12, &swapped), recipe(7, &metal4) };
    // equal gains: one override before two, then TF_LOAD_PREFETCH=4 before =8
    try t.expectEqual(sel.Choice{ .recipe = 2 }, sel.pick(sig, &pool, auto));
    // every one of the 120 orders of the five candidates
    var seen: usize = 0;
    for (0..3125) |code| {
        var idx: [pool.len]usize = undefined;
        var rest = code;
        for (&idx) |*d| {
            d.* = rest % pool.len;
            rest /= pool.len;
        }
        const distinct = for (idx, 0..) |d, j| {
            if (std.mem.indexOfScalar(usize, idx[0..j], d) != null) break false;
        } else true;
        if (!distinct) continue;
        var perm: [pool.len]Profile = undefined;
        for (&perm, idx) |*p, i| p.* = pool[i];
        const got = sel.pick(sig, &perm, auto).recipe;
        try t.expect(same(perm[got].overrides, &prefetch));
        seen += 1;
    }
    try t.expectEqual(@as(usize, 120), seen);
    // the same set in either override order ranks as one recipe, ahead of a single override only on gain
    const pair = [_]Profile{ recipe(12, &swapped), recipe(12, &both) };
    try t.expectEqual(sel.Choice{ .recipe = 0 }, sel.pick(sig, &pair, auto));
    const faster = [_]Profile{ recipe(12, &prefetch), recipe(12.5, &both) };
    try t.expectEqual(sel.Choice{ .recipe = 1 }, sel.pick(sig, &faster, auto));
}

test "tune select: the user's explicit values win and a recipe fills only the other knobs" {
    const user = [_]Override{.{ .name = "TF_METAL4", .value = "0" }};
    const set = [_]Profile{recipe(20, &both)};
    const applied = sel.apply(t.allocator, sig, &set, auto, &user);
    defer applied.deinit(t.allocator);
    try t.expect(applied.owned and applied.choice.recipe == 0);
    try t.expect(same(applied.overrides, &.{ .{ .name = "TF_METAL4", .value = "0" }, .{ .name = "TF_LOAD_PREFETCH", .value = "4" } }));
}

test "tune select: every failed allocation falls back to stock whole, never part of a recipe, and leaks nothing" {
    const user = [_]Override{.{ .name = "TF_FLASHNEXT_PLE_IO", .value = "pread" }};
    const set = [_]Profile{ recipe(20, &both), recipe(30, &metal4) };
    var fails: usize = 0;
    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = i });
        const applied = sel.apply(failing.allocator(), sig, &set, auto, &user);
        defer applied.deinit(failing.allocator());
        if (!failing.has_induced_failure) {
            try t.expect(applied.owned and applied.choice.recipe == 1);
            try t.expect(same(applied.overrides, &.{ user[0], metal4[0] }));
            break;
        }
        fails += 1;
        try t.expect(!applied.owned and applied.choice == .stock and @intFromPtr(applied.overrides.ptr) == @intFromPtr(&user));
    }
    try t.expect(fails > 0);
    try t.checkAllAllocationFailures(t.allocator, explainOnce, .{&set});
}

fn explainOnce(a: std.mem.Allocator, set: []const Profile) !void {
    a.free(try sel.explain(a, sig, set, auto));
}
