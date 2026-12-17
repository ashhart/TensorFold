//! Plan identity tests: the canonical digest covers every field; a plan edited after `plan` built it is refused.

const std = @import("std");
const forge = @import("plan.zig");
const rig = @import("test_rig.zig");
const testing = std.testing;

const max64 = std.math.maxInt(u64);

fn shape27Plan() !forge.Plan {
    var sha: forge.Digest = undefined;
    for (&sha, 0..) |*b, i| b.* = @intCast(i + 1);
    return forge.plan(.{
        .geometry = .{
            .hidden_dim = 5376,
            .num_layers = 62,
            .vocab_size = 262144,
            .q_dim = 4096,
            .kv_dim = 2048,
            .intermediate_dim = 21504,
            .target_weight_sha256 = sha,
            .target_weight_bytes = 14_500_000_000,
        },
        .adapter_rank = 64,
        .target_modules = .attention,
        .draft_depth = 4,
        .device_vram_bytes = max64,
        .dtype_bytes = 2,
    }, .{});
}

fn hex(d: forge.Digest) [64]u8 {
    return std.fmt.bytesToHex(d, .lower);
}

test "plan digests match an independent encoder of the versioned layout" {
    const p = try shape27Plan();
    const want = "6b322d3f6f2a879e558aadaaf93fcfc1c5e0788add9a5788268884ae30991f13";
    try testing.expectEqualStrings(want, &hex(p.digest));
    try testing.expectEqualSlices(u8, &p.digest, &forge.planDigest(&p));
    const small = try rig.smallPlan();
    try testing.expectEqualStrings(rig.plan_hex, &hex(small.digest));
    try testing.expectEqualStrings("tfq.solospec.plan.v1", forge.plan_format);
    try forge.checkPlan(&p);
    try forge.checkPlan(&small);
}

/// Every integer field of `T` reached through `at`, bumped by one in turn; `check` sees each edited copy.
fn eachIntField(comptime T: type, base: forge.Plan, comptime at: fn (*forge.Plan) *T, check: anytype) !void {
    inline for (comptime std.meta.fieldNames(T)) |name| {
        if (@typeInfo(@FieldType(T, name)) == .int) {
            var p = base;
            const f = &@field(at(&p).*, name);
            f.* +%= 1;
            try check.run(&p, name);
        }
    }
}

fn self(p: *forge.Plan) *forge.Plan {
    return p;
}
fn req(p: *forge.Plan) *forge.Request {
    return &p.request;
}
fn geo(p: *forge.Plan) *forge.Geometry {
    return &p.request.geometry;
}
fn opts(p: *forge.Plan) *forge.Options {
    return &p.options;
}
fn bud(p: *forge.Plan) *forge.Budget {
    return &p.budget;
}

const Changes = struct {
    base: forge.Digest,
    count: *usize,

    fn run(c: Changes, p: *forge.Plan, name: []const u8) !void {
        errdefer std.debug.print("field {s} is not covered\n", .{name});
        try testing.expect(!std.mem.eql(u8, &c.base, &forge.planDigest(p)));
        try testing.expectError(error.PlanMismatch, forge.checkPlan(p));
        c.count.* += 1;
    }
};

test "every integer field of the plan, its request, geometry, options and budget changes the digest" {
    const p = try shape27Plan();
    var n: usize = 0;
    const c: Changes = .{ .base = p.digest, .count = &n };
    try eachIntField(forge.Plan, p, self, c);
    try eachIntField(forge.Request, p, req, c);
    try eachIntField(forge.Geometry, p, geo, c);
    try eachIntField(forge.Options, p, opts, c);
    try eachIntField(forge.Budget, p, bud, c);
    try testing.expectEqual(@as(usize, 7 + 4 + 7 + 9 + 7), n);
}

test "module set, target digest, dtype and the stored digest itself are bound" {
    const p = try shape27Plan();
    const masks = [_]forge.ModuleMask{
        .{ .q = true, .k = true, .v = true },
        .{ .q = true, .v = true },
        .{ .q = true, .k = true, .v = true, .down = true },
    };
    for (masks) |m| {
        var q = p;
        q.request.target_modules = m;
        try testing.expect(!std.mem.eql(u8, &p.digest, &forge.planDigest(&q)));
        try testing.expectError(error.PlanMismatch, forge.checkPlan(&q));
        const rebuilt = try forge.plan(q.request, q.options);
        try testing.expect(!std.mem.eql(u8, &p.digest, &rebuilt.digest));
        try forge.checkPlan(&rebuilt);
    }
    for (0..32) |i| {
        var q = p;
        q.request.geometry.target_weight_sha256[i] ^= 0x10;
        try testing.expectError(error.PlanMismatch, forge.checkPlan(&q));
        q = p;
        q.digest[i] ^= 1;
        try testing.expectError(error.PlanMismatch, forge.checkPlan(&q));
    }
    var f32_plan = p;
    f32_plan.request.dtype_bytes = 4;
    try testing.expectError(error.PlanMismatch, forge.checkPlan(&f32_plan));
    const fresh = try forge.plan(f32_plan.request, f32_plan.options);
    try testing.expect(!std.mem.eql(u8, &p.digest, &fresh.digest));
}

test "an edited plan with its digest recomputed over the edit is still refused" {
    const p = try shape27Plan();
    var q = p;
    q.request.adapter_rank = 32;
    q.digest = forge.planDigest(&q);
    try testing.expectError(error.PlanMismatch, forge.checkPlan(&q));
    q = p;
    q.options.peak_lr_nano = 1;
    q.digest = forge.planDigest(&q);
    try forge.checkPlan(&q);
}

test "a plan edited into an invalid request is refused as a mismatch, not rebuilt" {
    const p = try shape27Plan();
    var q = p;
    q.request.adapter_rank = 200;
    try testing.expectError(error.PlanMismatch, forge.checkPlan(&q));
    q = p;
    q.request.device_vram_bytes = 1;
    try testing.expectError(error.PlanMismatch, forge.checkPlan(&q));
    q = p;
    q.options.max_artifact_bytes = 1;
    try testing.expectError(error.PlanMismatch, forge.checkPlan(&q));
}
