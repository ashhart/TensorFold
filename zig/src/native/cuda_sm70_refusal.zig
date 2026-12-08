//! Refuse unqualified Volta (sm_70) product combinations before dispatching to a model loader.
const std = @import("std");
const api = @import("engine_api");
const qwen35 = @import("qwen35");
const refusals = @import("cuda_refusal.zig");

/// Refuse unqualified sm_110 or sm_70 product combinations before dispatching to a model loader.
pub fn productStartup(
    a: std.mem.Allocator,
    io: std.Io,
    o: api.Open,
    moss_image: bool,
    targets: refusals.Targets,
    capability: *const fn (std.mem.Allocator, ?u32, *[]const u8) anyerror!?u32,
    problem: *[]const u8,
) !bool {
    if (try refusals.sm110Startup(a, io, o, moss_image, targets, capability, problem)) return true;
    return startup(a, io, o, moss_image, targets, capability, problem);
}

/// Check whether Volta product gating applies and refuse unqualified models, formats or multi-GPU runs.
pub fn startup(
    a: std.mem.Allocator,
    io: std.Io,
    o: api.Open,
    moss_image: bool,
    targets: refusals.Targets,
    capability: *const fn (std.mem.Allocator, ?u32, *[]const u8) anyerror!?u32,
    problem: *[]const u8,
) !bool {
    if (targets.built_sm) |sm| {
        if (sm != 70) return false;
    } else {
        if (!targets.with_kernels) return false;
        if (targets.sms.len > 0 and std.mem.indexOfScalar(u32, targets.sms, 70) == null) return false;
        const fixed_device = moss_image or std.mem.eql(u8, o.model_type, "lfm2_vl");
        const selected = (try capability(a, if (fixed_device) 0 else o.device, problem)) orelse return true;
        if (selected != 70) return false;
    }
    return product(a, io, o, moss_image, problem);
}

/// Volta serves single-GPU dense Qwen3.5 MLX affine 4-bit/group-64 text checkpoints (plain or DFlash2).
pub fn product(a: std.mem.Allocator, io: std.Io, o: api.Open, moss_image: bool, problem: *[]const u8) !bool {
    const model = if (moss_image) "MOSS-Image" else o.model_type;
    if (!std.mem.eql(u8, model, qwen35.native.model_type)) {
        problem.* = try std.fmt.allocPrint(a, "sm_70 product: {s} is not qualified; serve dense Qwen3.5 MLX affine 4-bit checkpoints", .{model});
        return true;
    }
    problem.* = if (o.tp != 1 or o.rank != 0)
        "sm_70 product: multi-GPU --tp and --rank are not qualified on Volta; serve on one GPU"
    else if (o.vision != null)
        "sm_70 product: --vision is not qualified; serve text without --vision"
    else if (o.precision == .full)
        "sm_70 product: --precision full is not qualified; use checkpoint precision"
    else if (o.mtp_drafts != null)
        "sm_70 product: --mtp-drafts is not qualified; serve plain or with a DFlash2 --drafter"
    else if (o.drafter != null and o.drafter_bits != 4)
        "sm_70 product: --drafter-bits must be 4 for the qualified DFlash2 path"
    else if (!@import("qwen35").sm70_modes.admitsGeometry(try qwen35.geometry.Geometry.read(a, io, o.dir)))
        "sm_70 product: use a dense Qwen3.5 MLX affine 4-bit/group-64 checkpoint (NVFP4, EXL3, TFQ and MoE need sm_80+)"
    else
        return false;
    return true;
}

test "sm_70 product: refuses other families, multi-GPU, vision, full precision and MTP drafts" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var problem: []const u8 = "";
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, &problem));
    a.free(problem);
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .tp = 2 }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "multi-GPU") != null);
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .precision = .full }, false, &problem));
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .mtp_drafts = 2 }, false, &problem));
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .drafter = "df", .drafter_bits = 8 }, false, &problem));
}

test "sm_70 startup: gates -Dgpu=sm_70, -Dsm=70, -Dsm=70,86 and prebuilt -Dfatbins; skips release multi-SM" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const Fake = struct {
        var calls: usize = 0;
        var cap: u32 = 70;
        fn get(_: std.mem.Allocator, _: ?u32, _: *[]const u8) anyerror!?u32 {
            calls += 1;
            return cap;
        }
    };
    var problem: []const u8 = "";
    Fake.calls = 0;
    try std.testing.expect(!try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{}, .with_kernels = false }, Fake.get, &problem));
    try std.testing.expectEqual(@as(usize, 0), Fake.calls);
    try std.testing.expect(!try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{ 80, 86, 110, 120, 121 } }, Fake.get, &problem));
    try std.testing.expectEqual(@as(usize, 0), Fake.calls);
    try std.testing.expect(try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{70} }, Fake.get, &problem));
    a.free(problem);
    try std.testing.expectEqual(@as(usize, 1), Fake.calls);
    try std.testing.expect(try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{} }, Fake.get, &problem));
    a.free(problem);
    try std.testing.expectEqual(@as(usize, 2), Fake.calls);
    Fake.cap = 86;
    try std.testing.expect(!try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{ 70, 86 } }, Fake.get, &problem));
    try std.testing.expectEqual(@as(usize, 3), Fake.calls);
}
