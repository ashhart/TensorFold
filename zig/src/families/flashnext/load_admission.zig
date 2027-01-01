//! Host admission runs before the Flash Next loader allocates or initializes a device.
const std = @import("std");
const config = @import("config.zig");
const index = @import("index.zig");
const shape_mod = @import("flashnext_memory").shape;
const widths = @import("widths.zig");
const tfq3_files = @import("flashnext_memory").tfq3_files;

pub const problem = "Flash Next runtime kernels read MLX affine 2- to 8-bit weights in groups of 32, 64 or 128 (n-gram tables in groups that divide a row); the log names the first other one";

pub const stored_problem = "the checkpoint's stored weights contradict the widths its config declares, or a layout one kernel reads at one width differs; the log names the first one";
pub const speed_up_problem = "speed-up mode (two Macs) splits the 6-bit group-32 kernels only; serve this checkpoint on one Mac";
pub const scale_problem = "an n-gram table scale must be one finite, nonzero value; the log names it";
pub const shape_problem = "Flash Next Metal supports the 125B, Qwen4-35B-A3B and Agnes 3.1 Pro checkpoint shapes only; the log names the first mismatched field";
pub const runtime_shape_problem = "Qwen4-35B-A3B geometry is recognized and budgeted, but Metal execution is not enabled yet";

pub fn problemFor(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.FlashNextMemoryShortfall => @import("flashnext_memory").options,
        error.UnsupportedFlashAffineKernel, error.UnsupportedAffineBits, error.UnsupportedAffineGroup, error.UnsupportedAffineMode, error.UnsupportedQuantization => problem,
        error.InvalidAffineShape, error.InvalidAffineRank, error.InvalidAffineStorage, error.InvalidAffineWidth, error.InvalidAffineByteCount, error.UnquantizedAffineTensor, error.ExpertGateUpWidths, error.NgramTableWidths, error.LaneRowsNotFours, error.TooManyLaneMembers => stored_problem,
        error.SpeedUpNeeds6Bit32 => speed_up_problem,
        error.NgramTableScale => scale_problem,
        error.UnsupportedFlashShape => shape_problem,
        error.UnsupportedFlashShapeRuntime => runtime_shape_problem,
        error.BareTextSsdExpertsUnsupported => "--ssd-experts is not supported for the bare text tensor layout; serve without --ssd-experts",
        error.BareTextFsrTraceUnsupported => "--fsr-route-trace is not supported for the bare text tensor layout; serve without --fsr-route-trace",
        error.AgnesSsdExpertsUnsupported => "--ssd-experts and its trace are not supported for Agnes 3.1 Pro; serve without them",
        error.FlashNext35BSsdExpertsUnsupported => "--ssd-experts is not supported for Qwen4-35B-A3B; serve without --ssd-experts",
        error.FlashNext35BFsrTraceUnsupported => "--fsr-route-trace is not supported for Qwen4-35B-A3B; serve without --fsr-route-trace",
        error.FsrNeedsSingleMetalDevice => "FSR SSD residency requires one Metal device; --speed-up and TF_FLASHNEXT_TP are unsupported",
        error.ExpertPoolTooSmall, error.ActiveUnionExceedsPool => "--ssd-experts must hold a complete layer union; raise its GiB budget",
        error.CacheBypassFailed => "FSR requires F_NOCACHE; the checkpoint could not enable page-cache-bypassing reads",
        else => null,
    };
}

pub fn check(gpa: std.mem.Allocator, io: std.Io, directory: []const u8) !void {
    _ = try checkAdmitted(gpa, io, directory);
}

pub fn checkAdmitted(gpa: std.mem.Allocator, io: std.Io, directory: []const u8) !Admitted {
    var refusal: index.Refusal = .{};
    return checkWithAdmitted(gpa, io, directory, &refusal) catch |err| {
        if (refusal.width) |w| std.log.warn("{s}: {d}-bit group {d} has no Flash Next device kernel", .{ refusal.name(), w.bits, w.group });
        if (refusal.len > 0 and refusal.width == null) std.log.warn("{s}: stored affine but declared unquantized", .{refusal.name()});
        return err;
    };
}

/// What host admission learned from metadata: geometry, text layout and whether the index lists an MTP head.
pub const Admitted = struct { shape: shape_mod.Shape, has_mtp: bool, bare_text: bool = false };

/// Config and index admission for either supported shape; reads no weight shard and opens no pack directory.
pub fn inspect(gpa: std.mem.Allocator, io: std.Io, directory: []const u8, refusal: *index.Refusal) !Admitted {
    var c = try config.Config.read(gpa, io, directory);
    defer c.deinit();
    const s = shape_mod.matchConfig(&c) catch |err| {
        const near = shape_mod.nearest(&c);
        if (shape_mod.firstMismatch(&c, near)) |field| {
            std.log.warn("Flash Next config.json: unsupported shape against {s} ({s})", .{ near.name, field });
        }
        return err;
    };
    var w = try widths.Widths.init(gpa, &c);
    defer w.deinit();
    // refused before the index
    if (w.uniform() and !widths.launched(w.q.global)) return error.UnsupportedFlashAffineKernel;
    const path = try std.fs.path.join(gpa, &.{ directory, "model.safetensors.index.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 26));
    defer gpa.free(bytes);
    const tfq3 = try tfq3_files.scan(io, directory, c.layers);
    const inv = try index.admitRuntimeTfq3(gpa, bytes, &c, &w, refusal, &tfq3);
    return .{ .shape = s, .has_mtp = inv.has_mtp, .bare_text = inv.bare_text };
}

/// Reject unsupported FSR residency and trace options for bare-text or 35B checkpoints before device creation.
pub fn checkFsr(admitted: Admitted, settings: @import("window_config.zig").Settings) !void {
    if (settings.paged() != null and (admitted.has_mtp or admitted.shape.id != .qwen4_35b)) return error.HorizonNeedsQwen435B;
    if (admitted.bare_text) {
        if (settings.ssd_experts != null) return error.BareTextSsdExpertsUnsupported;
        if (settings.fsr_trace != null) return error.BareTextFsrTraceUnsupported;
    }
    if (admitted.shape.id == .qwen4_35b) {
        if (settings.ssd_experts != null) return error.FlashNext35BSsdExpertsUnsupported;
        if (settings.fsr_trace != null) return error.FlashNext35BFsrTraceUnsupported;
    }
    if (admitted.shape.id == .agnes_198b and (settings.ssd_experts != null or settings.fsr_trace != null)) return error.AgnesSsdExpertsUnsupported;
}

/// Admits the supported Flash Next checkpoint geometries (125B, Qwen4-35B-A3B and Agnes 3.1 Pro).
pub fn checkWith(gpa: std.mem.Allocator, io: std.Io, directory: []const u8, refusal: *index.Refusal) !void {
    _ = try checkWithAdmitted(gpa, io, directory, refusal);
}

pub fn checkWithAdmitted(gpa: std.mem.Allocator, io: std.Io, directory: []const u8, refusal: *index.Refusal) !Admitted {
    return inspect(gpa, io, directory, refusal);
}

/// Pre-load option refusals for an admitted checkpoint shape before opening any weight shard or device.
pub fn openRefusal(admitted: Admitted, paired: bool, has_learn: bool, mtp_drafts: ?u32, mtp_confidence: ?f64) ?[]const u8 {
    if (admitted.shape.id == .qwen4_35b) {
        if (paired) return "--speed-up (two Macs) is not supported for Qwen4-35B-A3B on Metal; serve on one Mac";
        if (has_learn) return "--learn is not supported for Qwen4-35B-A3B on Metal yet; serve without --learn or --learn-conversations";
    }
    if (admitted.shape.id == .agnes_198b) {
        if (paired) return "--speed-up (two Macs) is not supported for Agnes 3.1 Pro on Metal; serve on one Mac";
        if (has_learn) return "--learn is not supported for Agnes 3.1 Pro on Metal yet; serve without --learn or --learn-conversations";
    }
    if (!admitted.has_mtp and ((mtp_drafts orelse 0) > 0 or mtp_confidence != null)) {
        return "this Flash Next checkpoint has no MTP draft head; serve without --mtp-drafts or --mtp-confidence";
    }
    return null;
}

test {
    _ = @import("load_admission_test.zig");
    _ = @import("widths.zig");
}
