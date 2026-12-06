//! --record on CUDA: a recorder in front of a family's lane backend, refused before the host is made.
const std = @import("std");
const lanes = @import("lanes");
const Allocator = std.mem.Allocator;

/// --record's folder, its recorder and the family's backend behind it.
pub const Recording = struct {
    dir: [:0]u8,
    recorder: lanes.recorder.Recorder,
    recorded: lanes.recorder.Recorded,

    pub fn free(r: *Recording, gpa: Allocator) void {
        r.recorder.deinit();
        gpa.free(r.dir);
        gpa.destroy(r);
    }
};

/// The rows a family's opened engine gives a recorder; a family without the field gives none.
pub fn taps(loaded: anytype) []const u32 {
    return if (@hasField(@TypeOf(loaded), "taps")) loaded.taps else &.{};
}

/// Refuses a family that cannot provide the requested rows, prepares its taps, then makes the folder.
pub fn prepare(comptime F: type, a: Allocator, io: std.Io, dir: []const u8, o: anytype, problem: *[]const u8, backend: lanes.backend.Backend, rows: []const u32) !bool {
    if (rows.len == 0) {
        problem.* = try std.fmt.allocPrint(a, "--record: {s} checkpoints give no rows to record on CUDA yet", .{F.model_type});
        return false;
    }
    if (o.record_taps.len > 0 and !@hasField(F.Options, "record_taps")) {
        problem.* = "--record-lens: only the Qwen3.5 CUDA families take a lens's tap layers yet";
        return false;
    }
    const v = backend.vtable;
    if (v.features == null) {
        problem.* = "--record: this CUDA family gives no tapped rows to write";
        return false;
    }
    if (o.record_taps.len > 0 and v.prepare_features == null) {
        problem.* = "--record-lens: this CUDA family has no prepared tap layers";
        return false;
    }
    if (v.prepare_features) |prep| prep(backend.ptr, rows) catch |e| {
        if (e == error.RecordTapsDifferFromDrafter) {
            problem.* = "--record-lens: with --drafter, the lens must name exactly the drafter's tap layers";
        } else {
            problem.* = try std.fmt.allocPrint(a, "--record: the engine cannot prepare its recording taps ({s})", .{@errorName(e)});
        }
        return false;
    };
    std.Io.Dir.cwd().createDirPath(io, dir) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "--record {s}: cannot make the folder ({s})", .{ dir, @errorName(e) });
        return false;
    };
    return true;
}

/// A recorder writing under `dir` in front of `inner`.
pub fn open(gpa: Allocator, io: std.Io, dir: []const u8, rows: []const u32, identity: lanes.recorder.Identity, inner: lanes.backend.Backend) !*Recording {
    const r = try gpa.create(Recording);
    errdefer gpa.destroy(r);
    r.dir = try gpa.dupeSentinel(u8, dir, 0);
    errdefer gpa.free(r.dir);
    r.recorder = try .initWith(gpa, io, r.dir, rows, identity);
    errdefer r.recorder.deinit();
    r.recorded = try .init(inner, &r.recorder);
    return r;
}
