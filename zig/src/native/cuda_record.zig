//! --record on CUDA: tap selection (family default or Jacobian lens) and recorder host wrapping.
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");
const lanes = @import("lanes");
const bound = @import("cuda_bound.zig");
const Allocator = std.mem.Allocator;

pub const Shape = struct { width: usize, layer_count: u32 };
pub const Identity = struct { model_id: []const u8, revision: []const u8 };
pub const Readback = struct {
    ctx: *anyopaque,
    call: *const fn (*anyopaque, *lanes.Stream, []const u32, u64, u32) anyerror!lanes.backend.Features,
};

/// Resolved tap list for --record; owns allocated lens layers until transferred to `Recording`.
pub const Resolved = struct {
    taps: []const u32 = &.{},
    owned: ?[]u32 = null,

    pub fn deinit(r: *Resolved, gpa: Allocator) void {
        if (r.owned) |slice| gpa.free(slice);
        r.owned = null;
        r.taps = &.{};
    }
};

/// Wraps a served backend so `features` converts device-ring results to host-ready rows via `readback`.
pub const HostAdapter = struct {
    inner: lanes.backend.Backend,
    readback: ?Readback = null,
    table: lanes.backend.Backend.VTable = undefined,

    pub fn bind(p: *anyopaque) *HostAdapter {
        return @ptrCast(@alignCast(p));
    }

    pub fn backend(x: *HostAdapter) lanes.backend.Backend {
        if (x.readback == null) return x.inner;
        x.table = bound.vtable(HostAdapter, x.inner.vtable.*);
        if (x.inner.vtable.features != null) x.table.features = features;
        var b = x.inner;
        b.ptr = x;
        b.vtable = &x.table;
        return b;
    }

    fn features(p: *anyopaque, s: *lanes.Stream, rows: []const u32, start: u64, count: u32) anyerror!lanes.backend.Features {
        const x = bind(p);
        const f = try x.inner.features(s, rows, start, count);
        if (f.space == .host) return f;
        return x.readback.?.call(x.readback.?.ctx, s, rows, start, count);
    }
};

/// --record's folder, its recorder and the family's backend behind it.
pub const Recording = struct {
    dir: [:0]u8,
    owned_taps: ?[]u32 = null,
    adapter: HostAdapter,
    recorder: lanes.recorder.Recorder,
    recorded: lanes.recorder.Recorded,

    pub fn free(r: *Recording, gpa: Allocator) void {
        r.recorder.deinit();
        if (r.owned_taps) |slice| gpa.free(slice);
        gpa.free(r.dir);
        gpa.destroy(r);
    }
};

/// The rows a family's opened engine gives a recorder; a family without the field gives none.
pub fn taps(loaded: anytype) []const u32 {
    return if (@hasField(@TypeOf(loaded), "taps")) loaded.taps else &.{};
}

fn shapeOf(loaded: anytype) ?Shape {
    if (!@hasField(@TypeOf(loaded), "record_shape")) return null;
    const s = loaded.record_shape orelse return null;
    return .{ .width = s.width, .layer_count = s.layer_count };
}

fn readbackOf(loaded: anytype) ?Readback {
    if (!@hasField(@TypeOf(loaded), "readback")) return null;
    const call = loaded.readback orelse return null;
    return .{ .ctx = loaded.ctx, .call = call };
}

/// Why `dir` cannot be recorded with `rows` (null: it can); the folder is made on the way.
pub fn refusal(a: Allocator, io: std.Io, model_type: []const u8, dir: []const u8, rows: []const u32) !?[]const u8 {
    if (rows.len == 0) {
        return try std.fmt.allocPrint(a, "--record: {s} checkpoints give no rows to record on CUDA yet", .{model_type});
    }
    std.Io.Dir.cwd().createDirPath(io, dir) catch |e| {
        return try std.fmt.allocPrint(a, "--record {s}: cannot make the folder ({s})", .{ dir, @errorName(e) });
    };
    return null;
}

/// Extract `model_id` and `revision` from `.../models--<owner>--<name>/snapshots/<rev>` when present.
pub fn hfCacheIdentity(a: Allocator, dir: []const u8) !?Identity {
    const trimmed = std.mem.trimEnd(u8, dir, "/\\");
    if (trimmed.len == 0) return null;
    const rev = std.fs.path.basename(trimmed);
    if (rev.len == 0 or std.mem.eql(u8, rev, ".") or std.mem.eql(u8, rev, "..")) return null;
    const snapshots_dir = std.fs.path.dirname(trimmed) orelse return null;
    if (!std.mem.eql(u8, std.fs.path.basename(snapshots_dir), "snapshots")) return null;
    const repo_dir = std.fs.path.dirname(snapshots_dir) orelse return null;
    const repo_base = std.fs.path.basename(repo_dir);
    if (!std.mem.startsWith(u8, repo_base, "models--")) return null;
    const tail = repo_base["models--".len..];
    const sep = std.mem.indexOf(u8, tail, "--") orelse return null;
    const owner = tail[0..sep];
    const name = tail[sep + 2 ..];
    if (owner.len == 0 or name.len == 0) return null;
    return .{ .model_id = try std.fmt.allocPrint(a, "{s}/{s}", .{ owner, name }), .revision = rev };
}

/// Read target `model_id` and `revision` from `dir/config.json`, falling back to HF cache path layout.
pub fn checkpointIdentity(a: Allocator, io: std.Io, dir: []const u8, lens_path: []const u8, problem: *[]const u8) !?Identity {
    var model_id: ?[]const u8 = null;
    var revision: ?[]const u8 = null;
    const config_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    if (std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(64 << 20))) |bytes| {
        const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch {
            problem.* = try std.fmt.allocPrint(a, "--record-lens {s}: cannot parse {s}", .{ lens_path, config_path });
            return null;
        };
        if (parsed.value != .object) {
            problem.* = try std.fmt.allocPrint(a, "--record-lens {s}: {s} must be a JSON object", .{ lens_path, config_path });
            return null;
        }
        if (parsed.value.object.get("model_id")) |v| {
            if (v != .string or v.string.len == 0) {
                problem.* = try std.fmt.allocPrint(a, "--record-lens {s}: {s} model_id must be a nonempty string", .{ lens_path, config_path });
                return null;
            }
            model_id = v.string;
        }
        if (parsed.value.object.get("revision")) |v| {
            if (v != .string or v.string.len == 0) {
                problem.* = try std.fmt.allocPrint(a, "--record-lens {s}: {s} revision must be a nonempty string", .{ lens_path, config_path });
                return null;
            }
            revision = v.string;
        }
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => {
            problem.* = try std.fmt.allocPrint(a, "--record-lens {s}: cannot read {s} ({s})", .{ lens_path, config_path, @errorName(err) });
            return null;
        },
    }
    if (model_id == null or revision == null) {
        if (try hfCacheIdentity(a, dir)) |cached| {
            if (model_id == null) model_id = cached.model_id;
            if (revision == null) revision = cached.revision;
        }
    }
    if (model_id == null or revision == null) {
        problem.* = try std.fmt.allocPrint(a, "--record-lens {s}: checkpoint {s} declares no model_id/revision in config.json and is not a Hugging Face snapshot", .{ lens_path, dir });
        return null;
    }
    return .{ .model_id = model_id.?, .revision = revision.? };
}

fn lensRefusal(a: Allocator, lens_path: []const u8, target: core.jacobian_lens.Target, err: anyerror) ![]const u8 {
    return switch (err) {
        error.FileNotFound => std.fmt.allocPrint(a, "--record-lens {s}: lens file not found", .{lens_path}),
        error.LensModelMismatch => std.fmt.allocPrint(a, "--record-lens {s}: model_id does not match checkpoint {s}", .{ lens_path, target.model_id }),
        error.LensRevisionMismatch => std.fmt.allocPrint(a, "--record-lens {s}: revision does not match checkpoint {s}", .{ lens_path, target.revision }),
        error.LensWidthMismatch => std.fmt.allocPrint(a, "--record-lens {s}: matrix width does not match checkpoint hidden_size {d}", .{ lens_path, target.width }),
        error.LensLayerOutOfRange => std.fmt.allocPrint(a, "--record-lens {s}: tapped layer out of range for checkpoint with {d} layers", .{ lens_path, target.layer_count }),
        error.LensDTypeMismatch => std.fmt.allocPrint(a, "--record-lens {s}: expected BF16 Jacobian matrices", .{lens_path}),
        error.BadLensLayerName => std.fmt.allocPrint(a, "--record-lens {s}: invalid tensor name (expected J.<layer>)", .{lens_path}),
        error.BadLensMetadata => std.fmt.allocPrint(a, "--record-lens {s}: missing or invalid __metadata__ (requires model_id, revision, fit_settings)", .{lens_path}),
        error.EmptyLens => std.fmt.allocPrint(a, "--record-lens {s}: lens file contains no J.<layer> tensors", .{lens_path}),
        error.BadSafetensors => std.fmt.allocPrint(a, "--record-lens {s}: invalid or truncated safetensors file", .{lens_path}),
        else => std.fmt.allocPrint(a, "--record-lens {s}: cannot read lens file ({s})", .{ lens_path, @errorName(err) }),
    };
}

/// Resolve recording tap layers (from `--record-lens` or family defaults) and validate before serving.
pub fn resolve(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, loaded: anytype, problem: *[]const u8) !?Resolved {
    const dir = o.record orelse {
        if (o.record_lens != null) {
            problem.* = "--record-lens needs --record";
            return null;
        }
        return .{};
    };
    const default_taps = taps(loaded);
    const lens_path = o.record_lens orelse {
        if (try refusal(a, io, o.model_type, dir, default_taps)) |why| {
            problem.* = why;
            return null;
        }
        return .{ .taps = default_taps };
    };
    if (lens_path.len == 0) {
        problem.* = "--record-lens: path must not be empty";
        return null;
    }
    if (default_taps.len == 0) {
        problem.* = try std.fmt.allocPrint(a, "--record: {s} checkpoints give no rows to record on CUDA yet", .{o.model_type});
        return null;
    }
    const shape = shapeOf(loaded) orelse {
        problem.* = try std.fmt.allocPrint(a, "--record-lens: {s} checkpoints do not support lens-selected taps on CUDA yet", .{o.model_type});
        return null;
    };
    const id = (try checkpointIdentity(a, io, o.dir, lens_path, problem)) orelse return null;
    const target: core.jacobian_lens.Target = .{
        .model_id = id.model_id,
        .revision = id.revision,
        .width = shape.width,
        .layer_count = shape.layer_count,
    };
    const layers = core.jacobian_lens.readLayers(gpa, io, lens_path, target) catch |err| {
        problem.* = try lensRefusal(a, lens_path, target, err);
        return null;
    };
    errdefer gpa.free(layers);
    if (try refusal(a, io, o.model_type, dir, layers)) |why| {
        gpa.free(layers);
        problem.* = why;
        return null;
    }
    return .{ .taps = layers, .owned = layers };
}

/// Arm resolved recording taps before stream admission/reservation and account for extra tap memory.
pub fn arm(a: Allocator, loaded: anytype, served: anytype, resolved: Resolved, problem: *[]const u8) !bool {
    if (resolved.taps.len == 0) return true;
    if (served.backend.vtable.features == null) {
        problem.* = "--record: served backend exposes no features to record";
        return false;
    }
    if (served.backend.vtable.prepare_features) |prep| {
        prep(served.backend.ptr, resolved.taps) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "--record: cannot arm tap layers ({s})", .{@errorName(err)});
            return false;
        };
    }
    if (@hasField(@TypeOf(loaded), "record_extra_bytes")) {
        if (loaded.record_extra_bytes) |extra| {
            served.stream_bytes = std.math.add(usize, served.stream_bytes, extra(loaded.ctx)) catch {
                problem.* = "--record: per-stream tap buffer size overflow";
                return false;
            };
        }
    }
    return true;
}

/// A recorder writing under `dir` in front of `inner`, taking ownership of `resolved`'s lens tap slice.
pub fn open(gpa: Allocator, io: std.Io, dir: []const u8, resolved: *Resolved, loaded: anytype, inner: lanes.backend.Backend) !*Recording {
    const r = try gpa.create(Recording);
    errdefer gpa.destroy(r);
    r.dir = try gpa.dupeSentinel(u8, dir, 0);
    errdefer gpa.free(r.dir);
    r.owned_taps = null;
    r.adapter = .{ .inner = inner, .readback = readbackOf(loaded) };
    r.recorder = try .init(gpa, io, r.dir, resolved.taps);
    errdefer r.recorder.deinit();
    r.recorded = try .init(r.adapter.backend(), &r.recorder);
    r.owned_taps = resolved.owned;
    resolved.owned = null;
    return r;
}

test {
    _ = @import("cuda_record_test.zig");
}
