//! `tensorfold doctor --snapshot FILE.tfsnap`: a frozen session checked exactly, without a model.
const std = @import("std");
const hib = @import("core").agent_hibernate;
const Allocator = std.mem.Allocator;

/// The check's result; a failed one names the step and the error, and carries no hashes it did not establish.
pub const Proof = struct {
    status: []const u8,
    failed_step: ?[]const u8 = null,
    failure: ?[]const u8 = null,
    file_bytes: u64 = 0,
    file_sha256: ?[]const u8 = null,
    state_sha256: ?[]const u8 = null,
    refreeze_state_sha256: ?[]const u8 = null,
    refreeze_file_identical: ?bool = null,
    fork_parent_sha256: ?[]const u8 = null,
    fork_pages_shared: ?u32 = null,

    pub fn exact(p: Proof) bool {
        return std.mem.eql(u8, p.status, "exact");
    }
};

fn hex(a: Allocator, digest: [32]u8) Allocator.Error![]const u8 {
    return a.dupe(u8, &std.fmt.bytesToHex(digest, .lower));
}

fn failed(step: []const u8, e: anyerror, bytes: usize) Proof {
    return .{ .status = "failed", .failed_step = step, .failure = @errorName(e), .file_bytes = bytes };
}

/// Reads `path` (at most the format's limit) and checks it; an unreadable file is a failed proof, not an error.
pub fn proveFile(a: Allocator, gpa: Allocator, io: std.Io, path: []const u8) Allocator.Error!Proof {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(hib.format.max_snapshot_bytes)) catch |e| return failed("read", e, 0);
    defer gpa.free(bytes);
    return prove(a, gpa, bytes);
}

/// The outer checksum, a thaw that re-derives the state hash, a refreeze to that hash, and a fork linked to it.
pub fn prove(a: Allocator, gpa: Allocator, bytes: []const u8) Allocator.Error!Proof {
    const info = hib.inspect(bytes) catch |e| return failed("inspect", e, bytes.len);
    var thawed = hib.thaw(gpa, bytes, null, null) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return failed("thaw", e, bytes.len),
    };
    defer thawed.deinit();
    var again = hib.freeze(gpa, thawed.view()) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return failed("refreeze", e, bytes.len),
    };
    defer again.deinit();
    if (!std.mem.eql(u8, &again.state_sha256, &info.header.state_sha256)) return failed("refreeze", error.StateHashChanged, bytes.len);
    var pool = hib.CowPagePool.init(gpa, 64 << 10);
    defer pool.deinit();
    var root = try hib.CowSession.initFromThawed(gpa, &pool, &thawed);
    defer root.deinit();
    var child = try root.fork(root.branch_id +% 1);
    defer child.deinit();
    if (!std.mem.eql(u8, &child.parent_state_sha256, &info.header.state_sha256)) return failed("fork", error.ForkParentMismatch, bytes.len);
    if (!std.mem.eql(hib.cow_fork.PageId, child.kv_pages.items, root.kv_pages.items)) return failed("fork", error.ForkPagesDiffer, bytes.len);
    return .{
        .status = "exact",
        .file_bytes = bytes.len,
        .file_sha256 = try hex(a, info.file_sha256),
        .state_sha256 = try hex(a, info.header.state_sha256),
        .refreeze_state_sha256 = try hex(a, again.state_sha256),
        .refreeze_file_identical = std.mem.eql(u8, &again.file_sha256, &info.file_sha256),
        .fork_parent_sha256 = try hex(a, child.parent_state_sha256),
        .fork_pages_shared = @intCast(child.kv_pages.items.len),
    };
}

pub fn writeHuman(out: *std.Io.Writer, p: Proof) !void {
    if (p.exact()) {
        try out.print("Snapshot: exact ({d} bytes); state {s}\n", .{ p.file_bytes, p.state_sha256.? });
        return out.print("          thaw and refreeze give the same state hash; a fork shares all {d} KV page(s)\n", .{p.fork_pages_shared.?});
    }
    try out.print("Snapshot: FAILED at {s} ({s})\n", .{ p.failed_step.?, p.failure.? });
}
