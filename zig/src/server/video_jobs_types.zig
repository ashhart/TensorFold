//! Video store types, limits, clocks and the wire helpers shared by the store and its routes.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");

/// What one server keeps: artifact bytes, finished-job TTL, retained jobs and queued work.
pub const Limits = struct {
    bytes: usize = 512 << 20,
    ttl_ns: i96 = 60 * 60 * std.time.ns_per_s,
    max_retained: usize = 32,
    queue_depth: usize = 4,
};

/// Wall-clock fields and monotonic expiry are read from separately injectable clocks.
pub const Clock = struct {
    wall_ctx: ?*anyopaque = null,
    wall_fn: ?*const fn (?*anyopaque, std.Io) i96 = null,
    mono_ctx: ?*anyopaque = null,
    mono_fn: ?*const fn (?*anyopaque, std.Io) i96 = null,

    pub fn wall(c: Clock, io: std.Io) i96 {
        if (c.wall_fn) |f| return f(c.wall_ctx, io);
        return std.Io.Clock.real.now(io).toNanoseconds();
    }

    pub fn mono(c: Clock, io: std.Io) i96 {
        if (c.mono_fn) |f| return f(c.mono_ctx, io);
        return std.Io.Clock.awake.now(io).toNanoseconds();
    }
};

pub const Status = enum { queued, in_progress, completed, failed, cancelled };

/// One checked request, copied into the job before the HTTP thread returns.
pub const Spec = struct {
    prompt: []const u32,
    negative: []const u32 = &.{},
    width: u16,
    height: u16,
    frames: u32,
    fps: f32,
    seed: u64,
    model: []const u8,
    first_frame: ?[]const u8 = null,
    loras: []const api.LoraPick = &.{},
};

/// A started job's snapshot, or why it could not start.
pub const Start = union(enum) { queued: json.Value, full: []const u8, closed, unavailable: []const u8 };
/// A delete's verdict: the job existed and is gone from every later read.
pub const Deleted = enum { deleted, not_found };
/// What the store holds now: allocated artifact bytes (retained or pinned), finished jobs and queued work.
pub const Stats = struct { bytes: usize, retained: usize, active: usize, running: usize };
/// A retained clip with a pin count: the job owns one pin until release, a download adds one.
pub const Artifact = struct {
    bytes: []u8,
    pins: usize,
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, bytes: []u8) !*Artifact {
        const a = try gpa.create(Artifact);
        a.* = .{ .bytes = bytes, .pins = 1, .gpa = gpa };
        return a;
    }

    /// Pinned under the store mutex, so a release cannot free the bytes mid-download.
    pub fn pin(a: *Artifact) void {
        a.pins += 1;
    }

    /// Drops one pin; the final one frees the clip and returns its length so the store can uncharge it.
    pub fn unpin(a: *Artifact) usize {
        std.debug.assert(a.pins > 0);
        a.pins -= 1;
        if (a.pins != 0) return 0;
        const gpa = a.gpa;
        const len = a.bytes.len;
        gpa.free(a.bytes);
        gpa.destroy(a);
        return len;
    }
};

/// What GET /content found: the pinned artifact, a job that has none yet, or no visible job.
pub const Content = union(enum) { ok: struct { artifact: *Artifact, mime: []const u8 }, not_ready: Status, not_found };

/// The generated id shape: `video_` and 32 lowercase hex digits.
pub const id_prefix = "video_";
pub const id_len = id_prefix.len + 32;

pub fn validId(id: []const u8) bool {
    if (id.len != id_len or !std.mem.startsWith(u8, id, id_prefix)) return false;
    for (id[id_prefix.len..]) |ch| if (!(ch >= '0' and ch <= '9') and !(ch >= 'a' and ch <= 'f')) return false;
    return true;
}

/// The content type of an encoded clip, read from its container signature, never from a choice.
pub fn contentType(bytes: []const u8) []const u8 {
    if (std.mem.startsWith(u8, bytes, "YUV4MPEG2")) return "video/x-yuv4mpeg";
    if (std.mem.startsWith(u8, bytes, "OggS")) return "video/ogg";
    if (bytes.len >= 4 and std.mem.eql(u8, bytes[0..4], "\x1a\x45\xdf\xa3")) return "video/webm";
    if (bytes.len >= 12 and std.mem.eql(u8, bytes[4..8], "ftyp")) return "video/mp4";
    if (bytes.len >= 12 and std.mem.eql(u8, bytes[0..4], "RIFF") and std.mem.eql(u8, bytes[8..12], "AVI ")) return "video/x-msvideo";
    return "application/octet-stream";
}
