//! The audio front end a checkpoint asks for: preprocessor_config.json, the stored featurizer and a request's rate.
const std = @import("std");
const fields = @import("config_fields");
const mel = @import("mel");
const cfg = @import("config.zig");
const layout = @import("layout.zig");

pub const Problem = fields.Problem;
pub const Error = cfg.Error || error{ BadAudio, OutOfMemory };

/// The log-mel geometry the shared host front end (core/mel.zig) computes; only this one is admitted.
pub const host: mel.Params = .{};
/// Rates past this are refused as malformed before any comparison.
pub const max_rate = 384_000;

pub const Frontend = struct {
    sample_rate: u32,
    mels: u32,
    n_fft: u32,
    hop: u32,
    win: u32,

    /// One-sided spectrum bins, the filterbank's last axis.
    pub fn bins(f: Frontend) usize {
        return f.n_fft / 2 + 1;
    }
};

fn refuse(p: *Problem, e: Error, comptime fmt: []const u8, args: anytype) Error {
    var w: std.Io.Writer = .fixed(&p.bytes);
    w.print(fmt, args) catch {}; // full: the text is cut, not refused
    p.len = w.end;
    return e;
}

fn mapped(e: fields.Error) Error {
    return switch (e) {
        error.BadConfigField => error.BadConfig,
    };
}

/// An optional geometry key: absent is the host value, present must equal it.
fn pinned(r: fields.Reader, key: []const u8, want: usize) Error!u32 {
    const got = (r.optionalInt(u32, key, .refused, .{ .min = 1, .max = cfg.max_dim }) catch |e| return mapped(e)) orelse
        return @intCast(want);
    if (got != want) return refuse(r.problem, error.Unsupported, "{s}: {s} is {d}, the host front end computes {d}", .{ r.source, key, got, want });
    return got;
}

/// The admitted front end for `enc`: a 16 kHz rate and the encoder's mel count; keys it does not read are left alone.
pub fn parse(gpa: std.mem.Allocator, json: []const u8, enc: cfg.Encoder, p: *Problem) Error!Frontend {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return refuse(p, error.BadConfig, "preprocessor_config.json is not JSON ({s})", .{@errorName(e)}),
    };
    defer parsed.deinit();
    if (parsed.value != .object) return refuse(p, error.BadConfig, "preprocessor_config.json is not an object", .{});
    const r: fields.Reader = .{ .object = parsed.value.object, .source = "preprocessor_config.json", .problem = p };
    const rate = r.requiredInt(u32, "sampling_rate", .{ .min = 1, .max = max_rate }) catch |e| return mapped(e);
    if (rate != host.sample_rate)
        return refuse(p, error.Unsupported, "{s}: sampling_rate is {d} Hz, the host front end runs {d} Hz", .{ r.source, rate, host.sample_rate });
    const mels = r.requiredInt(u32, "feature_size", .{ .min = 1, .max = cfg.max_dim }) catch |e| return mapped(e);
    if (mels != enc.mels)
        return refuse(p, error.Layout, "{s}: feature_size {d} is not the encoder's num_mel_bins {d}", .{ r.source, mels, enc.mels });
    return .{
        .sample_rate = rate,
        .mels = mels,
        .n_fft = try pinned(r, "n_fft", host.n_fft),
        .hop = try pinned(r, "hop_length", host.hop),
        .win = try pinned(r, "win_length", host.win_length),
    };
}

/// The stored featurizer, when present, against the front end: filterbank [1, mels, bins] and window [win].
pub fn featurizer(f: Frontend, names: []const []const u8, entries: []const layout.Entry, p: *layout.Problem) layout.Error!void {
    std.debug.assert(names.len == entries.len);
    const want = [_]struct { []const u8, []const usize }{
        .{ layout.ignored_prefix ++ "fb", &.{ 1, f.mels, f.bins() } },
        .{ layout.ignored_prefix ++ "window", &.{f.win} },
    };
    for (names, entries) |name, e| for (want) |w| {
        if (!std.mem.eql(u8, name, w[0])) continue;
        if (e.rank == w[1].len and std.mem.eql(usize, e.shape[0..e.rank], w[1])) continue;
        var out: std.Io.Writer = .fixed(&p.bytes);
        out.print("{s}: shape {any}, the front end implies {any}", .{ name, e.shape[0..e.rank], w[1] }) catch {};
        p.len = out.end;
        return error.BadShape;
    };
}

/// A request's audio rate: the front end does not resample, so only its own rate is taken.
pub fn admitRate(f: Frontend, rate: u32, p: *Problem) Error!void {
    if (rate == 0) return refuse(p, error.BadAudio, "audio: a sample rate of 0 Hz", .{});
    if (rate != f.sample_rate) return refuse(p, error.BadAudio, "audio: {d} Hz, the front end takes {d} Hz and does not resample", .{ rate, f.sample_rate });
}
