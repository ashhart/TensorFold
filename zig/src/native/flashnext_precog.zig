//! Request-local PreCogKV splice and native capture planning helpers for single-lane Flash Next host.
const std = @import("std");
const api = @import("engine_api");
const tf = @import("tensorfold");
const fx = tf.flashnext_engine;
const pc = api.prompt_cache;
const Host = @import("flashnext_host.zig").Host;
const Job = @import("flashnext_host.zig").Job;

pub const Mode = enum { none, splice, capture };

/// Classify whether `r` requests an external splice or native capture.
pub fn modeOf(r: *const api.Request) Mode {
    if (r.external_splice.splice_path.len > 0) return .splice;
    if (r.external_splice.capture_path.len > 0 and r.external_splice.capture_cnt > 0) return .capture;
    return .none;
}

/// Capture live native state at the configured mark if `at` matches `begin + cnt`; returns true when handled.
pub fn maybeCapture(h: *Host, r: *const api.Request, at: usize) bool {
    const ext = r.external_splice;
    if (ext.capture_path.len == 0 or ext.capture_cnt == 0) return false;
    if (at != @as(usize, ext.capture_begin) + ext.capture_cnt) return false;
    tf.flashnext_precog_splice.captureAtMark(h.eng, ext.capture_path, ext.capture_begin, ext.capture_cnt, ext.capture_flags) catch |err| {
        std.log.err("precog capture failed: {s}", .{@errorName(err)});
    };
    return true;
}

/// Prepare `plan` for external splice or native capture without polluting TensorFold's shared prompt cache.
pub fn prepare(h: *Host, job: *Job, a: std.mem.Allocator, frame: u32, cap_marks: *[1]u32, plan: *pc.Plan) !void {
    const r = job.request;
    const ext = r.external_splice;
    if (ext.splice_path.len > 0) {
        const hdr = try tf.flashnext_precog_splice.readHeader(ext.splice_path);
        var cached_prefix: usize = 0;
        if (hdr.begin > 0) if (h.cache) |*store| if (r.prompt.len + r.max_tokens + fx.MARGIN <= h.eng.r.window.capacity) {
            const prev_salt, const prev_q, const prev_f = .{ store.salt, store.image_query, store.image_frame };
            store.salt, store.image_query, store.image_frame = .{ r.cacheSalt(), r.images, frame };
            defer {
                store.salt, store.image_query, store.image_frame = .{ prev_salt, prev_q, prev_f };
            }
            const prefix_key = job.key[0..@min(job.key.len, @as(usize, hdr.begin) + 1)];
            const p_plan = store.beginUser(a, prefix_key, 0, 0, 0, &.{}, &.{}, null, &.{}) catch pc.Plan{};
            if (p_plan.from <= hdr.begin) cached_prefix = p_plan.from;
        };
        const spliced_from = try tf.flashnext_precog_splice.applySplice(h.eng, r.prompt, ext.splice_path, cached_prefix);
        plan.from = @intCast(spliced_from);
        plan.marks = &.{};
        return;
    }
    const cap_end: usize = @as(usize, ext.capture_begin) + ext.capture_cnt;
    if (cap_end == 0 or cap_end >= r.prompt.len) return error.PrecogCaptureRange;
    cap_marks[0] = @intCast(cap_end);
    plan.from = 0;
    plan.marks = cap_marks;
}
