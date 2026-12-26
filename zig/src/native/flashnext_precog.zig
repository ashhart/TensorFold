//! Request-local PreCogKV splice and native capture planning helpers for single-lane Flash Next host.
const std = @import("std");
const api = @import("engine_api");
const tf = @import("tensorfold");
const fx = tf.flashnext_engine;
const pc = api.prompt_cache;
const Host = @import("flashnext_host.zig").Host;
const Job = @import("flashnext_host.zig").Job;

pub const Mode = enum { none, splice, capture };

/// Tracks single-lane capture completion and any I/O failure across `Out.marked` callbacks.
pub const Capture = struct {
    err: ?anyerror = null,
    done: bool = false,
};

/// Classify whether `r` requests an external splice or native capture.
pub fn modeOf(r: *const api.Request) Mode {
    if (r.external_splice.splice_name.len > 0) return .splice;
    if (r.external_splice.capture_name.len > 0 and r.external_splice.capture_cnt > 0) return .capture;
    return .none;
}

/// Handle `Out.marked` for splice/capture requests; returns true to bypass shared prompt-cache keeps.
pub fn onMark(cap: *Capture, h: *Host, r: *const api.Request, at: usize) bool {
    const mode = modeOf(r);
    if (mode == .none) return false;
    if (mode == .capture) {
        const ext = r.external_splice;
        const cap_end: u64 = @as(u64, ext.capture_begin) + ext.capture_cnt;
        if (at == cap_end) {
            tf.flashnext_precog_splice.captureAtMark(
                h.eng,
                ext.dir,
                ext.capture_name,
                ext.capture_begin,
                ext.capture_cnt,
                ext.capture_flags,
            ) catch |err| {
                cap.err = err;
                return true;
            };
            cap.done = true;
        }
    }
    return true;
}

/// Return any capture failure or missing-capture error after `generateFrom` finishes.
pub fn finishErr(cap: Capture, mode: Mode, cancelled: bool) ?anyerror {
    if (cap.err) |err| return err;
    if (mode == .capture and !cancelled and !cap.done) return error.PrecogCaptureRange;
    return null;
}

/// Prepare `plan` for external splice or native capture without polluting TensorFold's shared prompt cache.
pub fn prepare(h: *Host, job: *Job, a: std.mem.Allocator, frame: u32, cap_marks: *[1]u32, plan: *pc.Plan) !void {
    if (h.eng.r.tp != null) return error.PrecogUnsupportedTP;
    if (h.external != null) return error.PrecogUnsupportedDrafter;
    const r = job.request;
    if (r.images.len > 0 or r.audios.len > 0) return error.PrecogUnsupportedMedia;
    if (r.handoff != null) return error.PrecogHandoffConflict;
    const ext = r.external_splice;
    if (ext.splice_name.len > 0) {
        const hdr = try tf.flashnext_precog_splice.readHeader(ext.dir, ext.splice_name);
        var cached_prefix: usize = 0;
        const fits = r.prompt.len + r.max_tokens + fx.MARGIN <= h.eng.r.window.capacity;
        if (hdr.begin > 0) if (h.cache) |*store| if (fits) {
            const prev_salt, const prev_q, const prev_f = .{ store.salt, store.image_query, store.image_frame };
            store.salt, store.image_query, store.image_frame = .{ r.cacheSalt(), r.images, frame };
            defer {
                store.salt, store.image_query, store.image_frame = .{ prev_salt, prev_q, prev_f };
            }
            const prefix_key = job.key[0..@min(job.key.len, @as(usize, hdr.begin) + 1)];
            const p_plan = store.beginUser(a, prefix_key, 0, 0, 0, &.{}, &.{}, null, &.{}) catch pc.Plan{};
            if (p_plan.from <= hdr.begin) cached_prefix = p_plan.from;
        };
        const spliced_from = try tf.flashnext_precog_splice.applySplice(
            h.eng,
            r.prompt,
            ext.dir,
            ext.splice_name,
            cached_prefix,
        );
        plan.from = @intCast(spliced_from);
        plan.marks = &.{};
        return;
    }
    const cap_end: u64 = @as(u64, ext.capture_begin) + ext.capture_cnt;
    if (cap_end == 0 or cap_end >= r.prompt.len) return error.PrecogCaptureRange;
    _ = try tf.flashnext_precog_splice.validateCaptureFlags(ext.capture_flags, h.eng.m.has_mtp);
    cap_marks[0] = @intCast(cap_end);
    plan.from = 0;
    plan.marks = cap_marks;
}
