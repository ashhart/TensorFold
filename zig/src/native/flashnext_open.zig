//! Flash Next Metal admission and selection of the single-reply or shared host.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const flashnext = @import("flashnext_host.zig");
const fsr_options = @import("fsr_options.zig");
const spill = @import("metal_spill.zig");
const linkProblem = @import("metal_link.zig").problem;
const Allocator = std.mem.Allocator;

/// Flash Next uses the dump named by TF_FLASHNEXT_DUMP, or the checked-in kernels when that variable is unset.
pub fn openFlashNext(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    if (fsr_options.refuse(o, problem)) return null;
    const dump: ?[]const u8 = platform.environment.rawText("TF_FLASHNEXT_DUMP");
    const admitted = tf.flashnext_engine.checkAdmitted(a, io, o.dir) catch |err| {
        problem.* = tf.flashnext_engine.quantizationProblem(err) orelse try std.fmt.allocPrint(a, "the native Flash Next engine cannot admit {s} ({s})", .{ o.dir, @errorName(err) });
        return null;
    };
    const paired = o.speed_up != null or std.c.getenv("TF_FLASHNEXT_TP") != null;
    if (tf.flashnext_engine.openRefusal(admitted, paired, o.learn != null or o.learn_conversations, o.mtp_drafts, o.mtp_confidence)) |text| {
        problem.* = text;
        return null;
    }
    const s = admitted.shape;
    if (s.id == .agnes_198b and o.vision != null) {
        problem.* = "--vision is not supported for Agnes 3.1 Pro on Metal yet; serve without --vision";
        return null;
    }
    const drafter = if (o.drafts) o.drafter else null;
    if (drafter != null) if (@import("flashnext_dflash.zig").refusal(o, paired or dump != null, s.hidden == 2560)) |why| {
        problem.* = why;
        return null;
    };
    const external: ?@import("flashnext_dflash.zig").Options = if (drafter) |path|
        .{ .path = path, .name = o.drafter_name orelse path, .bits = o.drafter_bits }
    else
        null;
    const fz = tf.flashnext_replay;
    const margin: i64 = tf.flashnext_engine.MARGIN;
    const window: i64 = o.context orelse @intCast(s.defaultCapacity());
    const max_window: i64 = @intCast(s.maxWindow());
    if (window < 0 or window > max_window) {
        problem.* = if (s.allowsYarn() and !s.yarn_always)
            try std.fmt.allocPrint(a, "--context {d} exceeds this model's {d}-token window and its YaRN x{d} reach ({d})", .{ window, s.trained, s.yarn_factor, max_window })
        else
            try std.fmt.allocPrint(a, "--context {d} exceeds {s}'s {d}-token window", .{ window, s.name, max_window });
        return null;
    }
    const choice = fsr_options.apply(o, try fz.window_config.planForShape(s, window, margin, paired));
    if (choice.refusal) |text| {
        problem.* = text;
        return null;
    }
    const cap: i64 = @intCast(choice.settings.capacity);
    if (choice.settings.horizon) |h| if (choice.settings.paged() == null)
        std.log.info("--horizon-kv: {d} tokens a conversation fit in the {d} kept in memory, so the folder is not used", .{ cap, h.window });
    const learn = spill.flashnext(o);
    const writes_behind = spill.writesBehind(o);
    if (tf.flashnext_batch_meta.refusal(o.lanes_fixed, o.lanes, paired, writes_behind)) |text| {
        problem.* = text;
        return null;
    }
    if (external == null and tf.flashnext_batch_meta.shared(o.lanes_fixed, o.lanes, paired, writes_behind)) {
        var why: []const u8 = "";
        const shared: ?api.Opened = shared: {
            const opened = @import("flashnext_batch_host.zig").openConfigured(gpa, io, o.dir, dump, if (window > 0) @min(window, cap - margin) else cap - margin, if (o.lanes_fixed) o.lanes else tf.flashnext_replay.MAXR, o.lanes_fixed, o.prompt_cache_gib, o.prompt_cache_over_cap, o.decode_share, o.vision, learn, a, &why, choice.settings) catch |err| {
                problem.* = tf.flashnext_engine.quantizationProblem(err) orelse fsr_options.horizonProblem(err) orelse if (err == error.CacheOverCap or why.len > 0) why else if (err == error.BadLoadLimit) "FLASHNEXT_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 70% of RAM" else if (err == error.OverMemoryLimit) "the native Flash Next batching engine cannot open (OverMemoryLimit): the sessions and the given prompt cache do not fit under the load limit (70% of RAM, or FLASHNEXT_LOAD_LIMIT_GB) past the loaded model; fewer streams, a smaller --context or --prompt-cache-gib, or a higher FLASHNEXT_LOAD_LIMIT_GB" else try std.fmt.allocPrint(a, "the native Flash Next batching engine cannot open ({s})", .{@errorName(err)});
                return null;
            };
            break :shared opened;
        };
        if (shared) |opened| return opened;
    }
    if (choice.settings.paged() != null) {
        problem.* = "--horizon-kv serves through shared rounds, which this server's options turn off";
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var why: []const u8 = "";
    const h = flashnext.openConfigured(gpa, io, o.dir, dump, window, o.speed_up, if (external != null) 0 else o.prompt_cache_gib, o.prompt_cache_over_cap, learn, o.vision, a, &why, external, choice.settings) catch |e| {
        problem.* = tf.flashnext_engine.quantizationProblem(e) orelse if (e == error.CacheOverCap or e == error.LearnOnPair or why.len > 0) why else if (linkProblem(e)) |link| try std.fmt.allocPrint(a, "the native Flash Next engine cannot load {s}: {s}", .{ o.dir, link }) else try std.fmt.allocPrint(a, "the native Flash Next engine cannot load {s} with {s} ({s})", .{ o.dir, dump orelse "(none: the checked-in kernels)", @errorName(e) });
        return null;
    };
    return .{ .engine = h.engine(), .close = flashnext.close, .ctx = h };
}
