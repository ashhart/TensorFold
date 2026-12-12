//! ACE-Music-V1-Flash Metal serve open gate: validates flags and launches the native music host.
const std = @import("std");
const api = @import("engine_api");
const host = @import("ace_music_host.zig");
const Allocator = std.mem.Allocator;

pub fn openMetal(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    if (o.cfg_enabled or o.cfg_batched) {
        problem.* = "ACE-Music-V1-Flash is served without guidance: serve without --cfg";
        return null;
    }
    if (o.tp != 1 or o.rank != 0 or (o.device != null and o.device.? != 0) or (o.segments != null and o.segments.? != 1)) {
        problem.* = "ACE-Music-V1-Flash serves on one Mac GPU without tensor parallelism: use device 0 and one segment";
        return null;
    }
    if (o.vision != null or o.precision != null or o.record != null or o.recall or o.learn != null or
        o.learn_conversations or o.speed_up != null or o.slide or o.drafter != null or
        o.mtp_drafts != null or o.mtp_confidence != null or o.policy.len != 0)
    {
        problem.* = "ACE-Music-V1-Flash does not support --vision, --learn, --slide, --speed-up, or external drafter flags";
        return null;
    }
    return host.open(gpa, io, o.dir, .{ .loop_depth = 2, .load_drafter = true }) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the native ACE-Music-V1-Flash Metal engine could not load the checkpoint ({s})", .{@errorName(e)});
        return null;
    };
}
