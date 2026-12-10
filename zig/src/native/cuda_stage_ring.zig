//! A stage ring's ranks on the native CUDA server (RFC #2005 v3 step 1): what rank 0 is asked, and a follower's run.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const qwen35 = @import("qwen35");
const environment = @import("sys").environment;
const ring = qwen35.ring;
const F = qwen35.native;

/// TF_STAGE_* set: what the Qwen3.5 lanes are asked for on a ring (null: one engine, as before).
pub fn ask(o: api.Open) ?ring.Ask {
    if (!ring.wanted()) return null;
    return .{
        .lanes = o.lanes,
        .prompt_cache = (o.prompt_cache_gib orelse 1) > 0,
        .kv_pages = ring.kvPages() or ring.kvShare(),
        .drafter = o.drafter != null,
        .vision = o.vision != null,
        .learning = o.slide or o.learn != null or o.learn_conversations or o.spill != .off or o.recall,
        .prompt_int8 = o.prompt_int8,
        .rope_yarn = o.rope_yarn != null,
        .loop_adapter = o.loop_adapter != null,
    };
}

/// TF_STAGE_* on a family the ring does not serve: its words for rank 0; null: no ring, or the family serves.
pub fn other(comptime Family: type) ?[]const u8 {
    return ring.other(Family, ring.wanted());
}

/// A follower (TF_STAGE_RANK above 0): its layers, then rank 0's rounds until rank 0 stops; null: not a follower.
pub fn follow(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?bool {
    const asked = ask(o) orelse return null;
    if ((environment.read(u32, "TF_STAGE_RANK", 0) catch 0) == 0) return null; // a bad value: the ring's own refusal
    if (!std.mem.eql(u8, o.model_type, F.model_type)) {
        problem.* = try std.fmt.allocPrint(a, "a stage ring serves {s} checkpoints on CUDA so far, not {s}", .{ F.model_type, o.model_type });
        return false;
    }
    var driver = cuda.Driver.open() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "no CUDA driver ({s})", .{@errorName(e)});
        return false;
    };
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, @intCast(o.device orelse 0));
    defer ctx.deinit();
    const context: u32 = @intCast(o.context orelse F.default_context);
    var start: ring.Start = .{ .gpa = gpa, .io = io, .ctx = &ctx, .dir = o.dir, .kv8 = o.kv8, .fit = .{ .room = null, .context = context, .drafter = null }, .lanes = o.lanes, .context = context, .loops = o.loops, .variant = o.variant };
    start.follow(asked) catch |err| {
        problem.* = F.explain(null, err) orelse try std.fmt.allocPrint(a, "stage rank stopped: {s}", .{@errorName(err)});
        return false;
    };
    return true;
}
