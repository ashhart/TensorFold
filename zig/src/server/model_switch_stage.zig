//! The candidate a `POST /v1/switch` stages (#4816): its folder, plan, text identity, hold and generation.
const std = @import("std");
const api = @import("engine_api");
const log = @import("log.zig");
const hub = @import("hub.zig");
const cli = @import("cli.zig");
const idle_unload = @import("idle_unload.zig");
const admission = @import("model_switch_admission.zig");
const switch_text = @import("model_switch_text.zig");
const plan_cache = @import("model_switch_plan_cache.zig");
const Generation = @import("model_switch_generation.zig").Generation;
const Server = @import("server.zig").Server;
const switch_mod = @import("model_switch.zig");
const Switch = switch_mod.Switch;
const Allocator = std.mem.Allocator;

/// The candidate staged for this call: every byte lives in its own arena, never in the served metadata.
pub const Stage = struct {
    arena: std.heap.ArenaAllocator,
    dir: []const u8 = "",
    model_type: []const u8 = "",
    plan: ?api.Plan = null,
    text: switch_text.Identity = .{},
    hold: ?api.originals.Hold = null,
    gen: ?*Generation = null,

    pub fn init(gpa: Allocator) Stage {
        return .{ .arena = .init(gpa) };
    }

    pub fn deinit(s: *Stage) void {
        if (s.gen) |g| g.destroy();
        s.arena.deinit();
    }
};

/// A refusal's words, shaped for the route that sends them.
pub const Why = struct {
    code: u16,
    message: []const u8,
    name: []const u8,
    pub fn send(w: Why, conn: *@import("http_conn.zig").Conn, a: Allocator) void {
        const kind = if (w.code == 400) "invalid_request_error" else "server_error";
        @import("routes.zig").sendValue(conn, a, w.code, @import("routes.zig").errorValue(a, w.message, kind, w.name) catch return);
    }
};

/// Prepares the candidate: its folder, the backend's own non-loading plan, text identity, folder hold and generation.
pub fn candidate(srv: *Server, sw: *Switch, stage: *Stage, a: Allocator, model: []const u8) ?Why {
    // before any probe: one generic refusal for every unlisted target, so nothing about the host leaks
    if (!switch_mod.allows(sw, model)) return .{ .code = 400, .message = switch_mod.not_allowed, .name = "model_not_allowed" };
    var problem: []const u8 = "";
    const resolved = hub.resolve(a, srv.io, srv.config.environ, model, &problem) catch
        return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
    if (resolved == null) return .{ .code = 400, .message = problem, .name = "unknown_model" };
    stage.dir = stage.arena.allocator().dupe(u8, resolved.?) catch return outOfMemory();
    // a startup repo id's ref can move: the pinned folder is the only one its spelling may reach un-listed
    if (switch_mod.snapshotMoved(sw, model, stage.dir))
        return .{ .code = 400, .message = "the startup target now resolves to a cached snapshot this server did not start from: name that folder in --allow-switch to switch to it", .name = "startup_snapshot_moved" };
    const sa = stage.arena.allocator();
    // the backend's own planner: the same one the cold path opens with, over this server's effective arguments
    const make = sw.plan_make orelse return .{ .code = 503, .message = "this build's backend has no non-loading checkpoint planner, so a switch cannot admit a candidate", .name = "model_plan_unavailable" };
    const candidate_type = modelType(sa, srv.io, stage.dir, &problem) orelse
        return .{ .code = 400, .message = if (problem.len > 0) problem else "the checkpoint folder holds no readable config.json", .name = "not_a_checkpoint" };
    // the cold start's own request: a rank's release aliases retire exactly as they do at startup
    const open = (if (sw.released_open) |rel| rel(sa, srv.io, stage.dir, candidate_type, sw.args) else cli.request(sa, stage.dir, candidate_type, sw.args)) catch |e| switch (e) {
        error.OutOfMemory => return outOfMemory(),
        else => return .{ .code = 400, .message = "the candidate's checkpoint request could not be built", .name = "not_a_checkpoint" },
    };
    // one plan per folder and live state; the cache keeps both fits and refusals
    const owned_now = if (sw.owned) |read| read() else api.Owned{};
    const resident = if (sw.gen) |g| g.dir else "";
    const stamp = plan_cache.stamp(sa, srv.io, stage.dir, owned_now, resident);
    const answer = sw.cache.plan(sa, srv.gpa, srv.io, stage.dir, stamp, make, open, &problem) catch |e| switch (e) {
        error.OutOfMemory => return outOfMemory(),
        else => return .{ .code = 503, .message = "the candidate's plan could not be computed", .name = "model_plan_unavailable" },
    };
    const plan = switch (answer) {
        .plan => |p| p,
        .refused => |why| return .{ .code = 503, .message = if (why.len > 0) why else "the candidate's plan cannot be established", .name = "model_plan_unavailable" },
    };
    stage.plan = plan;
    stage.model_type = sa.dupe(u8, plan.open.model_type) catch return outOfMemory();
    const live_type = if (sw.gen) |g| g.model_type else "";
    // v1 keeps this server's text, sampling and family defaults: a candidate of another family has no such plan
    if (!std.mem.eql(u8, stage.model_type, live_type))
        return .{ .code = 400, .message = sa.dupe(u8, std.fmt.allocPrint(sa, "this server serves the family '{s}'; a v1 switch keeps its text, EOS and drafter, so a candidate must be of the same family", .{live_type}) catch "the candidate is of another family") catch "the candidate is of another family", .name = "unsupported_family" };
    if (sw.family_ok) |known| if (!known(stage.model_type))
        return .{ .code = 400, .message = "this build serves no family for the checkpoint's model_type", .name = "unsupported_family" };
    // a configured drafter is priced at load by the family, not by the plan: never treat its bytes as free
    if (sw.args.drafter != null and !sw.args.no_drafts)
        return .{ .code = 503, .message = "the startup drafter's own bytes are priced by the family at load, so a candidate cannot be planned against them", .name = "model_plan_unavailable" };
    // the placement and the vision tower the backend actually resolved for the candidate, not the raw flags
    if (plan.open.tp > 1 or plan.open.rank > 0)
        return .{ .code = 400, .message = "the candidate resolves to a multi-rank placement, which a switch does not re-plan", .name = "unsupported_placement" };
    if ((plan.open.vision != null) != (srv.info.vision != null))
        return .{ .code = 400, .message = "the candidate's resolved vision tower differs from the serving model's", .name = "unsupported_placement" };
    // the candidate's text, resolved exactly as hf_text resolves the served one, against the pinned live text
    const resolved_text = switch_text.resolve(sa, srv.gpa, srv.io, stage.dir, stage.model_type, sw.template_fixed) catch
        return outOfMemory();
    stage.text = resolved_text orelse
        return .{ .code = 400, .message = "the candidate's tokenizer cannot be read, so its text cannot be compared", .name = "tokenizer_mismatch" };
    const same_text = switch_text.same(sa, sw.live, stage.text, sw.template_fixed) catch return outOfMemory();
    if (!same_text) return .{ .code = 400, .message = "the candidate's tokenizer, EOS or chat template differs: a switch keeps this server's text, so both checkpoints must serve it", .name = "tokenizer_mismatch" };
    // a parked model whose park never proved its release must not be loaded over (a close under way is waited out)
    if (srv.idle_manager) |m| if (idle_unload.parkedSettled(m) and !idle_unload.parkProven(m))
        return .{ .code = 503, .message = "the parked model's memory was not proven released: restart the server before switching", .name = "model_memory_not_released" };
    // a retry re-proves the ledger against its baseline whether or not the failed close's own proof passed
    if (sw.readings.started and sw.readings.engine_closed) {
        if (sw.owned_baseline) |baseline| if (sw.owned) |read| if (!admission.releaseProven(baseline, read(), plan.persistent))
            return .{ .code = 503, .message = "a failed candidate left memory behind: the backend ledger is not back at its pre-load baseline, so nothing loads", .name = "model_memory_not_released" };
    }
    if (sw.owned_baseline == null)
        return .{ .code = 503, .message = "this server has no backend ledger from before the model loaded, so a close cannot be proven", .name = "model_capacity_unknown" };
    // the credit is what the close returns above the pre-load baseline, per domain (never `owned - persistent`)
    const pre: api.Owned = sw.owned_baseline orelse .{};
    switch (admission.verdict(plan, .switch_preflight, pre)) {
        .fit => {},
        .unavailable => return .{ .code = 503, .message = if (plan.unavailable.len > 0 and plan.release != .none) plan.unavailable else admission.reason(.unavailable), .name = "model_plan_unavailable" },
        .placement => return .{ .code = 400, .message = admission.reason(.placement), .name = "unsupported_placement" },
        .too_large_device => return .{ .code = 413, .message = std.fmt.allocPrint(sa, "the candidate needs {d} MiB on the device and its close leaves {d} MiB of room; the current model keeps serving", .{ plan.device_need >> 20, (admission.deviceRoom(plan, .switch_preflight, pre) orelse 0) >> 20 }) catch "the candidate does not fit the device", .name = "model_does_not_fit" },
        .too_large_host => return .{ .code = 413, .message = std.fmt.allocPrint(sa, "the candidate needs {d} MiB on the host and its close leaves {d} MiB of room; the current model keeps serving", .{ plan.host_need >> 20, (admission.hostRoom(plan, .switch_preflight, pre) orelse 0) >> 20 }) catch "the candidate does not fit this host", .name = "model_does_not_fit" },
    }
    sw.plan = plan; // the release rule's documented persistent allowance comes from this candidate
    // the same model-folder hold the cold start takes, kept while the candidate is opened and serves
    stage.hold = api.originals.serving(sa, stage.dir, sw.args.slide, &problem) catch return outOfMemory();
    // a folder that cannot be locked is served unheld, exactly as the cold start serves it
    if (stage.hold == null and problem.len > 0) log.line("{s}", .{switch_mod.escapeLog(sa, problem)});
    stage.gen = Generation.create(srv.gpa) catch return outOfMemory();
    const name = hub.servedName("", model, stage.dir);
    stage.gen.?.adopt(.{ .name = name, .dir = stage.dir, .model_type = stage.model_type, .text = stage.text, .hold = stage.hold }) catch
        return outOfMemory();
    return null;
}

fn outOfMemory() Why {
    return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
}

/// The candidate's own model_type from its config.json, as a cold start reads it before its request.
fn modelType(a: Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) ?[]const u8 {
    if (@import("gguf_refusal.zig").isGguf(dir)) return @import("gguf_refusal.zig").modelType(a, io, dir, problem) catch null;
    const bytes = (@import("checkpoint_config").read(a, io, dir, problem) catch return null) orelse return null;
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return null;
    if (doc != .object) return null;
    const t = doc.object.get("model_type") orelse return null;
    return if (t == .string) t.string else null;
}
