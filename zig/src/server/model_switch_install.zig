//! `--allow-switch`'s install and teardown (#4816): the startup generation, its owned metadata and the shutdown wait.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const log = @import("log.zig");
const cli_args = @import("cli_args.zig");
const idle_unload = @import("idle_unload.zig");
const switch_text = @import("model_switch_text.zig");
const Generation = @import("model_switch_generation.zig").Generation;
const model_text = @import("model_text.zig");
const model_switch = @import("model_switch.zig");
const Server = @import("server.zig").Server;

/// What serve.run knows at startup about the model it serves: the facts a switch publishes and compares against.
pub const Startup = struct {
    served: []const u8,
    dir: []const u8,
    model_type: []const u8,
    text: model_text.Text,
    /// The live tokenizer's identity (HfText.identity); null when this server runs without a checkpoint text.
    text_identity: ?[32]u8 = null,
    /// A host test's fully resolved identity, which stands in for the live text.
    identity: ?switch_text.Identity = null,
    family_ok: ?*const fn (model_type: []const u8) bool = null,
    environ: ?*const std.process.Environ.Map = null,
    owned_baseline: ?api.Owned = null,
    plan_make: ?*const fn (a: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) anyerror!?api.Plan = null,
    owned: ?*const fn () api.Owned = null,
};

/// Publishes the switch state `--allow-switch` adds, reusing a caller's `existing` (host tests) or allocating one.
pub fn install(srv: *Server, existing: ?*model_switch.Switch, args: cli_args.Args, re: idle_unload.Reopen, startup: Startup) void {
    const sw = existing orelse blk: {
        const held = srv.gpa.create(model_switch.Switch) catch {
            log.line("--allow-switch: out of memory; the switch route stays off", .{});
            return;
        };
        held.* = .{ .re = re }; // gpa.create hands back undefined bytes: every field starts at its default
        srv.switch_owned = true;
        break :blk held;
    };
    sw.args = args;
    sw.re = re;
    sw.template_fixed = args.chat_template != null;
    sw.family_ok = startup.family_ok;
    sw.drain_s = drainSeconds(startup.environ);
    if (sw.owned_baseline == null) sw.owned_baseline = startup.owned_baseline;
    if (sw.plan_make == null) sw.plan_make = startup.plan_make;
    if (sw.owned == null) sw.owned = startup.owned;
    // the first generation owns the startup name, folder, family and text identity, as later ones own theirs
    const gen = Generation.create(srv.gpa) catch {
        log.line("--allow-switch: out of memory; the switch route stays off", .{});
        return;
    };
    const identity = startup.identity orelse switch_text.capture(srv.gpa, srv.io, .{ .text = startup.text, .tokenizer = startup.text_identity, .dir = startup.dir });
    gen.adopt(.{ .name = startup.served, .dir = startup.dir, .model_type = startup.model_type, .text = identity }) catch {
        gen.destroy();
        log.line("--allow-switch: out of memory; the switch route stays off", .{});
        return;
    };
    sw.gens.append(srv.gpa, gen) catch {
        gen.destroy();
        log.line("--allow-switch: out of memory; the switch route stays off", .{});
        return;
    };
    sw.gen = gen;
    sw.live = gen.text;
    srv.switch_state = sw;
}

/// Removes the switch before the process's last readers and the idle manager's own slices go; safe to call twice.
pub fn detach(srv: *Server) void {
    const sw = srv.switch_state orelse return;
    srv.switch_state = null;
    idle_unload.stopServer(srv); // the manager may name a slice in this switch's buffers: stop it first
    if (sw.stand_in) |stub| idle_unload.destroyStandIn(srv.gpa, stub);
    for (sw.gens.items) |g| g.destroy(); // the folder holds and the config's names end with the process
    // a generation a failed append kept out of the list is still the current one: it is freed here too
    if (sw.gen) |current| {
        var listed = false;
        for (sw.gens.items) |g| listed = listed or g == current;
        if (!listed) current.destroy();
    }
    sw.gens.deinit(srv.gpa);
    if (srv.switch_owned) srv.gpa.destroy(sw);
    srv.switch_owned = false;
}

/// Waits for an accepted switch to finish before shutdown touches the engine it may be swapping; false: still busy.
pub fn settle(srv: *Server, io: std.Io) bool {
    const sw = srv.switch_state orelse return true;
    var waited: u32 = 0;
    while (sw.busy.load(.acquire) and waited < 600) : (waited += 1)
        std.Io.sleep(io, .fromMilliseconds(50), .awake) catch {};
    return !sw.busy.load(.acquire);
}

/// The status every surface reads while a switch holds the engine lock: no closed-engine read reaches a caller.
pub fn readStatus(srv: *Server, out: *api.Status, stream_tokens: []u32) void {
    const held = model_switch.lockRead(srv);
    defer model_switch.unlockRead(srv);
    if (held) {
        out.* = .{ .healthy = false }; // between models: the stand-in's honest answer, and no closed-engine read
        return;
    }
    if (srv.idle_manager) |m| return m.readStatus(srv, out, stream_tokens);
    srv.engine.status(out, stream_tokens);
}

/// TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S through the strict table, read once at startup; unset or blank keeps 120 s.
pub fn drainSeconds(environ: ?*const std.process.Environ.Map) u64 {
    const raw = if (environ) |m| m.get("TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S") else null;
    return @import("sys").environment.value(u64, "TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S", raw, model_switch.default_drain_s) catch model_switch.default_drain_s;
}

/// Whether the server can still serve: ready and a transition are ok (the server answers), a failed switch is not.
pub fn healthy(sw: *const model_switch.Switch) bool {
    return sw.state.load(.acquire) != .switch_failed;
}

/// A request that borrows the engine outside the gate: counted before the transition, so a drain waits for it.
pub const LeaseError = enum { draining, switching };

pub fn enter(srv: *Server) ?LeaseError {
    _ = srv.generating.fetchAdd(1, .seq_cst);
    if (srv.draining.load(.seq_cst)) {
        _ = srv.generating.fetchSub(1, .seq_cst);
        return .draining;
    }
    if (srv.switch_state) |sw| if (model_switch.switching(sw)) {
        _ = srv.generating.fetchSub(1, .seq_cst);
        return .switching;
    };
    return null;
}

pub fn leave(srv: *Server) void {
    _ = srv.generating.fetchSub(1, .seq_cst);
}
