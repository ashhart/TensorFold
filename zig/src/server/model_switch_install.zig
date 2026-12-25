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
    released_open: ?*const fn (a: std.mem.Allocator, io: std.Io, dir: []const u8, model_type: []const u8, args: cli_args.Args) anyerror!api.Open = null,
};

/// Publishes the switch state `--allow-switch` adds, reusing a caller's `existing` (host tests) or allocating one.
pub fn install(srv: *Server, existing: ?*model_switch.Switch, args: cli_args.Args, re: idle_unload.Reopen, startup: Startup) void {
    const owned = existing == null;
    const sw = existing orelse blk: {
        const held = srv.gpa.create(model_switch.Switch) catch {
            log.line("--allow-switch: out of memory; the switch route stays off", .{});
            return;
        };
        held.* = .{ .re = re }; // gpa.create hands back undefined bytes: every field starts at its default
        srv.switch_owned = true;
        break :blk held;
    };
    publish(srv, sw, args, re, startup, owned) catch {
        log.line("--allow-switch: out of memory; the switch route stays off", .{});
    };
}

/// Fills the switch and its first generation; a failure frees what this call allocated, a switch of its own included.
fn publish(srv: *Server, sw: *model_switch.Switch, args: cli_args.Args, re: idle_unload.Reopen, startup: Startup, owned: bool) error{OutOfMemory}!void {
    errdefer if (owned) {
        srv.switch_owned = false;
        srv.gpa.destroy(sw);
    };
    sw.args = args;
    sw.re = re;
    sw.template_fixed = args.chat_template != null;
    // the operator's allowlist, and the startup target with the folder it resolved to, so A -> B -> A needs no flag
    sw.targets = args.allow_switch;
    sw.startup_model = std.mem.trim(u8, args.model, " \t");
    sw.family_ok = startup.family_ok;
    sw.drain_s = drainSeconds(startup.environ);
    if (sw.owned_baseline == null) sw.owned_baseline = startup.owned_baseline;
    if (sw.plan_make == null) sw.plan_make = startup.plan_make;
    if (sw.owned == null) sw.owned = startup.owned;
    if (sw.released_open == null) sw.released_open = startup.released_open;
    // the first generation owns the startup's name, folder, family, text identity, ids (`--alias`) and folder hold
    const gen = try Generation.create(srv.gpa);
    errdefer gen.destroy();
    // `adopt` dupes the captured identity into the generation's arena, so this scratch must outlive that call
    var scratch: std.heap.ArenaAllocator = .init(srv.gpa);
    defer scratch.deinit();
    const identity = startup.identity orelse switch_text.capture(scratch.allocator(), srv.io, .{ .text = startup.text, .tokenizer = startup.text_identity, .dir = startup.dir });
    try gen.adopt(.{ .name = startup.served, .dir = startup.dir, .model_type = startup.model_type, .text = identity, .ids = srv.config.model_ids });
    sw.startup_dir = gen.dir; // the generation owns the folder for the process's life
    gen.next = sw.gens; // the list allocates nothing: publishing a generation can never fail
    sw.gens = gen;
    sw.gen = gen;
    sw.live = gen.text;
    srv.switch_state = sw;
    const sc_enabled = @import("sioq_switch_env.zig").enabled() catch |e| {
        log.line("--allow-switch: invalid TF_SIOQ_SWITCH setting ({s}); SiOQ-Switch scheduler stays off", .{@errorName(e)});
        return;
    };
    if (sc_enabled) srv.switch_sched = @import("sioq_switch_sched.zig").Scheduler.create(srv, sw) catch null;
}

/// Removes the switch before the process's last readers and the idle manager's own slices go; safe to call twice.
pub fn detach(srv: *Server) void {
    if (srv.switch_sched) |sc| {
        srv.switch_sched = null;
        sc.destroy();
    }
    const sw = srv.switch_state orelse return;
    srv.switch_state = null;
    sw.cache.deinit(); // the planner answers it kept are this switch's own
    idle_unload.stopServer(srv); // the manager may name a slice in this switch's buffers: stop it first
    if (sw.stand_in) |stub| idle_unload.destroyStandIn(srv.gpa, stub);
    // the folder holds and the config's names end with the process: every generation this process published
    var node = sw.gens;
    while (node) |g| {
        node = g.next; // read the link before the node itself goes
        g.destroy();
    }
    sw.gens = null;
    sw.gen = null;
    if (srv.switch_owned) srv.gpa.destroy(sw);
    srv.switch_owned = false;
}

/// Waits out an accepted switch past its drain and unload boundary; false: it runs on, so leave its engine to the exit.
pub fn settle(srv: *Server, io: std.Io) bool {
    const sw = srv.switch_state orelse return true;
    // the switch's own drain may take `drain_s` and its unload a little more: never stop waiting before both
    const window_s = @min(sw.drain_s, model_switch.max_drain_s) +| 30;
    const window_ns = std.math.mul(i96, @intCast(window_s), std.time.ns_per_s) catch std.math.maxInt(i96);
    const deadline = window_ns +| std.Io.Clock.awake.now(io).toNanoseconds();
    while (sw.busy.load(.acquire) and std.Io.Clock.awake.now(io).toNanoseconds() < deadline)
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
    const got = @import("sys").environment.value(u64, "TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S", raw, model_switch.default_drain_s) catch model_switch.default_drain_s;
    return @min(got, model_switch.max_drain_s); // the table already refuses above 600; settle never waits past it either
}

/// Whether the server can still serve: ready and a transition are ok (the server answers), a failed switch is not.
pub fn healthy(sw: *const model_switch.Switch) bool {
    return sw.state.load(.acquire) != .switch_failed;
}

/// A request that borrows the engine outside the gate: counted before the transition, so a drain waits for it.
pub const LeaseError = enum { draining, switching };

/// One `enter` result: `taken` says whether the count is held, so a flag-off server never loses a count it never took.
pub const Lease = struct {
    taken: bool = false,
    why: ?LeaseError = null,

    pub fn release(self: Lease, srv: *Server) void {
        if (self.taken) leave(srv);
    }
};

/// `--allow-switch` only: without a switch there is nothing to protect and a plain server stays exactly `main`'s.
pub fn enter(srv: *Server) Lease {
    if (srv.switch_state == null) return .{}; // flag off: not counted, not refused, not in the stop drain
    _ = srv.generating.fetchAdd(1, .seq_cst);
    if (srv.draining.load(.seq_cst)) {
        _ = srv.generating.fetchSub(1, .seq_cst);
        return .{ .why = .draining };
    }
    if (srv.switch_state) |sw| if (model_switch.switching(sw)) {
        _ = srv.generating.fetchSub(1, .seq_cst);
        return .{ .why = .switching };
    };
    return .{ .taken = true };
}

pub fn leave(srv: *Server) void {
    _ = srv.generating.fetchSub(1, .seq_cst);
}
