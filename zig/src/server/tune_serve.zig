//! `tensorfold tune --run`'s device harness: one fresh serve child per setting, the corpus over its chat route.
const std = @import("std");
const core = @import("core");
const managed = @import("benchmark_server.zig");
const stream = @import("benchmark_stream.zig");
const reply = @import("tune_serve_reply.zig");
const driver = core.tune_driver;
const tune_catalog = @import("sys").tune_catalog;
const Allocator = std.mem.Allocator;

pub const Plan = struct {
    exe: []const u8,
    dir: []const u8,
    backend: []const u8,
    max_tokens: u32,
    context: ?i64 = null,
    device: ?u32 = null,
    /// The drafter serve would take (a folder or "none"); null lets serve choose as it does when unflagged.
    drafter: ?[]const u8 = null,
};

/// The child's command line: loopback, a free port, one stream, no prompt reuse, no snapshots and no recipe.
pub fn argv(a: Allocator, p: Plan) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    try out.appendSlice(a, &.{ p.exe, "serve", p.dir, "--host", "127.0.0.1", "--port", "0", "--name", reply.served_name, "--backend", p.backend });
    try out.appendSlice(a, &.{ "--no-recipe", "--snapshot-dir", "none", "--max-snapshots", "0", "--prompt-cache-gib", "0", "--parallel", "1", "--no-update-check" });
    try out.appendSlice(a, &.{ "--max-tokens", try std.fmt.allocPrint(a, "{d}", .{p.max_tokens}) });
    if (p.drafter) |d| try out.appendSlice(a, &.{ "--drafter", d });
    if (p.context) |c| try out.appendSlice(a, &.{ "--context", try std.fmt.allocPrint(a, "{d}", .{c}) });
    if (p.device) |d| try out.appendSlice(a, &.{ "--device", try std.fmt.allocPrint(a, "{d}", .{d}) });
    return out.items;
}

/// The parent's environment for a child: no cataloged knob (the baseline is the stock defaults), then `overrides`.
pub fn childEnviron(a: Allocator, parent: *const std.process.Environ.Map, overrides: []const driver.Override) !std.process.Environ.Map {
    var env = try managed.environ(a, parent);
    errdefer env.deinit();
    for (tune_catalog.knobs) |k| _ = env.orderedRemove(k.name);
    _ = env.orderedRemove("TF_TUNE_RECIPE");
    for (overrides) |ov| try env.put(ov.name, ov.value);
    return env;
}

pub const Serve = struct {
    gpa: Allocator,
    io: std.Io,
    parent: *const std.process.Environ.Map,
    child_argv: []const []const u8,
    /// Holds the children's logs and the run lock.
    work_dir: []const u8,
    startup_timeout_s: f64,
    request_timeout_s: f64 = 600,
    arena: std.heap.ArenaAllocator,
    client: std.http.Client,
    child: ?managed.Managed = null,
    url: []const u8 = "",
    /// Why the last begin or run failed, for the command's message.
    problem: []const u8 = "",
    /// A child outlived TERM and KILL: it may still hold the device and the run lock, so no child starts again.
    teardown_failed: bool = false,

    pub fn init(gpa: Allocator, io: std.Io, parent: *const std.process.Environ.Map, child_argv: []const []const u8, work_dir: []const u8, startup_timeout_s: f64) Serve {
        var client: std.http.Client = .{ .allocator = std.heap.smp_allocator, .io = io };
        client.connection_pool.free_size = 0;
        return .{ .gpa = gpa, .io = io, .parent = parent, .child_argv = child_argv, .work_dir = work_dir, .startup_timeout_s = startup_timeout_s, .arena = .init(gpa), .client = client };
    }

    pub fn deinit(s: *Serve) void {
        end(s) catch {};
        s.client.deinit();
        s.arena.deinit();
    }

    pub fn harness(s: *Serve) driver.Harness {
        return .{ .ctx = s, .evidence = .logprobs, .beginFn = begin, .runFn = run, .endFn = end };
    }

    fn begin(raw: *anyopaque, overrides: []const driver.Override) anyerror!void {
        const s: *Serve = @ptrCast(@alignCast(raw));
        try end(s);
        _ = s.arena.reset(.retain_capacity);
        const a = s.arena.allocator();
        var env = try childEnviron(a, s.parent, overrides);
        var problem: []const u8 = "";
        s.child = try managed.Managed.spawn(a, s.io, s.parent, s.child_argv, .{
            .startup_timeout_s = s.startup_timeout_s,
            .bench_dir = s.work_dir,
            .served = reply.served_name,
            .environ = &env,
            .words = .{
                .log = "tensorfold tune: could not write the serve child's log; check the recipe folder's permissions",
                .spawn = "tensorfold tune: could not start serve; check the TensorFold installation",
                .exited = "tensorfold tune: serve exited during startup; check the checkpoint and backend toolchain",
                .timed_out = "tensorfold tune: serve startup timed out after",
                .stuck = "tensorfold tune: serve did not exit after termination; cleanup is incomplete",
            },
        }, &problem);
        if (s.child == null) {
            s.problem = if (problem.len > 0) problem else "tensorfold tune: stopped";
            return error.ServeUnavailable;
        }
        s.url = try std.fmt.allocPrint(a, "{s}/v1/chat/completions", .{s.child.?.base()});
        // one unscored reply: first-use compilation and graph capture are not part of any measurement
        _ = try ask(s, "Reply with the single word: ready.", 8);
    }

    fn ask(s: *Serve, prompt: []const u8, max_tokens: u32) !reply.Reply {
        const a = s.arena.allocator();
        const body = try reply.requestBody(a, prompt, max_tokens);
        const got = stream.fetch(a, s.io, &s.client, .{ .method = .POST, .url = s.url, .body = body, .limit = 16 << 20, .timeout_s = s.request_timeout_s, .agent = "TensorFold-tune/1" });
        if (got.failed != .none) {
            s.problem = try std.fmt.allocPrint(a, "tensorfold tune: the chat request failed ({s})", .{@tagName(got.failed)});
            return error.RequestFailed;
        }
        if (got.status != 200) {
            // a 400 here is most often an engine without logprobs: without their rows no position can be compared
            s.problem = try std.fmt.allocPrint(a, "tensorfold tune: the chat request returned HTTP {d}; tuning needs token ids and logprobs from serve", .{got.status});
            return error.RequestFailed;
        }
        return reply.parse(a, got.body) catch |e| {
            s.problem = switch (e) {
                error.LogitEvidenceUnavailable => "tensorfold tune: a reply lacked some token's logprob row; no recipe",
                error.MissingTokenIds => "tensorfold tune: a reply carried no token ids",
                error.TokenIdsDisagree => "tensorfold tune: a reply's token ids disagree with its own token_sha256",
                else => "tensorfold tune: a reply could not be read",
            };
            return e;
        };
    }

    fn run(raw: *anyopaque, _: usize, prompt: []const u8, max_tokens: u32) anyerror!driver.PromptRun {
        const s: *Serve = @ptrCast(@alignCast(raw));
        const r = try ask(s, prompt, max_tokens);
        return .{ .tokens = r.tokens, .logits_sha256 = r.logits_sha256, .decode_ns = r.decode_ns, .ttft_ns = r.ttft_ns };
    }

    fn end(raw: *anyopaque) anyerror!void {
        const s: *Serve = @ptrCast(@alignCast(raw));
        if (s.child) |*c| if (c.stop()) |why| {
            s.problem = why;
            s.teardown_failed = true;
        };
        s.child = null;
        if (s.teardown_failed) return error.ChildTeardownFailed;
    }
};
