//! `tensorfold fit MODEL [--json]`: the serve request priced from metadata and a non-loading measurement, as a receipt.
const std = @import("std");
const core = @import("core");
const fit_request = core.fit_request;
const fit_contract = core.fit_contract;
const fit_receipt = core.fit_receipt;
const fit_checkpoint = core.fit_checkpoint;

pub const runtime = @import("fit_runtime.zig");

pub const usage = "       tensorfold fit MODEL [--json] [--context N] [--parallel N|auto] [--prompt-cache-gib GIB] [--kv-cache bf16|fp8]\n";

pub const Parsed = struct { model: []const u8, json: bool = false, flags: fit_request.Flags = .{} };

/// MODEL first, then serve's own spelling of each setting; null for an unknown flag or a missing value.
pub fn parse(args: []const []const u8) ?Parsed {
    if (args.len == 0 or std.mem.startsWith(u8, args[0], "--")) return null;
    var p: Parsed = .{ .model = args[0] };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const name = args[i];
        if (std.mem.eql(u8, name, "--json")) {
            p.json = true;
            continue;
        }
        i += 1;
        if (i >= args.len) return null;
        const v = args[i];
        if (std.mem.eql(u8, name, "--context")) {
            p.flags.context = std.fmt.parseInt(i64, v, 10) catch return null;
        } else if (std.mem.eql(u8, name, "--parallel")) {
            p.flags.parallel = v;
            p.flags.parallel_named = true;
        } else if (std.mem.eql(u8, name, "--prompt-cache-gib")) {
            p.flags.prompt_cache_gib = std.fmt.parseFloat(f64, v) catch return null;
        } else if (std.mem.eql(u8, name, "--kv-cache")) {
            p.flags.kv_cache = kvNamed(v);
        } else return null;
    }
    return p;
}

/// Where a family's limits and priced costs and a backend's measurement come from: the build's engines, or a test's.
pub const Source = struct {
    ctx: *const anyopaque,
    family: *const fn (ctx: *const anyopaque, a: std.mem.Allocator, meta: fit_checkpoint.Metadata) anyerror!?fit_contract.Family,
    measure: *const fn (ctx: *const anyopaque, a: std.mem.Allocator, io: std.Io) anyerror!fit_contract.Measured,
};

/// The receipt for `dir` under `flags`: metadata and family validation, one measurement, one decision; no engine or device weights.
pub fn receipt(a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: fit_request.Flags, source: Source) !fit_receipt.Receipt {
    var identity: fit_receipt.Identity = .{ .checkpoint = @splat(0), .format = "", .family = "", .backend = "", .architecture = "" };
    const request = fit_request.fromFlags(flags) catch |e| return stopped(identity, .{}, .usage, flagProblem(e));
    var problem: fit_checkpoint.Problem = .{ .reason = .invalid_checkpoint, .detail = "" };
    const meta = try fit_checkpoint.read(a, io, dir, &problem) orelse return stopped(identity, request, problem.reason, problem.detail);
    identity.checkpoint = meta.identity;
    identity.format = meta.format;
    const measured = try source.measure(source.ctx, a, io);
    identity.backend = measured.backend;
    identity.architecture = measured.architecture;
    identity.ranks = @intCast(@max(1, deviceCount(measured)));
    const family = try source.family(source.ctx, a, meta);
    const unmeasured = if (measured.blocked) |b| b.reason == .measurement_unavailable else false;
    const blocked: ?fit_contract.Blocked = (if (unmeasured) null else measured.blocked) orelse if (family == null)
        .{ .reason = .unsupported_architecture, .detail = try std.fmt.allocPrint(a, "no registered family serves model_type {s}", .{meta.model_type}) }
    else
        null;
    return fit_contract.decide(.{ .identity = identity, .request = request, .blocked = blocked, .unmeasured = if (unmeasured) measured.blocked else null, .family = family, .domains = measured.domains, .measured_at_ns = measured.measured_at_ns });
}

fn flagProblem(e: fit_request.FlagError) []const u8 {
    return switch (e) {
        error.BadContext => "--context takes a whole number of tokens; 0 asks for the trained window",
        error.BadParallel => "--parallel takes auto or a whole number of streams from 1 to 4096",
        error.BadCache => "--prompt-cache-gib takes a finite, non-negative number of GiB",
        error.BadPrecision => "--kv-cache takes bf16 or fp8",
    };
}

fn stopped(identity: fit_receipt.Identity, request: fit_request.FitRequest, reason: fit_receipt.Reason, detail: []const u8) fit_receipt.Receipt {
    return .{ .reason = reason, .detail = detail, .identity = identity, .request = request };
}

fn deviceCount(m: fit_contract.Measured) usize {
    var n: usize = 0;
    for (m.domains) |d| n += @intFromBool(core.fit_domains.device(d.kind));
    return n;
}

/// The command: the receipt as canonical JSON or one plain paragraph; the exit code is the receipt's own.
pub fn run(a: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, dir: []const u8, parsed: Parsed, source: Source) !u8 {
    const r = try receipt(a, io, dir, parsed.flags, source);
    if (parsed.json) try r.writeJson(a, out) else try r.writeProse(out);
    return r.exit();
}

/// The fit flags serve's parsed arguments carry, so `serve --auto-fit` asks exactly what `fit` would.
pub fn serveFlags(args: anytype) fit_request.Flags {
    return .{
        .context = args.context,
        .parallel = args.parallel,
        .parallel_named = args.parallel_named or !std.ascii.eqlIgnoreCase(std.mem.trim(u8, args.parallel, " "), "auto"),
        .prompt_cache_gib = args.prompt_cache_gib,
        .kv_cache = kvNamed(args.kv_cache),
        .residency_named = args.ssd_experts_gib != null or args.embedding_residency != null,
    };
}

/// Serve cannot tell `--kv-cache bf16` from its default, so both routes read bf16 as omitted; it never changes.
fn kvNamed(text: []const u8) ?[]const u8 {
    return if (std.mem.eql(u8, text, "bf16")) null else text;
}

/// The serve settings a fitting receipt fills: an omitted context takes the plan's; every named setting stays as given.
pub fn serveContext(r: fit_receipt.Receipt) ?i64 {
    if (r.reason != .fits or r.request.context != .omitted) return null;
    return r.context;
}

test {
    _ = @import("fit_test.zig");
    _ = runtime;
}
