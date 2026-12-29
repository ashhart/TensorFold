//! DeepSeek-V4.1's Metal entry point for the native server: a release checkpoint served through the lane core.
const std = @import("std");
const api = @import("engine_api");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");

const serve_lanes = host.serve_lanes;
const env = @import("sys").environment;
const Allocator = std.mem.Allocator;

pub const backends: []const []const u8 = &.{"metal"};
/// This family submits through Metal 4 (where the Mac has it): the server compiles the wrapper's Metal 4 path in.
pub const metal4 = true;
pub const families: []const api.Family = &.{.{ .model_type = "deepseek_v41", .formats = &.{ "fp8", "exl3" }, .raw_text = false }};

pub fn chip(_: Allocator) ?[]const u8 {
    return null;
}

/// Slot precedence: a stage link is one seat; a fixed --parallel wins; else TF_DSV41_SLOTS may override.
pub fn resolveSlots(stage_link_set: bool, lanes_fixed: bool, lanes: u32, env_slots: ?u32) u32 {
    return pkg.serve.resolveSlots(stage_link_set, lanes_fixed, lanes, env_slots);
}

/// The engine for `o.dir`, or null with `problem` set (the native_engines contract).
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (@import("sys").experimental.refusal(o.model_type, env.Process.get(.{}, "TF_EXPERIMENTAL")) != null) {
        problem.* = "DeepSeek-V4.1 on Metal is experimental: its served lanes have no whole-model gate yet; set TF_EXPERIMENTAL=deepseek to opt in";
        return null;
    }
    if (!std.mem.eql(u8, o.model_type, "deepseek_v41")) {
        problem.* = try std.fmt.allocPrint(a, "this build serves deepseek_v41 checkpoints only, not {s}", .{o.model_type});
        return null;
    }
    const stage_link = try env.path("TF_DSV41_STAGE_LINK", env.Process.get(.{}, "TF_DSV41_STAGE_LINK"));
    // TF_DSV41_CONTEXT/SLOTS are the tool/test spelling; explicit flags win and a stage link owns one slot.
    const env_context = if (o.context == null) try env.read(?u64, "TF_DSV41_CONTEXT", null) else null;
    const env_slots = if (stage_link == null and !o.lanes_fixed) try env.read(?u32, "TF_DSV41_SLOTS", null) else null;
    if (env_slots) |n| if (n != o.lanes) std.log.info("dsv41 metal: TF_DSV41_SLOTS={d} overrides --parallel {d}", .{ n, o.lanes });
    const slots: u32 = resolveSlots(stage_link != null, o.lanes_fixed, o.lanes, env_slots);
    // prompts in steps with --decode-share above 0 or another slot (serve_lanes.stepsFor); bad settings refused
    const steps = serve_lanes.stepsFor(o.decode_share, slots) catch |e| {
        problem.* = switch (e) {
            error.BadDecodeShare => try std.fmt.allocPrint(a, "--decode-share {d}: expected a share from 0 to under 1", .{o.decode_share.?}),
            else => try env.describe(a, "TF_DSV41_PREFILL_PIECES", env.Process.get(.{}, "TF_DSV41_PREFILL_PIECES") orelse ""),
        };
        return null;
    };
    const context: ?u64 = if (o.context) |c| @intCast(@max(c, 1)) else env_context;
    const opts: pkg.boot.Options = .{
        .slots = slots,
        .context = context,
        .drafts = o.drafts,
        .cache_bytes = if (stage_link != null) 0 else if (o.prompt_cache_gib) |g| @intFromFloat(@max(g, 0) * (1 << 30)) else null,
        .vision = stage_link == null and o.vision != null,
        .image_tokens = if (o.vision) |v| v.image_tokens else 4096,
        .max_images = if (o.vision) |v| v.max_images else 4,
        .video = if (stage_link == null) o.vision else null,
        .small = try env.read(bool, "TF_DSV41_SMALL", false),
        .steps = if (stage_link != null) false else steps,
        .decode_share = o.decode_share,
        .round_prof = try env.read(bool, "TF_DSV41_ROUND_PROF", false),
        .pool_tokens = if (stage_link != null) null else try env.read(?u64, "TF_DSV41_POOL_TOKENS", null),
        .stage_link = stage_link,
        .nax_turbo = try env.read(bool, "TF_DSV41_NAX_TURBO", true),
    };
    var bound = if (o.remote_prefill.on()) try @import("core").checkpoint_identity.Bound.stamp(gpa, io, o.dir) else null;
    defer if (bound) |*bn| bn.deinit();
    var bound_opts = opts;
    if (bound) |*bn| bound_opts.bound = bn;
    const m = pkg.boot.Boot.open(gpa, io, o.dir, bound_opts) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the DeepSeek-V4.1 Metal engine cannot load {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
    const s = serve_lanes.Served.open(gpa, io, m.model(), o.dir, o.context) catch |e| {
        m.model().close(m);
        problem.* = try std.fmt.allocPrint(a, "the DeepSeek-V4.1 Metal engine cannot start its lanes ({s})", .{@errorName(e)});
        return null;
    };
    if (bound) |*bn| bn.referenced() catch |e| {
        serve_lanes.Served.close(s);
        problem.* = try std.fmt.allocPrint(a, "the DeepSeek-V4.1 Metal engine cannot attach {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
    return .{ .engine = s.engine(), .close = serve_lanes.Served.close, .ctx = s, .halt = serve_lanes.Served.halt };
}
