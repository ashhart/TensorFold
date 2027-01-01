//! `serve --auto-fit`: the contract `tensorfold fit` prints, applied before the load; zero-flag serve is unchanged.
const std = @import("std");
const cli = @import("cli.zig");

pub const flags = [_]cli.Flag{.{ .name = "--auto-fit", .kind = .store_true, .native = true }};

/// True when `name` is `--auto-fit`.
pub fn apply(out: *cli.Args, name: []const u8) bool {
    if (!std.mem.eql(u8, name, "--auto-fit")) return false;
    out.auto_fit = true;
    return true;
}

/// Refuse settings this bounded executor cannot price, before reading a checkpoint or probing hardware.
pub fn unsupported(args: cli.Args) ?[]const u8 {
    if (args.tp != 1 or args.rank != 0 or args.segments != null)
        return "--auto-fit: --tp/--rank/--segments need a complete multi-rank cost adapter";
    if (args.device != null)
        return "--auto-fit: this executor follows the backend default GPU; --device needs its own adapter";
    if (args.ssd_experts_gib != null or args.embedding_residency != null or args.ple_on_ssd or args.horizon_kv != null)
        return "--auto-fit: --ssd-experts-gib/--embedding-residency/--ple-on-ssd/--horizon-kv have no priced placement adapter";
    if (args.drafter != null or args.mtp_drafts != null or args.vision or args.record != null)
        return "--auto-fit: --drafter/--mtp-drafts/--vision/--record need complete auxiliary-state costs";
    if (args.learn or args.handover or args.recall or args.spill_gib != null or args.confidential or args.checkpoint_slots != null or args.prompt_cache_over_cap)
        return "--auto-fit: --learn/--handover/--recall/--spill-gib/--confidential need their own cache cost adapter";
    if (args.speed_up != null or args.policy.len != 0 or !std.meta.eql(args.remote_prefill, @as(@TypeOf(args.remote_prefill), .{})))
        return "--auto-fit: --speed-up/--policy/remote prefill have no complete cost adapter";
    if (args.variant != null or args.precision != null or args.loops != null or args.loop_adapter != null or
        args.lora != null or args.loop_passes != null or args.hc_cascade != null or args.rope_yarn != null or args.slide or args.myelin or
        !std.mem.eql(u8, args.prompt_precision, "bf16"))
        return "--auto-fit: variant, precision, loop, cascade, YaRN, slide and Myelin overrides are unpriced";
    return null;
}

/// Resolve one receipt, then publish all startup settings together; stock serve never enters this path.
pub fn gate(a: std.mem.Allocator, io: std.Io, dir: []const u8, args: *cli.Args) !?[]const u8 {
    if (!args.auto_fit) return null;
    if (unsupported(args.*)) |why| return why;
    const source = @import("checkpoint_cli").fit_source.source(a, io, dir) catch |e|
        return @import("checkpoint_cli").fit.runtime.failure(e);
    return gateWithSource(a, io, dir, args, source);
}

/// The production receipt/application seam with an injected family/probe for bounded host regressions.
pub fn gateWithSource(a: std.mem.Allocator, io: std.Io, dir: []const u8, args: *cli.Args, source: @import("checkpoint_cli").fit.Source) !?[]const u8 {
    if (!args.auto_fit) return null;
    if (unsupported(args.*)) |why| return why;
    const fit = @import("checkpoint_cli").fit;
    const r = fit.receipt(a, io, dir, fit.serveFlags(args.*), source) catch |e| return fit.runtime.failure(e);
    if (!std.mem.eql(u8, args.backend, "auto") and !std.mem.eql(u8, args.backend, r.identity.backend))
        return "--auto-fit: the selected backend differs from the measured backend";
    var line: std.Io.Writer.Allocating = .init(a);
    defer line.deinit();
    r.writeProse(&line.writer) catch |e| return fit.runtime.failure(e);
    const text = std.mem.trimEnd(u8, line.written(), "\n");
    if (r.exit() != 0) return std.fmt.allocPrint(a, "--auto-fit: {s}", .{text}) catch |e| return fit.runtime.failure(e);
    fit.runtime.apply(a, args, r) catch |e| return fit.runtime.failure(e);
    std.debug.print("[tensorfold] auto-fit: {s}\n", .{text});
    return null;
}

test "auto fit: --auto-fit is an opt-in native flag; zero-flag serve leaves it off" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var usage: cli.Usage = .{};
    try std.testing.expect(!(try cli.parse(arena.allocator(), &.{"model"}, &usage)).auto_fit);
    try std.testing.expect((try cli.parse(arena.allocator(), &.{ "model", "--auto-fit" }, &usage)).auto_fit);
    var known = false;
    for (cli.flags) |flag| known = known or (std.mem.eql(u8, flag.name, "--auto-fit") and flag.native and flag.kind == .store_true);
    try std.testing.expect(known);
}

test {
    _ = @import("auto_fit_runtime_test.zig");
    _ = @import("fit_forget.zig");
}
