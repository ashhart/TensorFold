//! Environment-read-free, TTY-only interactive model picker for zero-arg CLI and `tensorfold run`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const fit_recommend = @import("fit_recommend.zig");
const fit_recommend_cmd = @import("fit_recommend_cmd.zig");
const sys = @import("sys");

pub const max_prompts: usize = 8;

pub const PickOutcome = union(enum) {
    selected: fit_recommend.Recommendation,
    cancelled,
};

/// True only when both stdin and stdout are interactive terminals and non-interactive flags are off.
pub fn shouldActivate(is_tty_in: bool, is_tty_out: bool, non_interactive: bool) bool {
    return is_tty_in and is_tty_out and !non_interactive;
}

/// Probes stdin and stdout for live terminal attachment without reading environment variables.
pub fn isInteractiveTty(io: std.Io) bool {
    const in_tty = std.Io.File.stdin().isTty(io) catch false;
    const out_tty = std.Io.File.stdout().isTty(io) catch false;
    return shouldActivate(in_tty, out_tty, false);
}

fn isCached(repo: []const u8, cached_repos: []const []const u8) bool {
    for (cached_repos) |item| if (std.mem.eql(u8, item, repo)) return true;
    return false;
}

fn parseIntentShortcut(text: []const u8) ?fit_recommend.Intent {
    if (fit_recommend.parseIntent(text)) |intent| return intent;
    if (std.ascii.eqlIgnoreCase(text, "c")) return .coding;
    if (std.ascii.eqlIgnoreCase(text, "f")) return .fast;
    if (std.ascii.eqlIgnoreCase(text, "r")) return .reasoning;
    if (std.ascii.eqlIgnoreCase(text, "v")) return .vision;
    return null;
}

fn visibleSubset(a: Allocator, recs: []const fit_recommend.Recommendation) ![]fit_recommend.Recommendation {
    var list: std.ArrayList(fit_recommend.Recommendation) = .empty;
    errdefer list.deinit(a);
    for (recs) |r| if (r.fits) try list.append(a, r);
    if (list.items.len == 0) {
        const cap = @min(recs.len, 5);
        for (recs[0..cap]) |r| try list.append(a, r);
    }
    return list.toOwnedSlice(a);
}

/// Renders the numbered hardware-ranked picker menu to `out`.
pub fn renderMenu(
    out: *std.Io.Writer,
    hw: fit_recommend.HardwareProfile,
    intent: fit_recommend.Intent,
    choices: []const fit_recommend.Recommendation,
    cached_repos: []const []const u8,
) !void {
    const gib_f: f64 = @floatFromInt(fit_recommend.GiB);
    try out.print("TensorFold Quick Pick ({s}, intent: {s})\n", .{ hw.name, @tagName(intent) });
    for (choices, 0..) |rec, idx| {
        const mem_gib = @as(f64, @floatFromInt(rec.estimated_footprint_bytes)) / gib_f;
        const badge = if (isCached(rec.candidate.repo, cached_repos)) " [cached]" else "";
        const star = if (idx == 0) "*" else " ";
        try out.print(
            " {s}[{d}] {s} ({s}) ~{d:.1} GiB [{s}]{s}\n",
            .{ star, idx + 1, rec.candidate.title, rec.candidate.id, mem_gib, @tagName(rec.fit), badge },
        );
    }
    try out.writeAll("Choose [1], number, intent (coding/chat/fast/reasoning/vision), or q to quit: ");
    try out.flush();
}

/// Runs the interactive picker loop over injectable reader and writer streams.
pub fn runPrompt(
    a: Allocator,
    hw: fit_recommend.HardwareProfile,
    cached_repos: []const []const u8,
    initial_intent: fit_recommend.Intent,
    in: *std.Io.Reader,
    out: *std.Io.Writer,
) !PickOutcome {
    var intent = initial_intent;
    var attempts: usize = 0;
    while (attempts < max_prompts) : (attempts += 1) {
        const recs = try fit_recommend.recommendDefault(a, hw, intent);
        defer a.free(recs);
        const choices = try visibleSubset(a, recs);
        defer a.free(choices);
        if (choices.len == 0) return .cancelled;

        try renderMenu(out, hw, intent, choices, cached_repos);
        const raw = (in.takeDelimiter('\n') catch |e| switch (e) {
            error.StreamTooLong => {
                try out.writeAll("Input too long; enter a number or q to quit.\n");
                continue;
            },
            else => return .cancelled,
        }) orelse return .cancelled;

        const answer = std.mem.trim(u8, raw, " \t\r");
        if (answer.len == 0) return .{ .selected = choices[0] };
        if (std.ascii.eqlIgnoreCase(answer, "q") or std.ascii.eqlIgnoreCase(answer, "quit")) return .cancelled;
        if (parseIntentShortcut(answer)) |next_intent| {
            intent = next_intent;
            continue;
        }
        const num = std.fmt.parseInt(usize, answer, 10) catch {
            try out.print("Unrecognized choice '{s}'; enter 1-{d}, an intent, or q.\n", .{ answer, choices.len });
            continue;
        };
        if (num >= 1 and num <= choices.len) return .{ .selected = choices[num - 1] };
        try out.print("Choice out of range; enter 1-{d} or q.\n", .{choices.len});
    }
    return .cancelled;
}

/// Live-TTY selector accepting precomputed `cached_repos` so this module performs zero env reads.
pub fn pickForLiveTty(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    mc: *const sys.machine.Machine,
    cached_repos: []const []const u8,
) !?[]const u8 {
    if (!isInteractiveTty(io)) return null;
    const hw = fit_recommend_cmd.hardwareProfileFromMachine(mc);
    var in_buf: [512]u8 = undefined;
    var stdin_reader = std.Io.File.stdin().readerStreaming(io, &in_buf);
    return switch (try runPrompt(a, hw, cached_repos, .coding, &stdin_reader.interface, out)) {
        .selected => |rec| try a.dupe(u8, rec.candidate.repo),
        .cancelled => null,
    };
}
