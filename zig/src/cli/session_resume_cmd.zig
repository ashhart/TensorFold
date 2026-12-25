//! `tensorfold session resume`: admission-gated thaw or recompute from a `.tfsnap` session file.
const std = @import("std");
const core = @import("core");
const hib = core.agent_hibernate;
const sub_mod = @import("session_fork_cmd.zig");
const Allocator = std.mem.Allocator;
const mib: f64 = 1 << 20;

const Report = struct {
    route: []const u8,
    reason: []const u8,
    restore_ms: ?u64,
    recompute_ms: ?u64,
    seq_len: u32,
    prompt_hash: []const u8,
    continuation_hash: []const u8,
    continuation_tokens: []const u32,
    continuation_text: []const u8,
    tool_state: []const u8,
    elapsed_us: u64,
};

pub fn runResume(gpa: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, args: []const []const u8) !u8 {
    var model_path: ?[]const u8 = null;
    var snap_path: ?[]const u8 = null;
    var extra_prompt: ?[]const u8 = null;
    var extra_csv: ?[]const u8 = null;
    var steps: u32 = 16;
    var rates: hib.gate.Rates = .{};
    var want_json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--json")) {
            want_json = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("usage: tensorfold session resume --model FILE.gguf --in FILE.tfsnap --steps M [--extra-prompt TEXT | --extra-tokens CSV]\n       [--prefill-tps F] [--read-mib-s F] [--decode-mib-s F] [--deadline-ms N] [--json]\n");
            return 0;
        }
        const value = sub_mod.nextArg(args, &i) orelse {
            try err.print("tensorfold session resume: {s} needs a value\n", .{arg});
            return 2;
        };
        if (std.mem.eql(u8, arg, "--model")) {
            model_path = value;
        } else if (std.mem.eql(u8, arg, "--in")) {
            snap_path = value;
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = std.fmt.parseInt(u32, value, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--extra-prompt")) {
            extra_prompt = value;
        } else if (std.mem.eql(u8, arg, "--extra-tokens")) {
            extra_csv = value;
        } else if (std.mem.eql(u8, arg, "--prefill-tps")) {
            rates.prefill_tokens_per_s = std.fmt.parseFloat(f64, value) catch return 2;
        } else if (std.mem.eql(u8, arg, "--read-mib-s")) {
            rates.snapshot_read_bytes_per_s = (std.fmt.parseFloat(f64, value) catch return 2) * mib;
        } else if (std.mem.eql(u8, arg, "--decode-mib-s")) {
            rates.snapshot_decode_bytes_per_s = (std.fmt.parseFloat(f64, value) catch return 2) * mib;
        } else if (std.mem.eql(u8, arg, "--deadline-ms")) {
            rates.deadline_ms = std.fmt.parseInt(u64, value, 10) catch return 2;
        } else {
            try err.print("tensorfold session resume: unknown flag '{s}'\n", .{arg});
            return 2;
        }
    }
    if (model_path == null or snap_path == null) {
        try err.writeAll("tensorfold session resume: requires --model and --in\n");
        return 2;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var rt = hib.LoadedRuntime.open(gpa, io, model_path.?, a, &problem) catch {
        try err.print("tensorfold session resume: {s}\n", .{if (problem.len > 0) problem else "failed to load model"});
        return 1;
    };
    defer rt.deinit();
    const snap = std.Io.Dir.cwd().readFileAlloc(io, snap_path.?, gpa, .limited(hib.format.max_snapshot_bytes)) catch |e| {
        try err.print("tensorfold session resume: cannot read {s}: {s}\n", .{ snap_path.?, @errorName(e) });
        return 1;
    };
    defer gpa.free(snap);
    const extra: []const u32 = if (extra_prompt != null or extra_csv != null)
        sub_mod.resolvePrompt(a, &rt, extra_prompt, extra_csv, false) catch {
            try err.writeAll("tensorfold session resume: extra tokens are invalid\n");
            return 2;
        }
    else
        &.{};
    var result = hib.admission.run(gpa, io, &rt, snap, extra, steps, rates) catch |e| {
        try err.print("tensorfold session resume: {s}\n", .{@errorName(e)});
        return 1;
    };
    defer result.deinit();
    const cont_hex = std.fmt.bytesToHex(result.continuation_hash, .lower);
    const prompt_hex = std.fmt.bytesToHex(result.prompt_hash, .lower);
    const cont_text = rt.decodeTokens(a, result.continuation_tokens) catch "";
    if (want_json) {
        var buf: std.Io.Writer.Allocating = .init(a);
        defer buf.deinit();
        try std.json.Stringify.value(Report{
            .route = @tagName(result.decision.route),
            .reason = @tagName(result.decision.reason),
            .restore_ms = result.decision.restore_ms,
            .recompute_ms = result.decision.recompute_ms,
            .seq_len = result.header.seq_len,
            .prompt_hash = &prompt_hex,
            .continuation_hash = &cont_hex,
            .continuation_tokens = result.continuation_tokens,
            .continuation_text = cont_text,
            .tool_state = result.tool_state_json,
            .elapsed_us = result.elapsed_us,
        }, .{ .whitespace = .indent_2 }, &buf.writer);
        try out.writeAll(buf.written());
        try out.writeByte('\n');
        return 0;
    }
    try out.print("resume {s} ({s})\n", .{ @tagName(result.decision.route), @tagName(result.decision.reason) });
    if (result.decision.restore_ms) |ms| try out.print("  restore_ms: {d}\n", .{ms});
    if (result.decision.recompute_ms) |ms| try out.print("  recompute_ms: {d}\n", .{ms});
    try out.print("  snapshot seq_len: {d}\n", .{result.header.seq_len});
    try out.print("  prompt_hash: {s}\n", .{&prompt_hex});
    try out.print("  continuation_hash: {s}\n", .{&cont_hex});
    try out.writeAll("  continuation_tokens:");
    for (result.continuation_tokens) |tok| try out.print(" {d}", .{tok});
    try out.writeByte('\n');
    try out.print("  continuation_text: {s}\n", .{cont_text});
    try out.print("  elapsed_ms: {d}.{d:0>3}\n", .{ result.elapsed_us / 1000, result.elapsed_us % 1000 });
    return 0;
}
