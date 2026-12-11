//! macOS check tool for the app library (qwen4_app_lib.zig): greedy ids, chat sessions, benches.
const std = @import("std");
const app = @import("app");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return error.Usage;
    const dir: [:0]const u8 = args[1];
    if (args.len > 2 and std.mem.eql(u8, args[2], "chat")) return chat(init, dir, if (args.len > 3) args[3] else null);
    if (args.len > 2 and std.mem.eql(u8, args[2], "gemv")) {
        var stats: app.Stats = .{};
        if (app.tf_qwen4_gemv_bench(&stats) != 0) return error.GemvBench;
        return;
    }
    if (args.len > 2 and std.mem.eql(u8, args[2], "flash")) {
        var stats: app.Stats = .{};
        if (app.tf_qwen4_flash_bench(dir, &stats) != 0) return error.FlashBench;
        return;
    }
    if (args.len > 3 and std.mem.eql(u8, args[2], "ask")) {
        var open_stats: app.Stats = .{};
        const s = app.tf_qwen4_open(dir, 4096, &open_stats) orelse return error.Open;
        defer app.tf_qwen4_close(s);
        _ = try prime(s);
        try turn(s, args[3], if (args.len > 4) try std.fmt.parseInt(usize, args[4], 10) else 256);
        std.debug.print("ids=[", .{});
        for (s.last_ids.items, 0..) |t, i| std.debug.print("{s}{d}", .{ if (i == 0) "" else ", ", t });
        return std.debug.print("]\n", .{});
    }
    const n = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 32;
    const out = try init.gpa.alloc(u32, n);
    defer init.gpa.free(out);
    var stats: app.Stats = .{};
    // TF_QWEN4_CHECK_FIRST: the one-token prompt's id (a teacher-forced run starts where its reference did).
    const prompt = [_]u32{try app.env.checkFirst()};
    const rc = app.tf_qwen4_greedy(dir, &prompt, prompt.len, out.ptr, n, 4096, &stats);
    std.debug.print("rc={d} error={s} load_s={d:.2} prefill_s={d:.3} decode_tok_s={d:.2} generated={d}\nids=[", .{ rc, std.mem.sliceTo(&stats.error_name, 0), stats.load_seconds, stats.prefill_seconds, stats.decode_tokens_per_second, stats.generated });
    for (out[0..stats.generated], 0..) |t, i| std.debug.print("{s}{d}", .{ if (i == 0) "" else ", ", t });
    std.debug.print("]\n", .{});
}

/// Pieces shown this turn, and the piece at which the callback stops the turn (0: never).
var pieces: usize = 0;
var stop_after: usize = 0;

fn show(_: ?*anyopaque, bytes: [*]const u8, len: usize) callconv(.c) c_int {
    std.debug.print("{s}", .{bytes[0..len]});
    pieces += 1;
    return @intFromBool(stop_after != 0 and pieces >= stop_after);
}

/// With TF_QWEN4_CHECK_PRIME: what the next turn starts with, prefilled ahead of it.
fn prime(s: *app.Session) !bool {
    if (!app.env.checkPrime()) return false;
    var stats: app.Stats = .{};
    const rc = app.tf_qwen4_prime(s, &stats);
    std.debug.print("[prime rc={d} error={s} prompt_tokens={d} prefill_s={d:.2} ({d:.1} tok/s) context={d}]\n", .{ rc, std.mem.sliceTo(&stats.error_name, 0), stats.prompt_tokens, stats.prefill_seconds, stats.prefill_tokens_per_second, stats.context_tokens });
    if (rc != 0) return error.Prime;
    return stats.prompt_tokens > 0;
}

fn turn(s: *app.Session, text: []const u8, max_new: usize) !void {
    return turnAs(s, false, text, max_new);
}

/// One turn; `tool` passes `text` as the result of the call the last reply asked for.
fn turnAs(s: *app.Session, tool: bool, text: []const u8, max_new: usize) !void {
    var stats: app.Stats = .{};
    std.debug.print("\n{s} {s}\n<<< ", .{ if (tool) "=== tool result:" else ">>>", text });
    // TF_QWEN4_CHECK_TEMPERATURE: sampled turns (the session's fixed seed makes a run repeatable); unset: greedy.
    const temperature: f32 = app.env.checkTemperature();
    stop_after = app.env.checkStopAfter();
    pieces = 0;
    const rc = if (tool) app.tf_qwen4_tool_result(s, text.ptr, text.len, max_new, temperature, show, null, &stats) else app.tf_qwen4_chat(s, text.ptr, text.len, max_new, temperature, show, null, &stats);
    std.debug.print("\n[rc={d} error={s} prompt_tokens={d} prefill_s={d:.2} ({d:.1} tok/s) generated={d} decode={d:.2} tok/s context={d} ids_hash={x}]\n", .{ rc, std.mem.sliceTo(&stats.error_name, 0), stats.prompt_tokens, stats.prefill_seconds, stats.prefill_tokens_per_second, stats.generated, stats.decode_tokens_per_second, stats.context_tokens, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(s.last_ids.items)) });
    if (rc != 0) return error.Turn;
}

fn chat(init: std.process.Init, dir: [:0]const u8, reference: ?[]const u8) !void {
    var stats: app.Stats = .{};
    const s = app.tf_qwen4_open(dir, 4096, &stats) orelse {
        std.debug.print("open failed: {s}\n", .{std.mem.sliceTo(&stats.error_name, 0)});
        return error.Open;
    };
    defer app.tf_qwen4_close(s);
    std.debug.print("loaded in {d:.2} s\n", .{stats.load_seconds});
    // A turn's kept stream must be the ids a full render of the conversation tokenizes to (what the server prefills).
    const a = init.arena.allocator();
    var stream: std.ArrayList(u32) = .empty;
    if (try prime(s)) try stream.appendSlice(a, s.last_prompt.items);
    for ([_][]const u8{ "Say hello in five words.", "Now say the same in Finnish.", "Thanks! One more word?" }, [_]usize{ 64, 24, 64 }) |text, max| {
        try turn(s, text, max);
        try stream.appendSlice(a, s.last_prompt.items);
        const reply = s.history.pop().?;
        const full = try app.encodeFrom(s, a, try app.render(s, a), 0);
        s.history.appendAssumeCapacity(reply);
        const same = std.mem.eql(u32, full, stream.items);
        std.debug.print("STREAM {s}: {d} ids fed, full render {d} ids\n", .{ if (same) "== full render" else "!= full render", stream.items.len, full.len });
        if (!same) return error.StreamMismatch;
        try stream.appendSlice(a, s.last_ids.items[0 .. s.last_ids.items.len - 1]);
        if (try prime(s)) try stream.appendSlice(a, s.last_prompt.items);
    }
    const path = reference orelse return;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, a, .limited(16 << 20));
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    var all = true;
    for (doc.object.get("sequences").?.array.items) |seq| {
        const text = seq.object.get("chat") orelse continue;
        const want = seq.object.get("ids").?.array.items;
        const max: usize = @intCast(seq.object.get("max_tokens").?.integer);
        if (app.tf_qwen4_reset(s) != 0) return error.Reset;
        _ = try prime(s);
        try turn(s, text.string, max);
        // "then": a follow-up message sent when this turn's reply calls no tool (an app's own nudge).
        if (seq.object.get("then")) |then| if (std.mem.indexOf(u8, s.history.items[s.history.items.len - 1].content, "<tool_call>") == null) {
            try turn(s, then.string, max);
        };
        // "tool": what the tool returns when this turn's reply calls one; the next turn answers from it.
        if (seq.object.get("tool")) |result| if (std.mem.indexOf(u8, s.history.items[s.history.items.len - 1].content, "<tool_call>") != null) {
            try turnAs(s, true, result.string, max);
            continue;
        };
        const got = s.last_ids.items;
        var diverge: ?usize = null;
        for (want, 0..) |w, i| {
            if (i >= got.len or got[i] != @as(u32, @intCast(w.integer))) {
                diverge = i;
                break;
            }
        }
        if (diverge == null and got.len != want.len) diverge = want.len;
        all = all and diverge == null;
        std.debug.print("REF {s}: prompt {d} tokens, {d}/{d} ids {s}", .{ seq.object.get("name").?.string, s.last_prompt.items.len, got.len, want.len, if (diverge == null) "MATCH\n" else "DIFFER" });
        if (diverge) |d| std.debug.print(" at {d}\n", .{d});
        std.debug.print("REF_IDS {s} [", .{seq.object.get("name").?.string});
        for (got, 0..) |t, i| std.debug.print("{s}{d}", .{ if (i == 0) "" else ", ", t });
        std.debug.print("]\n", .{});
    }
    std.debug.print("\nREFERENCE {s}\n", .{if (all) "ALL MATCH" else "MISMATCH"});
}
