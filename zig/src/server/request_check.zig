//! serve --check-request FILE: whether a request body would be refused, in the words a live request gets, unsent.
const std = @import("std");
const json = @import("json");
const openai = @import("openai.zig");
const chat = @import("chat.zig");
const Server = @import("server.zig").Server;
const Cx = @import("errors.zig").Cx;
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const Verdict = union(enum) {
    admitted: struct { prompt_tokens: usize, max_tokens: u32, may_compact: bool },
    // the status and body a live request gets; a stream sends a context refusal as its error event after a 200
    refused: struct { status: u16, body: Value, streamed: bool },
    compacts, // over the window under --compact-at: the server would compact the conversation, which generates
    unchecked: []const u8, // a part of the run this dry run does not take, named
};

const Never = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};

/// The verdict on `raw` as POST /v1/chat/completions (`is_chat`) or /v1/completions gives it, the engine never asked.
pub fn check(srv: *Server, a: Allocator, is_chat: bool, raw: Value) Allocator.Error!Verdict {
    const field: []const u8 = if (is_chat) "messages" else "prompt";
    var cx: Cx = .{ .a = a, .skip_request_log = true };
    // openai.runNamed's plan step: a refusal there replies with the request's own status
    const p = openai.plan(srv, &cx, is_chat, raw, null, true) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return .{ .refused = .{ .status = cx.status(), .body = try openai.wrapError(a, try openai.errorBody(a, &cx, field)), .streamed = false } };
    };
    if (p.prompts.len > 0) return .{ .unchecked = "a list of prompts: each is rendered and checked only when served" };
    if (srv.cortheon != null and is_chat) return .{ .unchecked = "--cortheon: its program rewrites the request before the checks" };
    var run_cx: Cx = .{ .a = a, .skip_request_log = true }; // Run.whole's and Run.stream's own
    const prepared = chat.prepare(srv, &run_cx, p.input, Never{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Cancelled => unreachable, // Never: the client never leaves
        // Run.unsent's replies
        error.Failed => return refused(a, .{ .a = a, .kind = .server, .message = "the reply failed" }, field, false),
        error.Refused => {
            const context = run_cx.kind == .context_length;
            if (context and srv.config.compact_at != null and p.input.messages == .array and srv.info.context_window > 0) return .compacts;
            if (run_cx.kind == .other) run_cx.kind = .server;
            return refused(a, run_cx, field, context and p.stream and @import("errors.zig").contextStreamed(true));
        },
    };
    defer srv.release(prepared.preparing, prepared.request);
    const may_compact = srv.config.compact_at != null; // compact.zig may still compact a conversation near the window
    return .{ .admitted = .{ .prompt_tokens = prepared.prompt_len, .max_tokens = prepared.request.max_tokens, .may_compact = may_compact } };
}

fn refused(a: Allocator, cx: Cx, field: []const u8, streamed: bool) Allocator.Error!Verdict {
    const body = try openai.wrapError(a, try openai.errorBody(a, &cx, field));
    return .{ .refused = .{ .status = if (streamed) 200 else openai.failStatus(&cx), .body = body, .streamed = streamed } };
}

/// Read and check `path`: a body with "messages" as a chat completion, else as a completion. 0 admitted, 1 not.
pub fn run(srv: *Server, a: Allocator, io: std.Io, path: []const u8) u8 {
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch |e| {
        std.debug.print("tensorfold: --check-request: cannot read {s} ({s})\n", .{ path, @errorName(e) });
        return 1;
    };
    const raw = switch (json.parseText(a, text) catch return oom()) {
        .ok => |v| v,
        .err => {
            std.debug.print("tensorfold: --check-request: {s} is not JSON\n", .{path});
            return 1;
        },
    };
    const is_chat = raw == .object and raw.get("messages") != null;
    const verdict = check(srv, a, is_chat, raw) catch return oom();
    var buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(io, &buf);
    write(&out.interface, a, path, is_chat, verdict) catch return 1;
    out.interface.flush() catch return 1;
    return if (verdict == .admitted) 0 else 1;
}

fn oom() u8 {
    std.debug.print("tensorfold: --check-request: out of memory\n", .{});
    return 1;
}

/// The dry run's report: its first line the verdict, a refusal's body after it exactly as the server sends it.
pub fn write(w: *std.Io.Writer, a: Allocator, path: []const u8, is_chat: bool, verdict: Verdict) !void {
    const route = if (is_chat) "/v1/chat/completions" else "/v1/completions";
    switch (verdict) {
        .admitted => |x| try w.print("{s} as {s}: admitted ({d} prompt tokens, a reply of at most {d}{s}); nothing generated\n", .{ path, route, x.prompt_tokens, x.max_tokens, if (x.may_compact) "; --compact-at may compact it first" else "" }),
        .refused => |x| {
            if (x.streamed) try w.print("{s} as {s}: refused, as a stream's error event\n", .{ path, route }) else try w.print("{s} as {s}: refused, HTTP {d}\n", .{ path, route, x.status });
            try w.print("{s}\n", .{try json.stringify(a, x.body, .{ .ascii = false })});
        },
        .compacts => try w.print("{s} as {s}: over the context window; --compact-at would compact it (not run here)\n", .{ path, route }),
        .unchecked => |why| try w.print("{s} as {s}: not checked: {s}\n", .{ path, route, why }),
    }
}
