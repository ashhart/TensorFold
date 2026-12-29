//! Shared Hy4-flash real-tokenizer + libtfgrammar + whole/SSE server parity fixture for xgrammar tests.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const json = @import("json");
const tokenizer = @import("tokenizer");
const hf_marks = @import("hf_marks.zig");
const mt = @import("model_text.zig");
const openai = @import("openai.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const hy4 = @import("tool_grammar_hy4.zig");

const ascii = blk: {
    var s: [95]u8 = undefined;
    for (&s, 0..) |*c, i| c.* = @intCast(0x20 + i);
    break :blk s;
};

pub const markers = [_][]const u8{
    "<think:opensource>", "</think:opensource>",
    hy4.calls_open,       hy4.calls_close,
    hy4.call_open,        hy4.call_close,
    hy4.key_open,         hy4.key_close,
    hy4.val_open,         hy4.val_close,
};
pub const vocab_len = 1 + ascii.len + 2 + markers.len;
pub const words = (vocab_len + 31) / 32;

/// Real BPE tokenizer.json with Hy4's `:opensource>` tokens as single special token IDs.
pub fn tokenizerJson(a: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"<eos>\":0");
    var id: usize = 1;
    for (0..ascii.len) |i| {
        try out.print(a, ",{f}:{d}", .{ std.json.fmt(ascii[i..][0..1], .{}), id });
        id += 1;
    }
    try out.print(a, ",\"\\n\":{d},\"\\t\":{d}", .{ id, id + 1 });
    id += 2;
    const first_marker = id;
    for (markers) |m| {
        try out.print(a, ",{f}:{d}", .{ std.json.fmt(m, .{}), id });
        id += 1;
    }
    try out.appendSlice(a, "},\"merges\":[]},\"added_tokens\":[{\"id\":0,\"content\":\"<eos>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false}");
    for (markers, 0..) |m, k| {
        try out.print(a, ",{{\"id\":{d},\"content\":{f},\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false}}", .{ first_marker + k, std.json.fmt(m, .{}) });
    }
    try out.appendSlice(a, "],\"decoder\":{\"type\":\"Fuse\"}}");
    return out.toOwnedSlice(a);
}

/// Checks each token ID against the live bitmask and `tfg_accept`, then verifies `<eos>` is permitted.
pub fn admitsIds(f: lanes.grammar.Library, g: *anyopaque, ids: []const u32) !bool {
    const m = f.matcher(g) orelse return error.Matcher;
    defer f.matcher_free(m);
    var bits: [words]u32 = @splat(0);
    for (ids) |id| {
        if (f.fill(m, @ptrCast(&bits), words) != 0) return error.Fill;
        if (((bits[id / 32] >> @intCast(id % 32)) & 1) == 0) return false;
        switch (f.accept(m, @intCast(id))) {
            1 => {},
            0 => return false,
            else => return error.Accept,
        }
    }
    if (f.fill(m, @ptrCast(&bits), words) != 0) return error.Fill;
    return (bits[0] & 1) != 0;
}

const Text = struct {
    tok: *tokenizer.Tokenizer,
    fn text(t: *Text) mt.Text {
        return .{ .ctx = t, .vtable = &.{
            .encode = encodeFn,
            .decode = decodeFn,
            .token_id = tokenIdFn,
            .token_string = tokenStringFn,
            .vocab_size = vocabFn,
            .eos_ids = eosFn,
            .render = renderFn,
            .template_source = sourceFn,
        } };
    }
    fn encodeFn(ctx: *anyopaque, a: std.mem.Allocator, s: []const u8, _: bool) mt.Error![]u32 {
        const t: *Text = @ptrCast(@alignCast(ctx));
        return t.tok.encode(a, hf_marks.spelled(t.tok, s)) catch |e| if (e == error.OutOfMemory) error.OutOfMemory else error.Template;
    }
    fn decodeFn(ctx: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        const t: *Text = @ptrCast(@alignCast(ctx));
        const raw = t.tok.decode(a, ids, false) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else a.dupe(u8, "\u{fffd}");
        return hf_marks.mapped(t.tok, a, raw);
    }
    fn tokenIdFn(ctx: *anyopaque, piece: []const u8) ?u32 {
        const t: *Text = @ptrCast(@alignCast(ctx));
        return t.tok.specialTokenId(hf_marks.spelled(t.tok, piece));
    }
    fn tokenStringFn(ctx: *anyopaque, a: std.mem.Allocator, id: u32) std.mem.Allocator.Error![]u8 {
        const t: *Text = @ptrCast(@alignCast(ctx));
        return a.dupe(u8, t.tok.id_to_token.get(id) orelse "");
    }
    fn vocabFn(ctx: *anyopaque) u32 {
        const t: *Text = @ptrCast(@alignCast(ctx));
        return @intCast(t.tok.id_to_token.tokens.items.len);
    }
    fn eosFn(_: *anyopaque) []const u32 {
        return &.{0};
    }
    fn sourceFn(_: *anyopaque) []const u8 {
        return "";
    }
    fn renderFn(_: *anyopaque, a: std.mem.Allocator, msgs: json.Value, _: mt.RenderOptions, _: *[]const u8) mt.Error!mt.Rendered {
        if (msgs == .array and msgs.array.len > 1) {
            return .{ .text = try a.dupe(u8, hy4.calls_open ++ hy4.call_open ++ "tfprobe_fn" ++ hy4.key_open ++ "tfprobe_k" ++ hy4.key_close ++ hy4.val_open ++ "v" ++ hy4.val_close ++ hy4.call_close ++ hy4.calls_close) };
        }
        return .{ .text = try a.dupe(u8, "prompt") };
    }
};

const Engine = struct {
    f: lanes.grammar.Library,
    ids: []const u32,
    batched: bool = false,
    reject_ids: []const []const u32 = &.{},
    expect_native: bool = true,
    checked: usize = 0,

    fn engine(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .structures = true };
    }
    fn submit(ctx: *anyopaque, id: api.Id, req: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        const st = req.structure orelse return error.Closed;
        const compiled = st.compiled orelse return error.Closed;
        const is_native = std.mem.indexOf(u8, st.text, hy4.calls_open) != null;
        if (is_native != e.expect_native) return error.Closed;
        if (!(admitsIds(e.f, compiled.h, e.ids) catch return error.Closed)) return error.Closed;
        for (e.reject_ids) |bad| {
            if (admitsIds(e.f, compiled.h, bad) catch return error.Closed) return error.Closed;
        }
        e.checked += 1;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        if (e.batched) {
            sink.event(sink.ctx, id, &.{ .tokens = e.ids });
        } else {
            for (e.ids) |tok_id| sink.event(sink.ctx, id, &.{ .tokens = &.{tok_id} });
        }
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Call = struct { name: []const u8 = "", args: std.ArrayList(u8) = .empty, header: bool = false };
const Got = struct {
    a: std.mem.Allocator,
    status: ?u16 = null,
    opened: bool = false,
    finish: []const u8 = "",
    content: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(Call) = .empty,

    fn keep(g: *Got, payload: json.Value, streaming: bool) !void {
        const choices = payload.get("choices") orelse return;
        if (choices != .array or choices.array.len == 0) return;
        const choice = choices.array[0];
        if (choice.strField("finish_reason")) |r| g.finish = r;
        const part = choice.get(if (streaming) "delta" else "message") orelse return;
        if (part.strField("content")) |txt| try g.content.appendSlice(g.a, txt);
        const calls = part.get("tool_calls") orelse return;
        for (calls.array, 0..) |c, i| {
            const at: usize = if (streaming) @intCast(c.get("index").?.int64().?) else i;
            while (g.calls.items.len <= at) try g.calls.append(g.a, .{});
            if (c.get("id") != null) g.calls.items[at].header = true;
            const f = c.get("function").?;
            if (f.strField("name")) |n| g.calls.items[at].name = n;
            if (f.strField("arguments")) |args| try g.calls.items[at].args.appendSlice(g.a, args);
        }
    }
    fn out(g: *Got) openai.Out {
        return .{ .ctx = g, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn open(ctx: *anyopaque, _: usize) error{Closed}!void {
        @as(*Got, @ptrCast(@alignCast(ctx))).opened = true;
    }
    fn event(ctx: *anyopaque, payload: ?json.Value) error{Closed}!void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        if (payload) |p| g.keep(p, true) catch return error.Closed;
    }
    fn reply(ctx: *anyopaque, status: u16, payload: json.Value) void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        g.status = status;
        g.keep(payload, false) catch @panic("OOM");
    }
};

fn runChat(a: std.mem.Allocator, compiler: *lanes.grammar.Compiler, tok: *tokenizer.Tokenizer, eng: *Engine, req_json: []const u8, streaming: bool) !Got {
    var text: Text = .{ .tok = tok };
    var srv = try Server.init(std.testing.allocator, std.testing.io, eng.engine(), text.text(), .{
        .served_name = "hy4-flash",
        .model_ids = &.{"hy4-flash"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer {
        srv.grammars = null;
        srv.deinit();
    }
    srv.grammars = compiler;
    const body = (try json.parse(a, req_json)).ok;
    try body.object.put(a, "stream", .{ .bool = streaming });
    var got: Got = .{ .a = a };
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    openai.run(srv, a, got.out(), .{ .conn = &conn }, true, body);
    try std.testing.expectEqual(@as(i64, 0), srv.preparing.load(.acquire));
    return got;
}

pub const WantCall = struct { name: []const u8, args: []const u8 };

pub fn expectParity(
    a: std.mem.Allocator,
    compiler: *lanes.grammar.Compiler,
    tok: *tokenizer.Tokenizer,
    req_json: []const u8,
    reply_text: []const u8,
    reject_texts: []const []const u8,
    expect_native: bool,
    want_finish: []const u8,
    want_content: []const u8,
    want_calls: []const WantCall,
) !void {
    const ids = try tok.encode(a, reply_text);
    if (expect_native and want_calls.len > 0) {
        for ([_][]const u8{ hy4.calls_open, hy4.call_open, hy4.key_open, hy4.key_close, hy4.val_open, hy4.val_close, hy4.call_close, hy4.calls_close }) |marker| {
            const tid = tok.specialTokenId(marker) orelse return error.MissingSpecialToken;
            try std.testing.expect(std.mem.indexOfScalar(u32, ids, tid) != null);
        }
    }
    const reject_ids = try a.alloc([]const u32, reject_texts.len);
    for (reject_texts, reject_ids) |r, *slot| slot.* = try tok.encode(a, r);
    for ([_]bool{ false, true }) |batched| {
        var eng: Engine = .{ .f = compiler.f, .ids = ids, .batched = batched, .reject_ids = reject_ids, .expect_native = expect_native };
        const whole = try runChat(a, compiler, tok, &eng, req_json, false);
        const sse = try runChat(a, compiler, tok, &eng, req_json, true);
        try std.testing.expectEqual(@as(usize, 2), eng.checked);
        try std.testing.expectEqual(@as(?u16, 200), whole.status);
        try std.testing.expect(sse.opened and sse.status == null);
        try std.testing.expectEqualStrings(want_finish, whole.finish);
        try std.testing.expectEqualStrings(whole.finish, sse.finish);
        try std.testing.expectEqualStrings(want_content, whole.content.items);
        try std.testing.expectEqualStrings(whole.content.items, sse.content.items);
        try std.testing.expectEqual(want_calls.len, whole.calls.items.len);
        try std.testing.expectEqual(whole.calls.items.len, sse.calls.items.len);
        for (want_calls, whole.calls.items, sse.calls.items) |want, wc, sc| {
            try std.testing.expect(sc.header);
            try std.testing.expectEqualStrings(want.name, wc.name);
            try std.testing.expectEqualStrings(wc.name, sc.name);
            try std.testing.expectEqualStrings(want.args, wc.args.items);
            try std.testing.expectEqualStrings(wc.args.items, sc.args.items);
            const wp = (try json.parseText(a, wc.args.items)).ok;
            const sp = (try json.parseText(a, sc.args.items)).ok;
            try std.testing.expectEqualStrings(
                try json.stringify(a, wp, .{ .ascii = false, .compact = true }),
                try json.stringify(a, sp, .{ .ascii = false, .compact = true }),
            );
        }
    }
}
