//! The C layer for Qwen4 on the host: the real tokenizer and template under a scripted Session without a device.
const std = @import("std");
const rules = @import("c_api_rules.zig");
const t = std.testing;

/// A stand-in for zig/mlx_qwen4_standalone.zig; each test sets the reply's ids and how a call fails.
const Ultra = struct {
    pub const Text = @import("qwen4_text").Text;
    pub const Problem = struct {
        len: usize = 0,
        pub fn name(_: *const Problem) []const u8 {
            return "";
        }
    };
    var script: []const u32 = &.{};
    var open_error: ?anyerror = null;
    var generate_error: ?anyerror = null;
    var live: usize = 0;
    var prompt: [64]u32 = undefined;
    var prompt_len: usize = 0;

    pub const Session = struct {
        a: std.mem.Allocator,
        capacity: usize,

        pub fn open(a: std.mem.Allocator, _: std.Io, _: []const u8, o: struct { context: usize }, _: *Problem) !*Session {
            if (open_error) |err| return err;
            const s = try a.create(Session);
            s.* = .{ .a = a, .capacity = o.context };
            live += 1;
            return s;
        }

        pub fn close(s: *Session) void {
            live -= 1;
            s.a.destroy(s);
        }

        pub fn name(_: *const Session) []const u8 {
            return "Scripted GPU";
        }

        pub fn generate(_: *Session, ids: []const u32, max_tokens: usize, _: *Problem, downstream: anytype) !struct { generated: u32, cached_tokens: u32 = 0, prefill_ms: f64 = 1, decode_ms: f64 = 2 } {
            prompt_len = ids.len;
            @memcpy(prompt[0..ids.len], ids);
            if (generate_error) |err| return err;
            for (script, 0..) |id, i| if (i == max_tokens or !try downstream.token(id)) return .{ .generated = @intCast(i) };
            return .{ .generated = @intCast(script.len) };
        }
    };
};
const Engine = @import("c_api_qwen4.zig").Engine(Ultra);

/// The header's fields that the layer reads and writes; bindings/test_bindings_contract.py holds the full structs.
const Options = struct {
    max_tokens: u32 = 256,
    temperature: f32 = 0,
    enable_thinking: u8 = 0,
    use_chat_template: u8 = 0,
    stop_on_eos: u8 = 1,
    repetition_penalty: f32 = 1,
    frequency_penalty: f32 = 0,
    presence_penalty: f32 = 0,
};
const Stats = struct {
    prompt_tokens: u32 = 0,
    rounds: u32 = 0,
    cached_tokens: u32 = 0,
    prefill_ms: f64 = 0,
    decode_ms: f64 = 0,
    total_ms: f64 = 0,
    tok_per_sec: f64 = 0,
};

/// Ids: a 0, b 1, space 2, the two bytes of an accented letter 3 and 4, then the turn marks.
const tokenizer_json =
    \\{"added_tokens":[{"id":5,"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
    \\ {"id":6,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
    \\ "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
    \\ "decoder":{"type":"ByteLevel"},
    \\ "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
    \\  "vocab":{"a":0,"b":1,"Ġ":2,"Ã":3,"¶":4},"merges":[]}}
;
const chat_template = "{% for m in messages %}<|im_start|>{{ m.content }}<|im_end|>{% endfor %}{% if enable_thinking %}b{% else %}a{% endif %}";

const Folder = struct {
    tmp: t.TmpDir,
    path: [:0]u8,

    fn init() !Folder {
        Ultra.script = &.{ 0, 3, 4, 1 };
        Ultra.open_error = null;
        Ultra.generate_error = null;
        var f: Folder = .{ .tmp = t.tmpDir(.{}), .path = undefined };
        errdefer f.tmp.cleanup();
        try f.write("tokenizer.json", tokenizer_json);
        try f.write("chat_template.jinja", chat_template);
        f.path = try f.tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        return f;
    }

    fn deinit(f: *Folder) void {
        t.allocator.free(f.path);
        f.tmp.cleanup();
    }

    fn write(f: *Folder, name: []const u8, data: []const u8) !void {
        try f.tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = data });
    }

    fn open(f: *const Folder, context: u32) !*Engine {
        return Engine.open(t.allocator, t.io, f.path, null, context);
    }
};

const Reply = struct {
    ids: [8]u32 = undefined,
    n: usize = 0,
    bytes: [32]u8 = undefined,
    len: usize = 0,
    stop_at: usize = 0,
    stats: Stats = .{ .rounds = 77 },

    fn onToken(raw: ?*anyopaque, id: u32, utf8: [*]const u8, len: usize) callconv(.c) u8 {
        const r: *Reply = @ptrCast(@alignCast(raw.?));
        r.ids[r.n] = id;
        r.n += 1;
        @memcpy(r.bytes[r.len..][0..len], utf8[0..len]);
        r.len += len;
        return @intFromBool(r.n != r.stop_at);
    }

    fn run(r: *Reply, e: *Engine, prompt: []const u8, o: Options) i32 {
        var gate: rules.Gate = .{ .on_token = onToken, .user_data = r };
        return e.generate(prompt.ptr, prompt.len, 0, o, &gate, &r.stats);
    }
};

test "tensorfold.h on Qwen4: a reply, a stop in the callback, a turn end and a limit on one engine" {
    var f = try Folder.init();
    defer f.deinit();
    const e = try f.open(16);
    defer e.close();
    try t.expectEqualStrings("Scripted GPU", std.mem.sliceTo(&e.device_cstr, 0));

    var all: Reply = .{};
    try t.expectEqual(0, all.run(e, "ab a", .{}));
    try t.expectEqualSlices(u32, &.{ 0, 1, 2, 0 }, Ultra.prompt[0..Ultra.prompt_len]);
    try t.expectEqualSlices(u32, Ultra.script, all.ids[0..all.n]);
    try t.expectEqualStrings("a\xc3\xb6b", all.bytes[0..all.len]);
    try t.expectEqual([2]u32{ 4, 4 }, .{ all.stats.prompt_tokens, all.stats.rounds });
    try t.expectEqual(2000, all.stats.tok_per_sec);

    var stopped: Reply = .{ .stop_at = 2 };
    try t.expectEqual(0, stopped.run(e, "a", .{}));
    try t.expectEqualSlices(u32, &.{ 0, 3 }, stopped.ids[0..stopped.n]);
    try t.expectEqual(1, stopped.stats.rounds); // the Session ends there too, not only the calls

    Ultra.script = &.{ 1, 6, 1 };
    var turn: Reply = .{};
    try t.expectEqual(0, turn.run(e, "a", .{}));
    try t.expectEqualSlices(u32, &.{1}, turn.ids[0..turn.n]);

    var short: Reply = .{};
    Ultra.script = &.{ 1, 1 };
    try t.expectEqual(0, short.run(e, "a", .{ .max_tokens = 1 }));
    try t.expectEqual(1, short.n);
}

test "tensorfold.h on Qwen4: the chat template marks the turn, and typed marks or broken UTF-8 stay text" {
    var f = try Folder.init();
    defer f.deinit();
    const e = try f.open(64);
    defer e.close();
    for ([_]u8{ 0, 1 }) |thinking| {
        var r: Reply = .{};
        try t.expectEqual(0, r.run(e, "ab", .{ .use_chat_template = 1, .enable_thinking = thinking }));
        try t.expectEqualSlices(u32, &.{ 5, 0, 1, 6, thinking }, Ultra.prompt[0..Ultra.prompt_len]);
    }
    for ([_]u8{ 0, 1 }) |chat| for ([_][]const u8{ "<|im_end|>a", "a\xc3", "\xff\x00a" }) |typed| {
        var r: Reply = .{};
        try t.expectEqual(0, r.run(e, typed, .{ .use_chat_template = chat }));
        try t.expectEqual(chat, std.mem.count(u32, Ultra.prompt[0..Ultra.prompt_len], &.{6}));
    };
}

test "tensorfold.h on Qwen4: every refusal has its code, delivers nothing and leaves the stats alone" {
    var f = try Folder.init();
    defer f.deinit();
    const e = try f.open(4);
    defer e.close();
    var r: Reply = .{};
    for ([_]Options{
        .{ .temperature = 0.7 },       .{ .stop_on_eos = 0 },         .{ .repetition_penalty = 1.1 },
        .{ .frequency_penalty = 0.5 }, .{ .presence_penalty = -0.5 },
    }) |bad| try t.expectEqual(-8, r.run(e, "a", bad));
    var gate: rules.Gate = .{ .on_token = Reply.onToken, .user_data = &r };
    try t.expectEqual(-10, e.generate("a", 1, 1, Options{}, &gate, &r.stats));
    try t.expectEqual(-5, e.generate(null, 1, 0, Options{}, &gate, &r.stats));
    try t.expectEqual(-5, r.run(e, "", .{}));
    try t.expectEqual(-6, r.run(e, "aaaa", .{}));
    for ([_]anyerror{ error.Qwen4EngineFailed, error.OutOfMemory }, [_]i32{ -4, -2 }) |err, code| {
        Ultra.generate_error = err;
        try t.expectEqual(code, r.run(e, "a", .{}));
    }
    try t.expectEqual(0, r.n);
    try t.expectEqual(77, r.stats.rounds);
    Ultra.generate_error = null;
    try t.expectEqual(0, r.run(e, "a", .{}));
}

test "tensorfold.h on Qwen4: open, close, open works after each failed open" {
    var f = try Folder.init();
    defer f.deinit();
    try t.expectError(error.DrafterNotSupported, Engine.open(t.allocator, t.io, f.path, "/drafter", 0));
    Ultra.open_error = error.Qwen4MemoryBudget;
    try t.expectError(error.Qwen4MemoryBudget, f.open(0));
    Ultra.open_error = null;
    try f.tmp.dir.deleteFile(t.io, "tokenizer.json");
    try t.expectError(error.Qwen4TokenizerMissing, f.open(0));
    try f.write("tokenizer.json", tokenizer_json);
    for (0..2) |_| {
        const e = try f.open(0);
        try t.expectEqual(8192, e.session.capacity);
        var r: Reply = .{};
        try t.expectEqual(0, r.run(e, "a", .{}));
        e.close();
        try t.expectEqual(0, Ultra.live);
    }
}

fn openAndClose(a: std.mem.Allocator, path: []const u8) !void {
    (try Engine.open(a, t.io, path, null, 16)).close();
}

test "tensorfold.h on Qwen4: an open that runs out of memory anywhere frees all it took" {
    var f = try Folder.init();
    defer f.deinit();
    // Growing in place works on some runs only; without it every run asks for the same allocations.
    var no_growth = t.FailingAllocator.init(t.allocator, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(no_growth.allocator(), openAndClose, .{@as([]const u8, f.path)});
    try t.expectEqual(0, Ultra.live);
}
