//! `mlx_tf generate` for Qwen4: one greedy reply on the native Metal engine, its text on stdout and ids on stderr.
const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;

fn out(bytes: []const u8) void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = write(1, bytes.ptr + off, bytes.len - off);
        if (n <= 0) return;
        off += @intCast(n);
    }
}

const Print = struct {
    tokenizer: *const Tokenizer,
    ids: *std.ArrayList(u32),
    a: std.mem.Allocator,
    chat_end: ?u32,

    pub fn token(p: Print, id: u32) !bool {
        if (id == p.chat_end) return false;
        try p.ids.append(p.a, id);
        out(p.tokenizer.decodeToken(id));
        return true;
    }
};

/// A chat request's messages for one user turn holding `prompt`.
fn userTurn(a: std.mem.Allocator, prompt: []const u8) !std.json.Parsed(std.json.Value) {
    const quoted = try std.json.Stringify.valueAlloc(a, prompt, .{});
    defer a.free(quoted);
    const json = try std.fmt.allocPrint(a, "[{{\"role\":\"user\",\"content\":{s}}}]", .{quoted});
    defer a.free(json);
    return std.json.parseFromSlice(std.json.Value, a, json, .{});
}

pub fn run(a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8) !u8 {
    return runWith(@import("root").qwen4_ultra, a, io, dir, flags);
}

/// `run` over a standalone backend: its batched verify refusal comes before tokenizer, checkpoint or device work.
pub fn runWith(comptime Ultra: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8) !u8 {
    if (Ultra.refusal()) |why| {
        std.debug.print("mlx_tf generate (Qwen4): {s}\n", .{why});
        return 2;
    }
    var prompt: []const u8 = "The capital of France is";
    var chat = false;
    var thinking = true;
    var max_tokens: usize = 16;
    var context: usize = 8192;
    var tokenizer: ?[]const u8 = null;
    var i: usize = 0;
    while (i < flags.len) : (i += 1) {
        const flag = flags[i];
        if (std.mem.eql(u8, flag, "--chat")) {
            chat = true;
            continue;
        }
        if (std.mem.eql(u8, flag, "--no-thinking")) {
            thinking = false;
            continue;
        }
        if (i + 1 == flags.len) return error.Qwen4FlagValue;
        i += 1;
        const value = flags[i];
        if (std.mem.eql(u8, flag, "--prompt") or std.mem.eql(u8, flag, "-p")) {
            prompt = value;
        } else if (std.mem.eql(u8, flag, "--max-tokens") or std.mem.eql(u8, flag, "-m")) {
            max_tokens = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--max-context")) {
            context = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--qwen4-tokenizer")) {
            tokenizer = value;
        } else if (std.mem.eql(u8, flag, "--temp") or std.mem.eql(u8, flag, "--temperature")) {
            if (try std.fmt.parseFloat(f32, value) != 0) return error.Qwen4GreedyOnly;
        } else {
            std.debug.print("mlx_tf generate (Qwen4): unsupported {s}; flags: --prompt --chat --no-thinking --max-tokens --max-context --qwen4-tokenizer\n", .{flag});
            return 2;
        }
    }
    const tok_dir = try Ultra.Text.tokenizerPath(a, io, dir, tokenizer);
    defer a.free(tok_dir);
    var decoder = try Tokenizer.load(a, tok_dir);
    defer decoder.deinit();
    var text = try Ultra.Text.open(a, io, dir, tok_dir);
    defer text.deinit();
    const ids = if (chat) blk: {
        const messages = try userTurn(a, prompt);
        defer messages.deinit();
        break :blk try text.chatPrompt(a, messages.value, thinking);
    } else try text.completion(a, prompt);
    defer a.free(ids);
    var reply: std.ArrayList(u32) = .empty;
    defer reply.deinit(a);
    var p: Ultra.Problem = .{};
    const print: Print = .{ .tokenizer = &decoder, .ids = &reply, .a = a, .chat_end = decoder.piece_to_id.get(decoder.turnEndToken()) };
    Ultra.generate(a, io, dir, ids, .{ .context = context }, max_tokens, &p, print) catch |err| {
        if (p.len != 0) std.log.err("Qwen4 Metal refused {s}", .{p.name()});
        return err;
    };
    out("\n");
    std.debug.print("prompt ids {d}, reply ids:", .{ids.len});
    for (reply.items) |id| std.debug.print(" {d}", .{id});
    std.debug.print("\n", .{});
    return 0;
}

test "mlx_tf Qwen4 generate: a chat prompt is one user turn with its text quoted" {
    const m = try userTurn(std.testing.allocator, "Name one \"primary\" color in English.");
    defer m.deinit();
    const turn = m.value.array.items;
    try std.testing.expectEqual(@as(usize, 1), turn.len);
    try std.testing.expectEqualStrings("user", turn[0].object.get("role").?.string);
    try std.testing.expectEqualStrings("Name one \"primary\" color in English.", turn[0].object.get("content").?.string);
}
