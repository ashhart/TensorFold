//! The Qwen4 Ultra CLI frontend opens one inference owner for the existing standalone HTTP listener.
const std = @import("std");
const main = @import("main.zig");
const ultra = @import("root").qwen4_ultra;
const server = @import("server.zig");
const qwen4 = @import("server_qwen4.zig");
const model = @import("model.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

const Context = struct {
    session: *ultra.Session,
    text: *const ultra.Text,
    chat_end: ?u32,

    fn available(raw: *anyopaque) bool {
        const c: *Context = @ptrCast(@alignCast(raw));
        return c.session.healthy();
    }

    fn encode(raw: *anyopaque, a: std.mem.Allocator, prompt: qwen4.Prompt) ![]u32 {
        const c: *Context = @ptrCast(@alignCast(raw));
        return switch (prompt) {
            .completion => |s| c.text.completion(a, s),
            .chat => |chat| c.text.chatPrompt(a, chat.messages, chat.thinking),
        };
    }

    fn generate(raw: *anyopaque, token_ids: []const u32, max_tokens: u32, callback: model.TokenCallback, ctx: ?*anyopaque) !model.GenStats {
        const c: *Context = @ptrCast(@alignCast(raw));
        const Emit = struct {
            pub fn token(e: @This(), id: u32) !bool {
                if (id == e.chat_end) return false;
                return if (e.callback) |send| send(e.ctx, id) else true;
            }
            callback: model.TokenCallback,
            ctx: ?*anyopaque,
            chat_end: ?u32,
        };
        var p: ultra.Problem = .{};
        const st = try c.session.generate(token_ids, max_tokens, &p, Emit{ .callback = callback, .ctx = ctx, .chat_end = c.chat_end });
        return .{
            .prompt_tokens = @intCast(token_ids.len),
            .completion_tokens = st.generated,
            .cached_tokens = st.cached_tokens,
            .rounds = st.generated,
            .prefill_ms = st.prefill_ms,
            .decode_ms = st.decode_ms,
            .total_ms = st.prefill_ms + st.decode_ms,
            .tok_per_sec = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.generated)) * 1000 / st.decode_ms else 0,
        };
    }
};

fn same(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

const Options = struct {
    flags: main.ServeFlags,
    tokenizer: ?[]const u8 = null,
    budget: ?u64 = null,

    fn parse(args: []const [:0]const u8) !Options {
        var opts: Options = .{ .flags = try main.parseServeFlags(args) };
        var named = false;
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            if (same(flag, "--no-prefix-cache")) continue;
            if (i + 1 == args.len) return error.Qwen4VulkanFlagValue;
            i += 1;
            const value = args[i];
            if (same(flag, "--qwen4-tokenizer")) {
                opts.tokenizer = value;
            } else if (same(flag, "--budget-gib")) {
                opts.budget = try std.math.mul(u64, 1 << 30, try std.fmt.parseInt(u64, value, 10));
            } else if (same(flag, "--name")) {
                named = true;
            } else if (!same(flag, "--host") and !same(flag, "--port") and !same(flag, "--max-context") and !same(flag, "--device")) {
                return error.Qwen4VulkanUnsupportedServeFlag;
            }
        }
        if (!named) opts.flags.name = qwen4.model_id;
        return opts;
    }
};

pub fn run(a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8) !u8 {
    const opts = try Options.parse(flags);
    const tok_dir = try ultra.Text.tokenizerPath(a, io, dir, opts.tokenizer);
    defer a.free(tok_dir);
    var decoder = try Tokenizer.load(a, tok_dir);
    defer decoder.deinit();
    var text = try ultra.Text.open(a, io, dir, tok_dir);
    defer text.deinit();
    var p: ultra.Problem = .{};
    const session = ultra.Session.open(a, io, dir, .{
        .context = opts.flags.max_context,
        .max_tokens = 0,
        .device = opts.flags.dev_idx,
        .budget = opts.budget,
        .enable_prefix_cache = opts.flags.enable_prefix_cache,
    }, &p) catch |err| {
        if (p.len != 0) std.log.err("{s}", .{p.name()});
        return err;
    };
    defer session.close();
    var ctx: Context = .{ .session = session, .text = &text, .chat_end = decoder.tokenId(decoder.turnEndToken()) };
    var listener = server.ServerEngine.initQwen4(a, .{
        .ctx = &ctx,
        .device = session.name(),
        .context = opts.flags.max_context,
        .uma = session.integrated(),
        .available = Context.available,
        .encode = Context.encode,
        .generate = Context.generate,
    }, &decoder, opts.flags.name);
    listener.enable_prefix_cache = opts.flags.enable_prefix_cache;
    defer listener.deinit();
    try listener.serveHost(opts.flags.host, opts.flags.port);
    return 0;
}
