//! include/tensorfold.h for Qwen4: one greedy lane without drafts on the native engine, free of Metal and macOS names.
const std = @import("std");
const rules = @import("c_api_rules.zig");

/// One open model on `Ultra`, the standalone Qwen4 root of a backend.
pub fn Engine(comptime Ultra: type) type {
    return struct {
        const Self = @This();

        a: std.mem.Allocator,
        io: std.Io,
        text: Ultra.Text,
        session: *Ultra.Session,
        turn_end: ?u32,
        device_cstr: [128]u8 = @splat(0),

        pub fn open(a: std.mem.Allocator, io: std.Io, model: []const u8, draft: ?[]const u8, max_context: u32) !*Self {
            if (draft != null) return error.DrafterNotSupported;
            const e = try a.create(Self);
            errdefer a.destroy(e);
            const tokenizer_dir = try Ultra.Text.tokenizerPath(a, io, model, null);
            defer a.free(tokenizer_dir);
            var text = try Ultra.Text.open(a, io, model, tokenizer_dir);
            errdefer text.deinit();
            var p: Ultra.Problem = .{};
            const context = if (max_context == 0) 8192 else max_context;
            const session = Ultra.Session.open(a, io, model, .{ .context = context }, &p) catch |err| {
                if (p.len != 0) std.log.warn("Qwen4 refused {s}", .{p.name()});
                return err;
            };
            e.* = .{ .a = a, .io = io, .text = text, .session = session, .turn_end = text.tok.specialTokenId("<|im_end|>") };
            const name = session.name();
            const n = @min(name.len, e.device_cstr.len - 1);
            @memcpy(e.device_cstr[0..n], name[0..n]);
            return e;
        }

        pub fn close(e: *Self) void {
            e.session.close();
            e.text.deinit();
            e.a.destroy(e);
        }

        fn encode(e: *const Self, prompt: []const u8, o: anytype) ![]u32 {
            if (o.use_chat_template == 0) return e.text.completion(e.a, prompt);
            var turn: std.json.ObjectMap = .empty;
            defer turn.deinit(e.a);
            try turn.put(e.a, "role", .{ .string = "user" });
            try turn.put(e.a, "content", .{ .string = prompt });
            var turns = [_]std.json.Value{.{ .object = turn }};
            return e.text.chatPrompt(e.a, .{ .array = .fromOwnedSlice(e.a, &turns) }, o.enable_thinking != 0);
        }

        const Reply = struct {
            e: *const Self,
            gate: *rules.Gate,

            /// Ends at the turn's end too, as `mlx_tf generate` does: config.json's end ids may not list it.
            pub fn token(r: Reply, id: u32) !bool {
                if (id == r.e.turn_end) return false;
                const bytes = try r.e.text.tok.tokenBytes(r.e.a, id) orelse return error.TokenHasNoBytesAlone;
                defer r.e.a.free(bytes);
                return rules.Gate.onToken(r.gate, id, bytes.ptr, bytes.len) != 0;
            }
        };

        /// The header's code for one reply. On success it fills `stats`, except the tokens that `gate` counts.
        pub fn generate(e: *Self, prompt: ?[*]const u8, len: usize, images: u32, o: anytype, gate: *rules.Gate, stats: anytype) i32 {
            if (!greedy(o)) return rules.bad_option;
            if (images != 0) return -10;
            const start = std.Io.Clock.awake.now(e.io);
            const text = if (len == 0) "" else (prompt orelse return -5)[0..len];
            const ids = e.encode(text, o) catch |err| return if (err == error.OutOfMemory) -2 else -3;
            defer e.a.free(ids);
            if (ids.len == 0) return -5;
            if (ids.len >= e.session.capacity) return -6;
            var p: Ultra.Problem = .{};
            const ran = e.session.generate(ids, o.max_tokens, &p, Reply{ .e = e, .gate = gate }) catch |err|
                return if (err == error.OutOfMemory) -2 else -4;
            const total = start.durationTo(std.Io.Clock.awake.now(e.io)).toNanoseconds();
            stats.* = .{
                .prompt_tokens = @intCast(ids.len),
                .rounds = ran.generated,
                .cached_tokens = ran.cached_tokens,
                .prefill_ms = ran.prefill_ms,
                .decode_ms = ran.decode_ms,
                .total_ms = @as(f64, @floatFromInt(total)) / 1e6,
                .tok_per_sec = if (ran.decode_ms > 0) @as(f64, @floatFromInt(ran.generated)) / (ran.decode_ms / 1e3) else 0,
            };
            return 0;
        }
    };
}

/// All the Session can do. At temperature 0, top_p, top_k, min_p and seed change nothing.
fn greedy(o: anytype) bool {
    return o.temperature == 0 and o.stop_on_eos != 0 and
        o.repetition_penalty == 1 and o.frequency_penalty == 0 and o.presence_penalty == 0;
}
