//! The tokenizer and chat template a server renders prompts and replies with (the tok and jinja branches plug in here).
const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;

pub const RenderOptions = struct {
    /// The offered tools (a JSON array), or null.
    tools: ?json.Value = null,
    add_generation_prompt: bool = true,
    /// Also ``thinking_mode`` ("thinking" or "chat") for templates that read that switch.
    enable_thinking: bool = false,
    reasoning_effort: ?[]const u8 = null,
    /// A request's ``clear_thinking``; a GLM-5.3 template takes it over the server's.
    clear_thinking: ?bool = null,
    tool_choice: ?json.Value = null,
    response_format: ?json.Value = null,
    /// ``chat_template_kwargs.hidden_tools``, a list of tool names, given to the template as ``hidden_tools``.
    hidden_tools: ?json.Value = null,
    /// The server serves images: native image parts may render.
    images: bool = false,
    /// Native DeepSeek renders one ordinary image placeholder per video; the server expands it in part order.
    video_as_images: bool = false,
    /// Set to the byte where each message's own output starts (sorted); left empty by renderers that can't say.
    message_starts: ?*[]usize = null,
};

pub const Error = error{ Template, OutOfMemory };
pub const Span = [2]usize;
pub const Segment = struct { end: usize, allow_special: bool };

/// The real rendered bytes and the half-open request ranges within them.
pub const Rendered = struct {
    text: []const u8,
    spans: []const Span = &.{},
    /// Release encoders may reset BPE at each segment, including adjacent ordinary template fragments.
    segments: []const Segment = &.{},

    pub fn isTemplate(r: Rendered, start: usize, end: usize) bool {
        if (start == end) return true;
        var lo: usize = 0;
        var hi = r.spans.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (r.spans[mid][1] <= start) lo = mid + 1 else hi = mid;
        }
        return lo == r.spans.len or r.spans[lo][0] >= end;
    }

    pub fn lastTemplate(r: Rendered, word: []const u8) ?usize {
        var end = r.text.len;
        while (std.mem.lastIndexOf(u8, r.text[0..end], word)) |at| {
            if (r.isTemplate(at, at + word.len)) return at;
            end = at;
        }
        return null;
    }

    pub fn slice(r: Rendered, a: Allocator, start: usize, end: usize) Allocator.Error!Rendered {
        if (start == end) return .{ .text = r.text[start..end] };
        var spans: std.ArrayList(Span) = .empty;
        for (r.spans) |p| {
            if (p[0] >= end) break;
            if (p[1] > start) try spans.append(a, .{ @max(start, p[0]) - start, @min(end, p[1]) - start });
        }
        var segments: std.ArrayList(Segment) = .empty;
        var from: usize = 0;
        for (r.segments) |s| {
            if (s.end > start and from < end)
                try segments.append(a, .{ .end = @min(s.end, end) - start, .allow_special = s.allow_special });
            from = s.end;
        }
        return .{ .text = r.text[start..end], .spans = spans.items, .segments = segments.items };
    }

    pub fn encode(r: Rendered, t: Text, a: Allocator, problem: *[]const u8) Error![]u32 {
        if (r.segments.len > 0) {
            var out: std.ArrayList(u32) = .empty;
            errdefer out.deinit(a);
            var start: usize = 0;
            for (r.segments) |s| {
                if (s.end <= start or s.end > r.text.len or (s.allow_special and !r.isTemplate(start, s.end))) {
                    problem.* = "invalid or untrusted Kimi prompt segment";
                    return error.Template;
                }
                const piece = r.text[start..s.end];
                const ids = try t.encodeMasked(a, piece, if (s.allow_special) &.{} else &.{.{ 0, piece.len }}, problem);
                defer a.free(ids);
                try out.appendSlice(a, ids);
                start = s.end;
            }
            if (start != r.text.len) {
                problem.* = "incomplete Kimi prompt segment boundaries";
                return error.Template;
            }
            return out.toOwnedSlice(a);
        }
        if (t.vtable.format == .kimi and r.text.len > 0) {
            problem.* = "Kimi chat requires its release segment boundaries";
            return error.Template;
        }
        return t.encodeMasked(a, r.text, r.spans, problem);
    }

    /// Encodes `r` reusing `prefix_ids` for `[0..cut)` when the tokenizer proves a split barrier, else null.
    pub fn encodeSuffix(r: Rendered, t: Text, a: Allocator, cut: usize, prefix_ids: []const u32, problem: *[]const u8) Error!?[]u32 {
        if (r.segments.len > 0 or t.vtable.format == .kimi) return null;
        return t.encodeSuffix(a, r.text, r.spans, cut, prefix_ids, problem);
    }

    /// Returns true iff `r` has a proven tokenizer split barrier at `cut` ending with `last_prefix_id`.
    pub fn canSplit(r: Rendered, t: Text, cut: usize, last_prefix_id: u32) bool {
        if (r.segments.len > 0 or t.vtable.format == .kimi) return false;
        return t.canSplit(r.text, r.spans, cut, last_prefix_id);
    }

    pub fn appendPlain(r: Rendered, a: Allocator, label: []const u8) Allocator.Error!Rendered {
        if (label.len == 0) return r;
        const spans = try a.alloc(Span, r.spans.len + 1);
        errdefer a.free(spans);
        @memcpy(spans[0..r.spans.len], r.spans);
        spans[r.spans.len] = .{ r.text.len, r.text.len + label.len };
        var segments: []const Segment = &.{};
        if (r.segments.len > 0) {
            const out = try a.alloc(Segment, r.segments.len + 1);
            @memcpy(out[0..r.segments.len], r.segments);
            out[r.segments.len] = .{ .end = r.text.len + label.len, .allow_special = false };
            segments = out;
        }
        return .{ .text = try std.mem.concat(a, u8, &.{ r.text, label }), .spans = spans, .segments = segments };
    }

    /// Media replacement is limited to template-written occurrences, with every other range retained.
    pub fn replaceTemplate(r: Rendered, a: Allocator, old: []const u8, new: []const u8) Allocator.Error!Rendered {
        if (old.len == 0) return r;
        var text: std.ArrayList(u8) = .empty;
        var spans: std.ArrayList(Span) = .empty;
        var cursor: usize = 0;
        var done: usize = 0;
        while (std.mem.indexOfPos(u8, r.text, done, old)) |hit| {
            try r.appendRange(a, &text, &spans, &cursor, done, hit);
            while (cursor < r.spans.len and r.spans[cursor][1] <= hit) cursor += 1;
            if (cursor < r.spans.len and r.spans[cursor][0] < hit + old.len) {
                try r.appendRange(a, &text, &spans, &cursor, hit, hit + old.len);
            } else try text.appendSlice(a, new);
            done = hit + old.len;
        }
        try r.appendRange(a, &text, &spans, &cursor, done, r.text.len);
        return .{ .text = text.items, .spans = spans.items };
    }

    fn appendRange(r: Rendered, a: Allocator, text: *std.ArrayList(u8), spans: *std.ArrayList(Span), cursor: *usize, start: usize, end: usize) Allocator.Error!void {
        const offset = text.items.len;
        try text.appendSlice(a, r.text[start..end]);
        while (cursor.* < r.spans.len and r.spans[cursor.*][1] <= start) cursor.* += 1;
        for (r.spans[cursor.*..]) |p| {
            if (p[0] >= end) break;
            if (p[1] > start) try spans.append(a, .{ offset + @max(start, p[0]) - start, offset + @min(end, p[1]) - start });
        }
    }
};

pub const Text = struct {
    /// The release Inkling 2 reply controls; set only from config.json's model_type.
    native_inkling2: bool = false,
    native_deepseek: bool = false,
    /// ERNIE 5.5's tool-call markup is read as calls; set only from a tokenizer that holds its marker tokens.
    native_ernie: bool = false,
    /// Hy4 templates whose thinking switch is the no_think effort.
    hy4_no_think: bool = false,
    /// The chat template renders ``defer_loading`` and ``tool_reference`` itself (deferred_tools.zig).
    deferred_native: bool = false,
    /// A request without tools renders results without their call ids (Flash Next): the server sorts them by call.
    positional_without_tools: bool = false,
    /// As positional_without_tools, for a request offering tools: a --chat-template may render the two differently.
    positional_with_tools: bool = false,
    /// ``token_bytes`` gives every id its own exact bytes, whatever its neighbours: a token-local decoder.
    exact_token_bytes: bool = false,
    /// Set where ``decode`` only joins its tokens' own bytes: streams read each once. A new ``decode`` clears it.
    raw: ?@import("fast_sse/source.zig").Source = null,
    ctx: *anyopaque,
    vtable: *const VTable,

    /// Whether a request's results reach the template by position, in the render mode its tools select.
    pub fn positionalResults(t: Text, with_tools: bool) bool {
        return if (with_tools) t.positional_with_tools else t.positional_without_tools;
    }

    pub const VTable = struct {
        format: enum { template, kimi } = .template,
        /// Ids of ``text``, special-token text included as its token; ``add_special`` adds what the tokenizer prepends.
        encode: *const fn (ctx: *anyopaque, a: Allocator, text: []const u8, add_special: bool) Error![]u32,
        /// UTF-8 of ``ids`` with special tokens; bytes ending mid-character decode as U+FFFD, as Python's replace does.
        decode: *const fn (ctx: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8,
        /// The id of a token the vocabulary holds whole (``convert_tokens_to_ids``), else null.
        token_id: *const fn (ctx: *anyopaque, piece: []const u8) ?u32,
        /// A token's vocabulary string (``convert_ids_to_tokens``).
        token_string: *const fn (ctx: *anyopaque, a: Allocator, id: u32) Allocator.Error![]u8,
        /// Tokens including added ones.
        vocab_size: *const fn (ctx: *anyopaque) u32,
        eos_ids: *const fn (ctx: *anyopaque) []const u32,
        /// The chat template on ``messages`` (a JSON array) as text; on ``Template`` failure ``problem`` says why.
        render: *const fn (ctx: *anyopaque, a: Allocator, messages: json.Value, options: RenderOptions, problem: *[]const u8) Error!Rendered,
        /// The template source, read for the reasoning efforts it names.
        template_source: *const fn (ctx: *anyopaque) []const u8,
        /// Every template a render may choose (default, tool_use), unallocated; null: the set can't be told.
        template_parts: ?*const fn (ctx: *anyopaque) [2][]const u8 = null,
        /// Whether an id is a special token (an added token flagged special); null: none are known.
        special: ?*const fn (ctx: *anyopaque, id: u32) bool = null,
        /// Membership in the added-token table, including entries not flagged special; null: none are known.
        added: ?*const fn (ctx: *anyopaque, id: u32) bool = null,
        /// Ids of ``text`` with no added token matched (a spelled special token is plain text); null: ``encode``.
        encode_plain: ?*const fn (ctx: *anyopaque, a: Allocator, text: []const u8) Error![]u32 = null,
        /// Required when rendering request ranges; absent providers fail closed.
        encode_masked: ?*const fn (ctx: *anyopaque, a: Allocator, text: []const u8, spans: []const Span, problem: *[]const u8) Error![]u32 = null,
        /// Optional barrier-verified suffix encoder reusing `prefix_ids` for `[0..cut)`; null means fall back.
        encode_suffix: ?*const fn (ctx: *anyopaque, a: Allocator, text: []const u8, spans: []const Span, cut: usize, prefix_ids: []const u32, problem: *[]const u8) Error!?[]u32 = null,
        /// Optional barrier check proving `text` and `spans` split cleanly at `cut`; null means unknown.
        can_split: ?*const fn (ctx: *anyopaque, text: []const u8, spans: []const Span, cut: usize, last_prefix_id: u32) bool = null,
        /// A token's own bytes (a partial UTF-8 sequence kept whole) for logprob rows; null: the tokenizer can't say.
        token_bytes: ?*const fn (ctx: *anyopaque, a: Allocator, id: u32) Allocator.Error!?[]u8 = null,
        /// Borrowed vocabulary piece for `id` with no allocation; null when the tokenizer cannot lend one.
        token_piece: ?*const fn (ctx: *anyopaque, id: u32) ?[]const u8 = null,
        /// Optional synthesized HF tokenizer.json for checkpoints without one (e.g. Tekken v15).
        grammar_tokenizer_json: ?*const fn (ctx: *anyopaque, a: Allocator) Allocator.Error![]u8 = null,
    };

    pub fn encode(t: Text, a: Allocator, text: []const u8, add_special: bool) Error![]u32 {
        return t.vtable.encode(t.ctx, a, text, add_special);
    }

    pub fn encodePlain(t: Text, a: Allocator, text: []const u8) Error![]u32 {
        const f = t.vtable.encode_plain orelse return t.encode(a, text, false);
        return f(t.ctx, a, text);
    }

    pub fn decode(t: Text, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        return t.vtable.decode(t.ctx, a, ids);
    }

    pub fn tokenId(t: Text, piece: []const u8) ?u32 {
        return t.vtable.token_id(t.ctx, piece);
    }

    pub fn tokenString(t: Text, a: Allocator, id: u32) Allocator.Error![]u8 {
        return t.vtable.token_string(t.ctx, a, id);
    }

    pub fn vocabSize(t: Text) u32 {
        return t.vtable.vocab_size(t.ctx);
    }

    /// A token's own bytes, or null when this text cannot give them.
    pub fn tokenBytes(t: Text, a: Allocator, id: u32) Allocator.Error!?[]u8 {
        const f = t.vtable.token_bytes orelse return null;
        return f(t.ctx, a, id);
    }

    /// Borrowed vocabulary piece for `id` without allocating, or null if unsupported.
    pub fn tokenPiece(t: Text, id: u32) ?[]const u8 {
        const f = t.vtable.token_piece orelse return null;
        return f(t.ctx, id);
    }

    pub fn eosIds(t: Text) []const u32 {
        return t.vtable.eos_ids(t.ctx);
    }

    pub fn render(t: Text, a: Allocator, messages: json.Value, options: RenderOptions, problem: *[]const u8) Error!Rendered {
        var shown = options;
        if (!t.deferred_native) shown.tools = try @import("deferred_tools.zig").shown(a, options.tools);
        return t.vtable.render(t.ctx, a, messages, shown, problem);
    }

    /// The chat template's ids, as ``apply_chat_template(tokenize=True)`` gives them.
    pub fn renderIds(t: Text, a: Allocator, messages: json.Value, options: RenderOptions, problem: *[]const u8) Error![]u32 {
        const rendered = try t.render(a, messages, options, problem);
        return rendered.encode(t, a, problem);
    }

    pub fn encodeMasked(t: Text, a: Allocator, text: []const u8, spans: []const Span, problem: *[]const u8) Error![]u32 {
        if (spans.len == 0) return t.encode(a, text, false);
        const encode_masked = t.vtable.encode_masked orelse {
            problem.* = "the tokenizer does not support request byte provenance";
            return error.Template;
        };
        return encode_masked(t.ctx, a, text, spans, problem);
    }

    pub fn encodeSuffix(t: Text, a: Allocator, text: []const u8, spans: []const Span, cut: usize, prefix_ids: []const u32, problem: *[]const u8) Error!?[]u32 {
        const f = t.vtable.encode_suffix orelse return null;
        return f(t.ctx, a, text, spans, cut, prefix_ids, problem);
    }

    pub fn canSplit(t: Text, text: []const u8, spans: []const Span, cut: usize, last_prefix_id: u32) bool {
        const f = t.vtable.can_split orelse return false;
        return f(t.ctx, text, spans, cut, last_prefix_id);
    }

    pub fn templateSource(t: Text) []const u8 {
        return t.vtable.template_source(t.ctx);
    }

    pub fn templateParts(t: Text) ?[2][]const u8 {
        const f = t.vtable.template_parts orelse return null;
        return f(t.ctx);
    }

    pub fn isAdded(t: Text, id: u32) bool {
        const f = t.vtable.added orelse return false;
        return f(t.ctx, id);
    }

    pub fn isSpecial(t: Text, id: u32) bool {
        const f = t.vtable.special orelse return false;
        return f(t.ctx, id);
    }

    pub fn grammarTokenizerJson(t: Text, a: Allocator) Allocator.Error!?[]u8 {
        const f = t.vtable.grammar_tokenizer_json orelse return null;
        return try f(t.ctx, a);
    }
};
