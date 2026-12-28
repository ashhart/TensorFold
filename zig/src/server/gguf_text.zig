//! GGUF tokenizer and chat template behind model_text.Text (integrated into HfText.load).
const std = @import("std");
const core = @import("core");
const gguf = core.gguf;
const tokenizer = @import("tokenizer");
const template = @import("template");
const json = @import("json");
const model_text = @import("model_text.zig");
const toStd = @import("hf_text.zig").toStd;
const Allocator = std.mem.Allocator;

/// Loaded GGUF text engine: HF tokenizer for BPE/Unigram or exact native score-ranked SPM BPE.
pub const GgufText = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    hf_tok: ?tokenizer.Tokenizer = null,
    direct_tok: ?gguf.tokenizer_codec.Tokenizer = null,
    hf_json: ?[]const u8 = null,
    source: []const u8 = "",
    overridden: bool = false,
    compiled: ?template.Compiled = null,
    specials: std.json.Value = .null,
    eos: []const u32 = &.{},
    prefix: []const u32 = &.{},
    suffix: []const u32 = &.{},

    /// Loads a GGUF checkpoint into an already-allocated HfText wrapper.
    pub fn loadInto(
        holder: anytype,
        gpa: Allocator,
        io: std.Io,
        path: []const u8,
        template_override: ?[]const u8,
        pa: Allocator,
        problem: *[]const u8,
    ) !@TypeOf(holder) {
        holder.native_gguf = try load(gpa, io, path, template_override, pa, problem);
        return holder;
    }

    /// Opens `path`, validates GGUF metadata, extracts tokenizer, EOS/BOS and chat template.
    pub fn load(
        gpa: Allocator,
        io: std.Io,
        path: []const u8,
        template_override: ?[]const u8,
        pa: Allocator,
        problem: *[]const u8,
    ) !*GgufText {
        var unsupported: gguf.FileUnsupported = .{};
        var file = gguf.File.openDiagnosed(gpa, io, path, .{}, &unsupported) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = try gguf.admit.describeParseError(pa, err, unsupported.toBorrowed(), path);
            return error.Load;
        };
        defer file.close(io);

        const t = try gpa.create(GgufText);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .arena = .init(gpa) };
        errdefer t.deinitInner();
        const a = t.arena.allocator();

        _ = gguf.admit.inspectDocument(pa, &file.document, problem) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return error.Load;
        };
        const meta = gguf.tokenizer_codec.readMetadata(&file.document) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = try std.fmt.allocPrint(pa, "cannot read GGUF tokenizer metadata ({s})", .{@errorName(err)});
            return error.Load;
        };

        const hf_json = gguf.tokenizer_codec.toHfTokenizerJson(a, &file.document) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = try std.fmt.allocPrint(pa, "cannot build tokenizer from GGUF metadata ({s})", .{@errorName(err)});
            return error.Load;
        };
        if (hf_json) |bytes| {
            t.hf_json = bytes;
            t.hf_tok = tokenizer.parse(gpa, bytes) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                problem.* = try std.fmt.allocPrint(pa, "cannot parse GGUF BPE/Unigram tokenizer ({s})", .{@errorName(err)});
                return error.Load;
            };
            t.hf_tok.?.memo = try tokenizer.Memo.create(std.heap.smp_allocator, 64 << 20);
        } else {
            t.direct_tok = gguf.tokenizer_codec.Tokenizer.fromDocument(gpa, &file.document) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                problem.* = try std.fmt.allocPrint(pa, "cannot load GGUF SPM tokenizer ({s})", .{@errorName(err)});
                return error.Load;
            };
        }

        t.eos = try meta.eosIds(a);
        if (meta.add_bos) if (meta.bos_id) |bos| {
            const p = try a.alloc(u32, 1);
            p[0] = bos;
            t.prefix = p;
        };
        if (meta.add_eos) if (meta.eos_id) |eos| {
            const s = try a.alloc(u32, 1);
            s[0] = eos;
            t.suffix = s;
        };
        t.specials = try buildSpecials(a, &file.document, meta);

        if (template_override) |override_path| {
            t.source = std.Io.Dir.cwd().readFileAlloc(io, override_path, a, .limited(16 << 20)) catch |err| {
                problem.* = try std.fmt.allocPrint(pa, "cannot read chat template override ({s})", .{@errorName(err)});
                return error.Load;
            };
            t.overridden = true;
        } else if (meta.chat_template.len > 0) {
            t.source = try a.dupe(u8, meta.chat_template);
        }

        if (t.source.len > 0) {
            var diag: template.Diag = .{};
            defer if (diag.msg.len > 0) gpa.free(diag.msg);
            t.compiled = template.compile(gpa, t.source, &diag) catch |err| {
                problem.* = try std.fmt.allocPrint(pa, "the chat template does not compile: {s} ({s})", .{ diag.msg, @errorName(err) });
                return error.Load;
            };
        }
        return t;
    }

    fn deinitInner(t: *GgufText) void {
        if (t.compiled) |*c| c.deinit();
        if (t.hf_tok) |*tok| tok.deinit();
        if (t.direct_tok) |*tok| tok.deinit();
        t.arena.deinit();
    }

    pub fn deinit(t: *GgufText) void {
        const gpa = t.gpa;
        t.deinitInner();
        gpa.destroy(t);
    }

    pub fn identity(t: *const GgufText, a: Allocator) Allocator.Error![32]u8 {
        if (t.hf_tok) |*tok| return tokenizer.identity(tok, a);
        return t.direct_tok.?.identity();
    }

    pub fn renderer(t: *const GgufText) []const u8 {
        if (t.overridden) return "the --chat-template file";
        return if (t.source.len > 0) "the GGUF checkpoint's" else "none: chat requests are refused, completion prompts are served";
    }

    pub fn text(t: *GgufText) model_text.Text {
        const exact = if (t.hf_tok) |*tok|
            (if (tok.decoder) |*d| d.tokenLocal() else false)
        else
            true;
        return .{
            .exact_token_bytes = exact,
            .raw = if (t.hf_tok) |*tok| @import("fast_sse/source.zig").Source.hf(tok) else null,
            .ctx = t,
            .vtable = if (t.hf_json != null) &vtable_with_grammar else &vtable_plain,
        };
    }

    const vtable_with_grammar: model_text.Text.VTable = makeVTable(grammarJsonFn);
    const vtable_plain: model_text.Text.VTable = makeVTable(null);

    fn makeVTable(comptime grammar_fn: ?*const fn (*anyopaque, Allocator) Allocator.Error![]u8) model_text.Text.VTable {
        return .{
            .encode = encodeFn,
            .decode = decodeFn,
            .token_id = tokenIdFn,
            .token_string = tokenStringFn,
            .vocab_size = vocabFn,
            .eos_ids = eosFn,
            .added = addedFn,
            .render = renderFn,
            .template_source = sourceFn,
            .template_parts = partsFn,
            .special = specialFn,
            .token_bytes = tokenBytesFn,
            .token_piece = tokenPieceFn,
            .encode_plain = encodePlainFn,
            .encode_masked = encodeMaskedFn,
            .encode_suffix = encodeSuffixFn,
            .can_split = canSplitFn,
            .grammar_tokenizer_json = grammar_fn,
        };
    }

    fn self(ctx: *anyopaque) *GgufText {
        return @ptrCast(@alignCast(ctx));
    }

    fn encodeFn(ctx: *anyopaque, a: Allocator, s: []const u8, add_special: bool) model_text.Error![]u32 {
        const t = self(ctx);
        if (t.hf_tok) |*tok| {
            const ids = tok.encode(a, s) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.Template;
            if (!add_special or (t.prefix.len == 0 and t.suffix.len == 0)) return ids;
            defer a.free(ids);
            return std.mem.concat(a, u32, &.{ t.prefix, ids, t.suffix });
        }
        return t.direct_tok.?.encode(a, s, add_special);
    }

    fn encodePlainFn(ctx: *anyopaque, a: Allocator, s: []const u8) model_text.Error![]u32 {
        const t = self(ctx);
        if (t.hf_tok) |*tok| {
            return tok.encodePlain(a, s) catch |e| if (e == error.OutOfMemory) error.OutOfMemory else error.Template;
        }
        return t.direct_tok.?.encodePlain(a, s);
    }

    fn encodeMaskedFn(ctx: *anyopaque, a: Allocator, s: []const u8, spans: []const model_text.Span, problem: *[]const u8) model_text.Error![]u32 {
        const t = self(ctx);
        if (t.hf_tok) |*tok| {
            return tok.encodeMasked(a, s, spans) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                problem.* = "the GGUF tokenizer cannot encode this prompt with request byte provenance";
                return error.Template;
            };
        }
        // Score-ranked SPM BPE: encode template spans with specials and untrusted request spans plain.
        const dt = &t.direct_tok.?;
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var pos: usize = 0;
        var at_start = true;
        for (spans) |span| {
            if (span[0] > span[1] or span[1] > s.len or span[0] < pos) {
                problem.* = "invalid request provenance spans";
                return error.Template;
            }
            if (span[0] > pos) {
                const seg = try dt.encodeSegment(a, s[pos..span[0]], true, &at_start);
                defer a.free(seg);
                try out.appendSlice(a, seg);
            }
            if (span[1] > span[0]) {
                const seg = try dt.encodeSegment(a, s[span[0]..span[1]], false, &at_start);
                defer a.free(seg);
                for (seg) |id| if (dt.isSpecial(id)) {
                    problem.* = "request text formed a GGUF control token";
                    return error.Template;
                };
                try out.appendSlice(a, seg);
            }
            pos = span[1];
        }
        if (pos < s.len) {
            const seg = try dt.encodeSegment(a, s[pos..], true, &at_start);
            defer a.free(seg);
            try out.appendSlice(a, seg);
        }
        return out.toOwnedSlice(a);
    }

    fn encodeSuffixFn(ctx: *anyopaque, a: Allocator, s: []const u8, spans: []const model_text.Span, cut: usize, prefix_ids: []const u32, problem: *[]const u8) model_text.Error!?[]u32 {
        const t = self(ctx);
        if (t.hf_tok) |*tok| {
            return tokenizer.split_barrier.encodeMaskedSuffix(tok, a, s, spans, cut, prefix_ids) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                problem.* = "the GGUF tokenizer cannot encode this prompt suffix with request byte provenance";
                return error.Template;
            };
        }
        return null;
    }

    fn canSplitFn(ctx: *anyopaque, s: []const u8, spans: []const model_text.Span, cut: usize, last_prefix_id: u32) bool {
        const t = self(ctx);
        if (t.hf_tok) |*tok| return tokenizer.split_barrier.canSplitMasked(tok, s, spans, cut, last_prefix_id);
        return false;
    }

    fn decodeFn(ctx: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        const t = self(ctx);
        if (t.hf_tok) |*tok| {
            return tok.decode(a, ids, false) catch |e| if (e == error.OutOfMemory) error.OutOfMemory else a.dupe(u8, "\u{fffd}");
        }
        return t.direct_tok.?.decode(a, ids, false);
    }

    fn tokenIdFn(ctx: *anyopaque, piece: []const u8) ?u32 {
        const t = self(ctx);
        if (t.hf_tok) |*tok| return tok.specialTokenId(piece);
        return t.direct_tok.?.tokenId(piece);
    }

    fn tokenStringFn(ctx: *anyopaque, a: Allocator, id: u32) Allocator.Error![]u8 {
        const piece = tokenPieceFn(ctx, id) orelse return a.dupe(u8, "");
        return a.dupe(u8, piece);
    }

    fn tokenPieceFn(ctx: *anyopaque, id: u32) ?[]const u8 {
        const t = self(ctx);
        if (t.hf_tok) |*tok| return tok.id_to_token.get(id);
        return t.direct_tok.?.tokenPiece(id);
    }

    fn tokenBytesFn(ctx: *anyopaque, a: Allocator, id: u32) Allocator.Error!?[]u8 {
        const t = self(ctx);
        if (t.hf_tok) |*tok| return tok.tokenBytes(a, id) catch |e| if (e == error.OutOfMemory) error.OutOfMemory else null;
        return t.direct_tok.?.tokenBytes(a, id);
    }

    fn vocabFn(ctx: *anyopaque) u32 {
        const t = self(ctx);
        if (t.hf_tok) |*tok| return @intCast(tok.id_to_token.tokens.items.len);
        return t.direct_tok.?.meta.vocab_size;
    }

    fn eosFn(ctx: *anyopaque) []const u32 {
        return self(ctx).eos;
    }

    fn specialFn(ctx: *anyopaque, id: u32) bool {
        const t = self(ctx);
        if (t.hf_tok) |*tok| {
            const piece = tok.id_to_token.get(id) orelse return false;
            return tok.specials.contains(piece);
        }
        return t.direct_tok.?.isSpecial(id);
    }

    fn addedFn(ctx: *anyopaque, id: u32) bool {
        const t = self(ctx);
        if (t.hf_tok) |*tok| return tok.isAdded(id);
        return t.direct_tok.?.isAdded(id);
    }

    fn sourceFn(ctx: *anyopaque) []const u8 {
        return self(ctx).source;
    }

    fn partsFn(ctx: *anyopaque) [2][]const u8 {
        return .{ self(ctx).source, "" };
    }

    fn grammarJsonFn(ctx: *anyopaque, a: Allocator) Allocator.Error![]u8 {
        const t = self(ctx);
        if (t.hf_json) |bytes| return a.dupe(u8, bytes);
        return a.dupe(u8, "");
    }

    fn renderFn(ctx: *anyopaque, a: Allocator, messages: json.Value, options: model_text.RenderOptions, problem: *[]const u8) model_text.Error!model_text.Rendered {
        const t = self(ctx);
        const compiled = if (t.compiled) |*c| c else {
            problem.* = "this GGUF checkpoint has no chat template: pass --chat-template or send a completion prompt";
            return error.Template;
        };
        var globals: std.json.ObjectMap = .empty;
        if (t.specials == .object) {
            var it = t.specials.object.iterator();
            while (it.next()) |e| try globals.put(a, e.key_ptr.*, e.value_ptr.*);
        }
        try globals.put(a, "thinking_mode", .{ .string = if (options.enable_thinking) "thinking" else "chat" });
        var context: std.json.ObjectMap = .empty;
        try context.put(a, "enable_thinking", .{ .bool = options.enable_thinking });
        if (options.reasoning_effort) |e| try context.put(a, "reasoning_effort", .{ .string = e });
        if (options.hidden_tools) |names| try context.put(a, "hidden_tools", try toStd(a, names));
        var diag: template.Diag = .{};
        const tools: std.json.Value = if (options.tools) |tl| try toStd(a, tl) else .null;
        const out = template.renderMarked(a, compiled, try toStd(a, messages), tools, .{ .object = context }, .{ .object = globals }, options.add_generation_prompt, &diag, options.message_starts) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            problem.* = diag.msg;
            return error.Template;
        };
        return .{ .text = out.s, .spans = out.spans };
    }
};

fn buildSpecials(a: Allocator, doc: *const gguf.Document, meta: gguf.tokenizer_codec.Metadata) !std.json.Value {
    const view = try doc.tokenizer();
    const tokens = view.tokens.?;
    var obj: std.json.ObjectMap = .empty;
    const pairs = [_]struct { key: []const u8, id: ?u32 }{
        .{ .key = "bos_token", .id = meta.bos_id },
        .{ .key = "eos_token", .id = meta.eos_id },
        .{ .key = "unk_token", .id = meta.unk_id },
        .{ .key = "pad_token", .id = meta.pad_id },
        .{ .key = "eot_token", .id = meta.eot_id },
    };
    for (pairs) |pair| {
        if (pair.id) |id| {
            const val = tokens.at(id) catch continue;
            try obj.put(a, pair.key, .{ .string = try a.dupe(u8, val.string) });
        }
    }
    return .{ .object = obj };
}
