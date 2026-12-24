//! A checkpoint's tokenizer.json and chat template behind ``model_text.Text`` (our tokenizer and template engines).
const std = @import("std");
const tokenizer = @import("tokenizer");
const template = @import("template");
const json = @import("json");
const model_text = @import("model_text.zig");
const KimiText = @import("kimi_text.zig").KimiText;
const nemochonk_text = @import("nemochonk_text.zig");
const NemochonkText = nemochonk_text.NemochonkText;
const dsv41_chat = @import("dsv41_chat");
const dsv41 = if (@hasDecl(dsv41_chat, "template")) dsv41_chat.template else dsv41_chat;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const files = @import("hf_text_files.zig");
const readJson = files.readJson;
const readEosJson = files.readEosJson;
const specialsOf = files.specialsOf;

const clear_thinking_env = "TF_GLM_CLEAR_THINKING";

/// ``TF_GLM_CLEAR_THINKING`` (#236): false unless 1, null unless 0 or 1; given always, as TR3's template clears unset.
pub fn glmClearThinking(value: ?[]const u8) ?bool {
    const v = std.mem.trim(u8, value orelse "", " \t\r\n");
    if (v.len == 0 or std.mem.eql(u8, v, "0")) return false;
    return if (std.mem.eql(u8, v, "1")) true else null;
}

/// ``TF_DSV41_SCHEMA_PROMPT``: named on/off forms; unset keeps the published engine's schema inclusion.
pub fn schemaPrompt(value: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_SCHEMA_PROMPT", value, true);
}

/// Shared model/generation EOS plus the tokenizer's declared chat end, the tokens a reply stops on.
pub fn eosIdsFor(a: Allocator, tok: *const tokenizer.Tokenizer, model: std.json.Value, generation: std.json.Value, config: std.json.Value, vocab: usize) ![]const u32 {
    const bound = try tokenizer.eos.vocabulary(model, vocab);
    const ids = try tokenizer.eos.resolve(a, model, generation, bound);
    defer a.free(ids);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, ids);
    if (config == .object) if (config.object.get("eos_token")) |e| {
        const piece = switch (e) {
            .string => |value| value,
            .object => |o| if (o.get("content")) |c| (if (c == .string) c.string else "") else "",
            else => "",
        };
        if (tok.specialTokenId(piece)) |id| try tokenizer.eos.appendId(a, &out, id, bound);
    };
    return out.toOwnedSlice(a);
}

pub const HfText = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    tok: tokenizer.Tokenizer,
    native_kimi: ?*KimiText = null,
    native_nemochonk: ?*NemochonkText = null,
    native_gguf: ?*@import("gguf_text.zig").GgufText = null,
    source: []const u8 = "",
    release_tokenizer_json: ?[]const u8 = null,
    native_deepseek: bool = false,
    native_inkling2: bool = false,
    positional_without_tools: bool = false, // Flash Next's model_type (qwen4_moe is renamed to it): see model_text.Text
    positional_with_tools: bool = false, // the same for a request that offers tools, judged on its own for an override
    schema_prompt: bool = true, // TF_DSV41_SCHEMA_PROMPT: response_format's schema as the encoder's ``## Response Format``
    overridden: bool = false, // the chat template is --chat-template's file
    unread_template: bool = false, // a native DeepSeek checkpoint's own Jinja, which its encoder replaces
    clear_thinking: ?bool = null, // GLM-5.3's, given to its template on every render (``glmClearThinking``)
    muse_schema: bool = false, // Muse Glimmer: its template is given a json ``response_format`` (muse_schema.zig)
    tool_source: []const u8 = "",
    combined_source: []const u8 = "",
    compiled: ?template.Compiled = null,
    tool_compiled: ?template.Compiled = null,
    specials: std.json.Value = .null,
    eos: []const u32 = &.{},
    prefix: []const u32 = &.{}, // the post-processor's tokens before a text (add_special_tokens)
    suffix: []const u32 = &.{},

    /// Loads ``dir``'s tokenizer.json, chat template, special tokens, eos ids; failure reason in `problem` (from `pa`).
    pub fn load(gpa: Allocator, io: std.Io, dir: []const u8, template_override: ?[]const u8, pa: Allocator, problem: *[]const u8) !*HfText {
        const t = try gpa.create(HfText);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .arena = .init(gpa), .tok = undefined };
        errdefer t.arena.deinit();
        const a = t.arena.allocator();
        if (@import("gguf_refusal.zig").isGguf(dir)) return @import("gguf_text.zig").GgufText.loadInto(t, gpa, io, dir, template_override, pa, problem);
        const probe = readJson(io, a, dir, "config.json");
        if (probe == .object) if (probe.object.get("model_type")) |kind| if (kind == .string and
            (std.mem.eql(u8, kind.string, "kimi_k3") or std.mem.eql(u8, kind.string, "kimi_k31")))
        {
            if (template_override != null) {
                problem.* = "Kimi uses the release XTML renderer; --chat-template is unsupported";
                return error.Load;
            }
            t.native_kimi = KimiText.load(gpa, io, dir) catch |err| {
                if (err == error.OutOfMemory) return err;
                problem.* = try std.fmt.allocPrint(pa, "cannot load Kimi tiktoken/XTML assets ({s})", .{@errorName(err)});
                return error.Load;
            };
            return t;
        };
        if (nemochonk_text.present(io, dir)) {
            if (template_override != null) {
                problem.* = "NemoChonk uses the native Mistral Tekken v15 renderer; --chat-template is unsupported";
                return error.Load;
            }
            t.native_nemochonk = NemochonkText.load(gpa, io, dir) catch |err| {
                if (err == error.OutOfMemory) return err;
                problem.* = try std.fmt.allocPrint(pa, "cannot load Mistral Tekken v15 assets ({s})", .{@errorName(err)});
                return error.Load;
            };
            return t;
        }
        const opened = try files.openTextTokenizer(io, a, gpa, try @import("zonos_request").release.tokenizerAt(a, io, dir), dir, probe, pa, problem);
        t.tok = opened.tok;
        t.release_tokenizer_json = if (opened.release) |b| b.json else null;
        errdefer t.tok.deinit();
        // each request renders its chat up to three times, and a chat's earlier messages come back every turn
        t.tok.memo = try tokenizer.Memo.create(std.heap.smp_allocator, 64 << 20);
        const config = readJson(io, a, dir, "tokenizer_config.json");
        // a Clef checkpoint's tokenizer splits words with the regex this field publishes, not tokenizer.json's
        const clef = if (std.fs.path.join(a, &.{ dir, "joint_head_config.json" })) |head| if (std.Io.Dir.cwd().access(io, head, .{})) |_| true else |_| false else |_| false;
        if (clef and config == .object) if (config.object.get("pretokenize_regex")) |re| {
            if (re != .string or re.string.len == 0) {
                problem.* = "tokenizer_config.json pretokenize_regex is not a non-empty string";
                return error.Load;
            }
            t.tok.overrideSplit(re.string) catch |e| {
                problem.* = try std.fmt.allocPrint(pa, "tokenizer_config.json pretokenize_regex cannot replace the Split pattern ({s})", .{@errorName(e)});
                return error.Load;
            };
        };
        const model_config = readEosJson(io, a, dir, "config.json", 64 << 20) catch |e| {
            problem.* = try std.fmt.allocPrint(pa, "cannot read config.json EOS ({s})", .{@errorName(e)});
            return error.Load;
        };
        const generation = readEosJson(io, a, dir, "generation_config.json", 1 << 20) catch |e| {
            problem.* = try std.fmt.allocPrint(pa, "cannot read generation_config.json EOS ({s})", .{@errorName(e)});
            return error.Load;
        };
        if (model_config == .object) if (model_config.object.get("model_type")) |kind| {
            // Inkling 2's model types (families/inkling2/config.zig): an override keeps the model's reply blocks
            t.native_inkling2 = kind == .string and
                (std.mem.eql(u8, kind.string, "inkling2") or std.mem.eql(u8, kind.string, "inkling2_loop") or std.mem.eql(u8, kind.string, "inkling2_loop_text"));
            const canonical = if (kind == .string) @import("checkpoint_config").canonicalModelType(kind.string) else "";
            t.positional_without_tools = std.mem.eql(u8, canonical, "qwen4_exp");
            t.positional_with_tools = t.positional_without_tools;
            t.muse_schema = kind == .string and @import("muse_schema.zig").named(kind.string);
            t.native_deepseek = template_override == null and kind == .string and
                (std.mem.eql(u8, kind.string, "deepseek_v4") or std.mem.eql(u8, kind.string, "deepseek_v41"));
            const is_glm_loop = kind == .string and (std.mem.eql(u8, kind.string, "glm_loop") or std.mem.eql(u8, kind.string, "glm_loop_text"));
            const glm = kind == .string and (std.mem.eql(u8, kind.string, "glm5_next") or std.mem.eql(u8, kind.string, "glm_moe_dsa") or is_glm_loop);
            if (glm) {
                // Flash and GLM-5.4 keep vocabulary in text_config; full GLM-5.3 reads only the root
                const nested = if (std.mem.eql(u8, kind.string, "glm5_next") or std.mem.eql(u8, kind.string, "glm_loop")) model_config.object.get("text_config") else null;
                const target = nested orelse model_config;
                if (target == .object) if (target.object.get("vocab_size")) |size| if (size == .integer and size.integer > 0) {
                    const vocab: usize = @intCast(size.integer);
                    // padded embeddings are normal (Flash: 154856 tokens, 154880 rows); refuse only ids past them
                    if (t.tok.id_to_token.tokens.items.len > vocab) {
                        problem.* = try std.fmt.allocPrint(pa, "GLM tokenizer has more tokens than the model vocabulary: tokenizer {d}, model {d}", .{ t.tok.id_to_token.tokens.items.len, vocab });
                        return error.Load;
                    }
                };
                if (std.mem.eql(u8, kind.string, "glm5_next") or is_glm_loop) {
                    const value = if (std.c.getenv(clear_thinking_env)) |v| std.mem.span(v) else null;
                    t.clear_thinking = glmClearThinking(value) orelse {
                        problem.* = try std.fmt.allocPrint(pa, "{s}={s}: expected 0 or 1", .{ clear_thinking_env, value.? });
                        return error.Load;
                    };
                }
            }
        };
        if (template_override) |path| {
            t.source = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch |e| {
                problem.* = try std.fmt.allocPrint(pa, "cannot read chat template override ({s})", .{@errorName(e)});
                return error.Load;
            };
            t.overridden = true;
        } else try t.readTemplates(io, a, dir, config);
        if (template_override == null and t.source.len == 0) if (opened.release) |b| {
            t.source = b.jinja;
        };
        if (template_override == null) t.source = @import("hf_text_parse.zig").builtIn(model_config, t.source) orelse t.source;
        // DeepSeek-V4.x releases ship encoding.py, not Jinja: a checkpoint's Jinja is a third party's (--chat-template)
        if (t.native_deepseek) {
            t.unread_template = t.source.len > 0 or t.tool_source.len > 0;
            t.source = "";
            t.tool_source = "";
            t.schema_prompt = try schemaPrompt(@import("sys").environment.rawText("TF_DSV41_SCHEMA_PROMPT"));
        }
        const main_source = partsFn(t)[0];
        t.combined_source = if (t.tool_source.len > 0) try std.mem.concat(a, u8, &.{ main_source, " ", t.tool_source }) else main_source;
        t.specials = try specialsOf(a, config);
        t.eos = t.eosIds(a, model_config, generation, config, t.tok.id_to_token.tokens.items.len) catch |e| {
            if (e == error.OutOfMemory) return e;
            problem.* = try std.fmt.allocPrint(pa, "invalid checkpoint EOS ({s})", .{@errorName(e)});
            return error.Load;
        };
        t.readPostProcessor(io, a, dir) catch |e| {
            if (e == error.OutOfMemory) return e;
            problem.* = "tokenizer.json post_processor names a token id the tokenizer lacks, or nests Sequence processors too deep";
            return error.Load;
        };
        if (t.source.len > 0) {
            var diag: template.Diag = .{};
            defer if (diag.msg.len > 0) gpa.free(diag.msg);
            t.compiled = template.compile(gpa, t.source, &diag) catch |e| {
                problem.* = try std.fmt.allocPrint(pa, "the chat template does not compile: {s} ({s})", .{ diag.msg, @errorName(e) });
                return error.Load;
            };
        }
        if (t.tool_source.len > 0) t.tool_compiled = template.compile(gpa, t.tool_source, null) catch null;
        // an override rendering each result by its call ID keeps the client's order, per mode (tool_result_order.zig)
        if (t.overridden and t.positional_without_tools) {
            const modes = try @import("tool_result_order.zig").modes(gpa, t.text());
            t.positional_without_tools = modes.without_tools;
            t.positional_with_tools = modes.with_tools;
        }
        return t;
    }

    pub fn deinit(t: *HfText) void {
        if (t.compiled) |*c| c.deinit();
        if (t.tool_compiled) |*c| c.deinit();
        if (t.native_gguf) |gg| gg.deinit() else if (t.native_kimi) |kimi| kimi.deinit() else if (t.native_nemochonk) |nc| nc.deinit() else t.tok.deinit();
        t.arena.deinit();
        t.gpa.destroy(t);
    }

    /// chat_template.jinja, else chat_template.json, else tokenizer_config.json's (named: "default", and "tool_use").
    fn readTemplates(t: *HfText, io: std.Io, a: Allocator, dir: []const u8, config: std.json.Value) !void {
        const found = files.templates(io, a, dir, config);
        t.source = found.source;
        t.tool_source = found.tool_source;
    }

    /// Shared model/generation EOS, plus the tokenizer's chat end when declared.
    fn eosIds(t: *HfText, a: Allocator, model: std.json.Value, generation: std.json.Value, config: std.json.Value, vocab: usize) ![]const u32 {
        return eosIdsFor(a, &t.tok, model, generation, config, vocab);
    }

    /// The tokens ``add_special_tokens`` adds, each an id this tokenizer has (hf_post_processor.zig).
    fn readPostProcessor(t: *HfText, io: std.Io, a: Allocator, dir: []const u8) !void {
        const around = try files.postProcessor(io, t.gpa, a, dir, t.tok.id_to_token.tokens.items.len);
        t.prefix = around.prefix.items;
        t.suffix = around.suffix.items;
    }

    pub fn text(t: *HfText) model_text.Text {
        if (t.native_gguf) |gg| return gg.text();
        if (t.native_kimi) |kimi| return kimi.text();
        if (t.native_nemochonk) |nc| return nc.text();
        return .{ .exact_token_bytes = if (t.tok.decoder) |*d| d.tokenLocal() else false, .native_deepseek = t.native_deepseek and t.compiled == null, .native_inkling2 = t.native_inkling2 and (t.compiled != null or t.tool_compiled != null), .positional_without_tools = t.positional_without_tools, .positional_with_tools = t.positional_with_tools, .hy4_no_think = @import("hf_hy4.zig").supportsNoThink(&t.tok, t.source), .native_ernie = @import("hf_marks.zig").ernieActive(&t.tok), .raw = @import("fast_sse/source.zig").Source.hf(&t.tok), .deferred_native = @import("deferred_tools.zig").native(if (t.tool_source.len > 0) t.tool_source else t.source), .ctx = t, .vtable = &.{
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
        } };
    }

    pub fn identity(t: *const HfText, a: Allocator) Allocator.Error![32]u8 {
        return if (t.native_gguf) |gg| gg.identity(a) else if (t.native_kimi) |kimi| kimi.identity() else if (t.native_nemochonk) |nc| nc.identity() else tokenizer.identity(&t.tok, a);
    }

    fn specialFn(ctx: *anyopaque, id: u32) bool {
        const t = self(ctx);
        const piece = t.tok.id_to_token.get(id) orelse return false;
        return t.tok.specials.contains(piece);
    }

    fn addedFn(ctx: *anyopaque, id: u32) bool {
        return self(ctx).tok.isAdded(id);
    }

    fn self(ctx: *anyopaque) *HfText {
        return @ptrCast(@alignCast(ctx));
    }

    fn encodeFn(ctx: *anyopaque, a: Allocator, s: []const u8, add_special: bool) model_text.Error![]u32 {
        const t = self(ctx);
        const ids = t.tok.encode(a, @import("hf_marks.zig").spelled(&t.tok, s)) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.Template;
        if (!add_special or (t.prefix.len == 0 and t.suffix.len == 0)) return ids;
        return std.mem.concat(a, u32, &.{ t.prefix, ids, t.suffix });
    }

    fn encodePlainFn(ctx: *anyopaque, a: Allocator, s: []const u8) model_text.Error![]u32 {
        return self(ctx).tok.encodePlain(a, s) catch |e| if (e == error.OutOfMemory) error.OutOfMemory else error.Template;
    }

    fn encodeMaskedFn(ctx: *anyopaque, a: Allocator, s: []const u8, spans: []const model_text.Span, problem: *[]const u8) model_text.Error![]u32 {
        return self(ctx).tok.encodeMasked(a, s, spans) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = switch (err) {
                error.UnsafeNormalizedAddedTokenMask => "normalized added tokens cannot be matched safely through this normalizer with request text",
                error.UnsafeAddedTokenMask => "request text tokenizes to an added-token id in this tokenizer; the prompt cannot be encoded safely",
                error.RegexBudget => "the tokenizer's split pattern needs more work on this prompt than a prompt of its length is allowed",
                else => "the tokenizer cannot encode this prompt with request byte provenance",
            };
            return error.Template;
        };
    }

    fn encodeSuffixFn(ctx: *anyopaque, a: Allocator, s: []const u8, spans: []const model_text.Span, cut: usize, prefix_ids: []const u32, problem: *[]const u8) model_text.Error!?[]u32 {
        const t = self(ctx);
        if (@import("hf_marks.zig").ernieActive(&t.tok) or @import("hf_hy4.zig").active(&t.tok)) return null;
        return tokenizer.split_barrier.encodeMaskedSuffix(&t.tok, a, s, spans, cut, prefix_ids) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = "the tokenizer cannot encode this prompt suffix with request byte provenance";
            return error.Template;
        };
    }

    fn canSplitFn(ctx: *anyopaque, s: []const u8, spans: []const model_text.Span, cut: usize, last_prefix_id: u32) bool {
        const t = self(ctx);
        if (@import("hf_marks.zig").ernieActive(&t.tok) or @import("hf_hy4.zig").active(&t.tok)) return false;
        return tokenizer.split_barrier.canSplitMasked(&t.tok, s, spans, cut, last_prefix_id);
    }

    fn decodeFn(ctx: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        return @import("hf_marks.zig").mapped(&self(ctx).tok, a, self(ctx).tok.decode(a, ids, false) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else a.dupe(u8, "\u{fffd}"));
    }

    fn tokenIdFn(ctx: *anyopaque, piece: []const u8) ?u32 {
        return self(ctx).tok.specialTokenId(@import("hf_marks.zig").spelled(&self(ctx).tok, piece));
    }

    fn tokenStringFn(ctx: *anyopaque, a: Allocator, id: u32) Allocator.Error![]u8 {
        const piece = self(ctx).tok.id_to_token.get(id) orelse return a.dupe(u8, "");
        return a.dupe(u8, piece);
    }

    fn tokenBytesFn(ctx: *anyopaque, a: Allocator, id: u32) Allocator.Error!?[]u8 {
        return self(ctx).tok.tokenBytes(a, id) catch |e| if (e == error.OutOfMemory) error.OutOfMemory else null;
    }
    fn tokenPieceFn(ctx: *anyopaque, id: u32) ?[]const u8 {
        return self(ctx).tok.id_to_token.get(id);
    }

    fn vocabFn(ctx: *anyopaque) u32 {
        return @intCast(self(ctx).tok.id_to_token.tokens.items.len);
    }

    fn eosFn(ctx: *anyopaque) []const u32 {
        return self(ctx).eos;
    }

    fn sourceFn(ctx: *anyopaque) []const u8 {
        return self(ctx).combined_source;
    }
    /// Every template a render may choose, default then tool_use, as held: nothing allocated.
    fn partsFn(ctx: *anyopaque) [2][]const u8 {
        const t = self(ctx);
        return .{ if (t.native_deepseek and t.compiled == null) "enable_thinking thinking_mode reasoning_effort [\"none\", \"minimal\", \"low\", \"medium\", \"high\", \"xhigh\", \"max\"] " ++ dsv41.BOS ++ dsv41.USER ++ dsv41.ASSISTANT ++ dsv41.CALLS_OPEN else t.source, t.tool_source };
    }

    /// What renders chat, for the start-up line: an operator sees when a checkpoint's own Jinja goes unused.
    pub fn renderer(t: *const HfText) []const u8 {
        if (t.native_gguf) |gg| return gg.renderer();
        if (t.native_nemochonk != null) return "native Mistral Tekken v15";
        if (t.native_kimi != null) return "native Kimi XTML";
        if (t.native_deepseek) return if (t.unread_template) "the DeepSeek-V4.x encoder (encoding.py); the checkpoint's own chat template is not used, --chat-template FILE uses it" else "the DeepSeek-V4.x encoder (encoding.py)";
        if (t.overridden) return "the --chat-template file";
        if (t.release_tokenizer_json != null) return "the Qwen4 Ultra release assets or checkpoint override";
        return if (t.source.len > 0 or t.tool_source.len > 0) "the checkpoint's" else "none: chat requests are refused, completion prompts are served";
    }

    fn renderDeepseek(t: *HfText, a: Allocator, messages: Value, options: model_text.RenderOptions, problem: *[]const u8) model_text.Error!model_text.Rendered {
        var opts: dsv41.Options = .{ .thinking = options.enable_thinking, .add_generation_prompt = options.add_generation_prompt };
        if (options.images) opts.image = .{ .text = imageMarker }; // the image token, expanded by images.zig
        opts.video_as_images = options.video_as_images;
        if (t.schema_prompt and options.response_format != null) opts.response_format = try @import("deepseek_schema.zig").schemaFor(a, options.response_format.?);
        if (options.tools) |tools| {
            if (tools != .array) {
                problem.* = "tools must be a list";
                return error.Template;
            }
            opts.tools = tools.array;
        }
        if (options.reasoning_effort) |effort| {
            const budget = dsv41.effortOf(effort) orelse {
                problem.* = "reasoning_effort must be 1-100 or low / medium / high / max";
                return error.Template;
            };
            opts.thinking = options.enable_thinking and budget != null;
            opts.budget = budget orelse dsv41.default_budget;
        }
        var diag: dsv41.Problem = .{};
        const out = dsv41.renderProvenance(a, messages, opts, &diag) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            problem.* = diag.message;
            return error.Template;
        };
        return .{ .text = out.text, .spans = out.spans };
    }

    fn imageMarker(_: ?*anyopaque, _: Value) []const u8 {
        return dsv41.IMAGE;
    }

    fn renderFn(ctx: *anyopaque, a: Allocator, messages: Value, options: model_text.RenderOptions, problem: *[]const u8) model_text.Error!model_text.Rendered {
        const t = self(ctx);
        const compiled = if (options.tools != null and t.tool_compiled != null) &t.tool_compiled.? else if (t.compiled) |*c| c else {
            if (t.native_deepseek) return t.renderDeepseek(a, messages, options, problem);
            problem.* = "this checkpoint has no chat template: send a completion prompt instead";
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
        if (t.clear_thinking) |clear| try context.put(a, "clear_thinking", .{ .bool = options.clear_thinking orelse clear });
        if (options.hidden_tools) |names| try context.put(a, "hidden_tools", try toStd(a, names));
        try @import("muse_schema.zig").put(a, &context, t.muse_schema, options.response_format);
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

test "model EOS does not hide a different tokenizer chat end" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var t: HfText = undefined;
    t.tok.vocab = std.StringHashMap(u32).init(a);
    try t.tok.vocab.put("<|im_end|>", 248046);
    const model = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"text_config\":{\"eos_token_id\":248044}}", .{});
    const config = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"eos_token\":\"<|im_end|>\"}", .{});
    try std.testing.expectEqualSlices(u32, &.{ 248044, 248046 }, try t.eosIds(a, model, .null, config, 248047));
    const same = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"eos_token_id\":[248046]}", .{});
    try std.testing.expectEqualSlices(u32, &.{248046}, try t.eosIds(a, same, .null, config, 248047));
    const added = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"eos_token\":{\"content\":\"<|im_end|>\"}}", .{});
    try std.testing.expectEqualSlices(u32, &.{ 248044, 248046 }, try t.eosIds(a, model, .null, added, 248047));
    try std.testing.expectEqualSlices(u32, &.{248046}, try t.eosIds(a, .null, .null, config, 248047));
}

/// Our JSON value as std.json's, ints exact (past i64 as number strings) and keys in order.
pub fn toStd(a: Allocator, v: Value) Allocator.Error!std.json.Value {
    return switch (v) {
        .null => .null,
        .bool => |b| .{ .bool = b },
        .int => |s| if (std.fmt.parseInt(i64, s, 10)) |i| .{ .integer = i } else |_| .{ .number_string = s },
        .float => |f| .{ .float = f },
        .string => |s| .{ .string = s },
        .array => |items| blk: {
            var list: std.json.Array = .init(a);
            try list.ensureTotalCapacity(items.len);
            for (items) |item| list.appendAssumeCapacity(try toStd(a, item));
            break :blk .{ .array = list };
        },
        .object => |o| blk: {
            var map: std.json.ObjectMap = .empty;
            try map.ensureTotalCapacity(a, o.count());
            for (o.keys(), o.values()) |k, item| map.putAssumeCapacity(k, try toStd(a, item));
            break :blk .{ .object = map };
        },
    };
}

test "explicit template overrides checkpoint templates including tool prompts and fails closed" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data =
        \\{"chat_template":{"default":"default{{ messages[0].content }}","tool_use":"tools{{ messages[0].content }}"}}
    });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const path = try std.fmt.allocPrint(a, "{s}/override.jinja", .{dir});
    var problem: []const u8 = "";
    const messages = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"H\"}]")).ok;
    const named = try HfText.load(gpa, io, dir, null, a, &problem);
    defer named.deinit();
    try std.testing.expectEqualStrings("defaultH", (try named.text().render(a, messages, .{}, &problem)).text);
    try std.testing.expectEqualStrings("toolsH", (try named.text().render(a, messages, .{ .tools = .{ .array = &.{} } }, &problem)).text);
    try tmp.dir.writeFile(io, .{ .sub_path = "override.jinja", .data = "override{{ messages[0].content }}" });
    const tool_override = try HfText.load(gpa, io, dir, path, a, &problem);
    defer tool_override.deinit();
    try std.testing.expectEqualStrings("overrideH", (try tool_override.text().render(a, messages, .{ .tools = .{ .array = &.{} } }, &problem)).text);
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "sidecar{{ messages[0].content }}" });
    const sidecar = try HfText.load(gpa, io, dir, null, a, &problem);
    defer sidecar.deinit();
    try std.testing.expectEqualStrings("sidecarH", (try sidecar.text().render(a, messages, .{}, &problem)).text);
    const overridden = try HfText.load(gpa, io, dir, path, a, &problem);
    defer overridden.deinit();
    for ([_]model_text.RenderOptions{ .{}, .{ .tools = .{ .array = &.{} } } }) |options|
        try std.testing.expectEqualStrings("overrideH", (try overridden.text().render(a, messages, options, &problem)).text);
    const missing = try std.fmt.allocPrint(a, "{s}/missing.jinja", .{dir});
    try std.testing.expectError(error.Load, HfText.load(gpa, io, dir, missing, a, &problem));
    try tmp.dir.writeFile(io, .{ .sub_path = "override.jinja", .data = "{% unknown %}" });
    try std.testing.expectError(error.Load, HfText.load(gpa, io, dir, path, a, &problem));
    try tmp.dir.writeFile(io, .{ .sub_path = "override.jinja", .data = "" });
    const empty = try HfText.load(gpa, io, dir, path, a, &problem);
    defer empty.deinit();
    try std.testing.expectError(error.Template, empty.text().render(a, messages, .{}, &problem));
}

test "GLM-5.3 gives its template clear_thinking: earlier reasoning kept unless TF_GLM_CLEAR_THINKING=1" {
    try std.testing.expectEqual(@as(?bool, false), glmClearThinking(null));
    try std.testing.expectEqual(@as(?bool, false), glmClearThinking(" "));
    try std.testing.expectEqual(@as(?bool, false), glmClearThinking("0"));
    try std.testing.expectEqual(@as(?bool, true), glmClearThinking("1\n"));
    for ([_][]const u8{ "true", "2", "yes" }) |bad| try std.testing.expectEqual(@as(?bool, null), glmClearThinking(bad));
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    // the template's first revision (the TR3 checkpoint's): reasoning kept only when clear_thinking is false
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data =
        \\{%- for m in messages -%}{%- if (clear_thinking is defined and not clear_thinking) and m.reasoning_content is defined -%}[{{ m.reasoning_content }}]{%- endif -%}{{ m.content }}{%- endfor -%}
    });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var problem: []const u8 = "";
    const messages = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"u\"},{\"role\":\"assistant\",\"content\":\"a\",\"reasoning_content\":\"r\"},{\"role\":\"user\",\"content\":\"v\"}]")).ok;
    const other = try HfText.load(gpa, io, dir, null, a, &problem); // no config.json: not GLM, nothing given
    defer other.deinit();
    try std.testing.expectEqual(@as(?bool, null), other.clear_thinking);
    try std.testing.expectEqualStrings("uav", (try other.text().render(a, messages, .{}, &problem)).text);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    const glm = try HfText.load(gpa, io, dir, null, a, &problem);
    defer glm.deinit();
    if (std.c.getenv(clear_thinking_env) == null) try std.testing.expectEqual(@as(?bool, false), glm.clear_thinking);
    glm.clear_thinking = false;
    try std.testing.expectEqualStrings("u[r]av", (try glm.text().render(a, messages, .{}, &problem)).text);
    glm.clear_thinking = true;
    try std.testing.expectEqualStrings("uav", (try glm.text().render(a, messages, .{}, &problem)).text);
    // a request's clear_thinking wins either way; other families never hear it
    try std.testing.expectEqualStrings("u[r]av", (try glm.text().render(a, messages, .{ .clear_thinking = false }, &problem)).text);
    glm.clear_thinking = false;
    try std.testing.expectEqualStrings("uav", (try glm.text().render(a, messages, .{ .clear_thinking = true }, &problem)).text);
    try std.testing.expectEqualStrings("uav", (try other.text().render(a, messages, .{ .clear_thinking = false }, &problem)).text);
}

test "chat_template_kwargs.clear_thinking: a bool, null as unset, anything else refused" {
    const fields = @import("fields.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: @import("errors.zig").Cx = .{ .a = a };
    const cases = [_]struct { body: []const u8, want: ?bool }{
        .{ .body = "{}", .want = null },
        .{ .body = "{\"chat_template_kwargs\":{\"clear_thinking\":null}}", .want = null },
        .{ .body = "{\"chat_template_kwargs\":{\"clear_thinking\":true}}", .want = true },
        .{ .body = "{\"chat_template_kwargs\":{\"clear_thinking\":false,\"enable_thinking\":true}}", .want = false },
    };
    for (cases) |c| try std.testing.expectEqual(c.want, (try fields.thinkingFields(&cx, (try json.parse(a, c.body)).ok, &.{})).clear);
    for ([_][]const u8{ "1", "\"true\"", "{}" }) |bad| {
        const body = try std.fmt.allocPrint(a, "{{\"chat_template_kwargs\":{{\"clear_thinking\":{s}}}}}", .{bad});
        try std.testing.expectError(error.Refused, fields.thinkingFields(&cx, (try json.parse(a, body)).ok, &.{}));
        try std.testing.expectEqualStrings("chat_template_kwargs.clear_thinking must be true or false", cx.message);
    }
}

test {
    _ = @import("hf_glm_vocab_test.zig");
    _ = @import("hf_hidden_tools_test.zig");
    _ = @import("hf_eos_test.zig");
    _ = @import("hf_text_regex_test.zig");
    _ = @import("hf_post_processor_test.zig");
    _ = @import("dory_chat_test.zig");
    _ = @import("deepseek_chat_test.zig");
    _ = nemochonk_text;
}
