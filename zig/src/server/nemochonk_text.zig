//! Native Mistral 5 (NemoChonk) Tekken v15 tokenizer & chat/reasoning renderer behind `model_text.Text`.
const std = @import("std");
const json = @import("json");
const tokenizer = @import("tokenizer");
const mt = @import("model_text.zig");

const A = std.mem.Allocator;
const Tekken = tokenizer.tekken.Tekken;

const Segment = struct {
    text: []const u8,
    allow_special: bool,
    request: bool,
};

pub fn present(io: std.Io, dir: []const u8) bool {
    var buf: [4096]u8 = undefined;
    const p_params = std.fmt.bufPrint(&buf, "{s}/params.json", .{dir}) catch return false;
    const raw = std.Io.Dir.cwd().readFileAlloc(io, p_params, std.heap.page_allocator, .limited(2 * 1024 * 1024)) catch return false;
    defer std.heap.page_allocator.free(raw);
    if (std.mem.indexOf(u8, raw, "\"hybrid_layer_pattern\"") == null) return false;
    if (std.mem.indexOf(u8, raw, "\"gdp\"") == null) return false;
    const p_tek = std.fmt.bufPrint(&buf, "{s}/tekken.json", .{dir}) catch return false;
    std.Io.Dir.cwd().access(io, p_tek, .{}) catch return false;
    return true;
}

pub const NemochonkText = struct {
    gpa: A,
    tok: Tekken,
    eos: [1]u32 = .{2}, // </s>

    pub fn load(gpa: A, io: std.Io, dir: []const u8) !*NemochonkText {
        const path = try std.fs.path.join(gpa, &.{ dir, "tekken.json" });
        defer gpa.free(path);
        const t = try gpa.create(NemochonkText);
        errdefer gpa.destroy(t);
        t.* = .{
            .gpa = gpa,
            .tok = try Tekken.load(gpa, io, path),
        };
        return t;
    }

    pub fn deinit(t: *NemochonkText) void {
        t.tok.deinit();
        t.gpa.destroy(t);
    }

    pub fn identity(t: *const NemochonkText) [32]u8 {
        return t.tok.identity();
    }

    pub fn text(t: *NemochonkText) mt.Text {
        return .{ .ctx = t, .vtable = &.{
            .format = .template,
            .encode = encode,
            .encode_plain = plain,
            .encode_masked = masked,
            .decode = decode,
            .token_id = tokenId,
            .token_string = tokenString,
            .token_bytes = tokenBytes,
            .vocab_size = vocab,
            .eos_ids = eosIds,
            .render = render,
            .template_source = source,
            .special = special,
            .added = added,
            .grammar_tokenizer_json = grammarTokenizerJson,
        } };
    }

    fn self(ctx: *anyopaque) *NemochonkText {
        return @ptrCast(@alignCast(ctx));
    }

    fn encoded(ctx: *anyopaque, a: A, s: []const u8, allow: bool) mt.Error![]u32 {
        return self(ctx).tok.encodeAlloc(a, s, allow) catch error.OutOfMemory;
    }

    fn encode(ctx: *anyopaque, a: A, s: []const u8, add_special: bool) mt.Error![]u32 {
        const body = try encoded(ctx, a, s, true);
        if (!add_special) return body;
        if (body.len > 0 and body[0] == 1) return body;
        defer a.free(body);
        const out = try a.alloc(u32, body.len + 1);
        out[0] = 1; // <s>
        @memcpy(out[1..], body);
        return out;
    }

    fn plain(ctx: *anyopaque, a: A, s: []const u8) mt.Error![]u32 {
        return encoded(ctx, a, s, false);
    }

    fn masked(ctx: *anyopaque, a: A, s: []const u8, spans: []const mt.Span, problem: *[]const u8) mt.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var pos: usize = 0;
        for (spans) |span| {
            if (span[0] < pos or span[1] <= span[0] or span[1] > s.len) {
                problem.* = "invalid NemoChonk request byte provenance";
                return error.Template;
            }
            if (span[0] > pos) {
                const ctrl = try encoded(ctx, a, s[pos..span[0]], true);
                defer a.free(ctrl);
                try out.appendSlice(a, ctrl);
            }
            const data = try encoded(ctx, a, s[span[0]..span[1]], false);
            defer a.free(data);
            try out.appendSlice(a, data);
            pos = span[1];
        }
        if (pos < s.len) {
            const rest = try encoded(ctx, a, s[pos..], true);
            defer a.free(rest);
            try out.appendSlice(a, rest);
        }
        return out.toOwnedSlice(a);
    }

    fn decode(ctx: *anyopaque, a: A, ids: []const u32) A.Error![]u8 {
        const tok = &self(ctx).tok;
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        for (ids) |id| {
            if (tok.tokenBytes(id)) |bytes| {
                try raw.appendSlice(a, bytes);
            } else if (id < tok.num_special) {
                const s = tok.specials[id].str;
                if (std.mem.eql(u8, s, "[TOOL_CALLS]") or std.mem.eql(u8, s, "[ARGS]") or std.mem.eql(u8, s, "[CALL_ID]")) {
                    try raw.appendSlice(a, s);
                }
            }
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try tokenizer.unicode.appendLossy(&out, a, raw.items);
        return out.toOwnedSlice(a);
    }

    fn tokenId(ctx: *anyopaque, piece: []const u8) ?u32 {
        return self(ctx).tok.tokenId(piece);
    }

    fn tokenString(ctx: *anyopaque, a: A, id: u32) A.Error![]u8 {
        return self(ctx).tok.tokenString(a, id);
    }

    fn tokenBytes(ctx: *anyopaque, a: A, id: u32) A.Error!?[]u8 {
        return if (self(ctx).tok.tokenBytes(id)) |b| try a.dupe(u8, b) else null;
    }

    fn vocab(ctx: *anyopaque) u32 {
        return self(ctx).tok.vocab_size;
    }

    fn eosIds(ctx: *anyopaque) []const u32 {
        return &self(ctx).eos;
    }

    fn added(ctx: *anyopaque, id: u32) bool {
        return self(ctx).tok.isAdded(id);
    }

    fn special(ctx: *anyopaque, id: u32) bool {
        return self(ctx).tok.isSpecial(id);
    }

    fn byteToUnicode(b: u8) u21 {
        if ((b >= 33 and b <= 126) or (b >= 161 and b <= 172) or b >= 174) return b;
        if (b <= 32) return 256 + @as(u21, b);
        if (b <= 160) return 289 + @as(u21, b - 127);
        return 323; // 0xAD
    }

    fn appendByteLevelJson(a: A, out: *std.ArrayList(u8), raw: []const u8) A.Error!void {
        var u8buf: [4]u8 = undefined;
        for (raw) |b| {
            const cp = byteToUnicode(b);
            if (cp == '"') {
                try out.appendSlice(a, "\\\"");
            } else if (cp == '\\') {
                try out.appendSlice(a, "\\\\");
            } else {
                const n = std.unicode.utf8Encode(cp, &u8buf) catch unreachable;
                try out.appendSlice(a, u8buf[0..n]);
            }
        }
    }

    /// Synthesizes a ByteLevel HF tokenizer.json for xgrammar, keeping </s>, [TOOL_CALLS], and [ARGS].
    fn grammarTokenizerJson(ctx: *anyopaque, a: A) A.Error![]u8 {
        const t = self(ctx);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.ensureTotalCapacity(a, @as(usize, t.tok.vocab_size) * 40 + 128);
        try out.appendSlice(a, "{\"version\":\"1.0\",\"model\":{\"vocab\":{}},\"added_tokens\":[");
        var first = true;
        var num_buf: [16]u8 = undefined;
        for (0..t.tok.num_special) |i| {
            const id: u32 = @intCast(i);
            const s = t.tok.specials[i].str;
            const keep = (id == t.eos[0]) or std.mem.eql(u8, s, "[TOOL_CALLS]") or std.mem.eql(u8, s, "[ARGS]");
            if (!keep) continue;
            if (!first) try out.append(a, ',');
            first = false;
            try out.appendSlice(a, "{\"id\":");
            try out.appendSlice(a, std.fmt.bufPrint(&num_buf, "{d}", .{id}) catch unreachable);
            try out.appendSlice(a, ",\"content\":\"");
            try appendByteLevelJson(a, &out, s);
            try out.appendSlice(a, "\"}");
        }
        var id: u32 = @intCast(t.tok.num_special);
        while (id < t.tok.vocab_size) : (id += 1) {
            const raw = t.tok.tokenBytes(id) orelse continue;
            if (!first) try out.append(a, ',');
            first = false;
            try out.appendSlice(a, "{\"id\":");
            try out.appendSlice(a, std.fmt.bufPrint(&num_buf, "{d}", .{id}) catch unreachable);
            try out.appendSlice(a, ",\"content\":\"");
            try appendByteLevelJson(a, &out, raw);
            try out.appendSlice(a, "\"}");
        }
        try out.appendSlice(a, "],\"decoder\":{\"type\":\"ByteLevel\"}}");
        return out.toOwnedSlice(a);
    }

    fn source(_: *anyopaque) []const u8 {
        return "enable_thinking reasoning_effort [\"low\",\"high\",\"max\"] native Mistral Tekken v15";
    }

    fn appendSeg(list: *std.ArrayList(Segment), a: A, s: []const u8, allow_special: bool, req: bool) A.Error!void {
        if (s.len == 0) return;
        try list.append(a, .{ .text = s, .allow_special = allow_special, .request = req });
    }

    fn contentText(a: A, val: ?json.Value) A.Error![]const u8 {
        const v = val orelse return "";
        switch (v) {
            .string => |s| return s,
            .array => |arr| {
                var out: std.ArrayList(u8) = .empty;
                for (arr) |part| {
                    if (part == .object) {
                        if (part.object.get("text")) |tv| if (tv == .string) {
                            try out.appendSlice(a, tv.string);
                        };
                    } else if (part == .string) {
                        try out.appendSlice(a, part.string);
                    }
                }
                return out.toOwnedSlice(a);
            },
            else => return "",
        }
    }

    fn appendContent(segs: *std.ArrayList(Segment), a: A, val: ?json.Value, allow_images: bool, problem: *[]const u8) mt.Error!void {
        const v = val orelse return;
        switch (v) {
            .null => return,
            .string => |s| try appendSeg(segs, a, s, false, true),
            .array => |arr| {
                // Match Mistral v15 template: move a lone trailing image before text.
                var img_idx: ?usize = null;
                var reorder_single_img = allow_images;
                var has_text = false;
                if (allow_images) {
                    for (arr, 0..) |part, idx| {
                        if (part != .object) {
                            if (part == .string and part.string.len > 0) {
                                if (img_idx != null) reorder_single_img = false else has_text = true;
                            } else {
                                reorder_single_img = false;
                            }
                            continue;
                        }
                        const ptype = if (part.object.get("type")) |pv| (if (pv == .string) pv.string else "") else "";
                        if (std.mem.eql(u8, ptype, "text")) {
                            if (part.object.get("text")) |tv| if (tv == .string and tv.string.len > 0) {
                                if (img_idx != null) reorder_single_img = false else has_text = true;
                            };
                        } else if ((std.mem.eql(u8, ptype, "image") or std.mem.eql(u8, ptype, "image_url")) and img_idx == null) {
                            img_idx = idx;
                        } else {
                            reorder_single_img = false;
                        }
                    }
                    if (img_idx == null or !has_text) reorder_single_img = false;
                }
                if (reorder_single_img) try appendSeg(segs, a, "[IMG]", true, false);
                for (arr, 0..) |part, idx| {
                    if (reorder_single_img and idx == img_idx.?) continue;
                    if (part == .object) {
                        const ptype = if (part.object.get("type")) |pv| (if (pv == .string) pv.string else "") else "";
                        if (std.mem.eql(u8, ptype, "image") or std.mem.eql(u8, ptype, "image_url")) {
                            if (!allow_images) {
                                problem.* = "NemoChonk: image input requires serving with --vision";
                                return error.Template;
                            }
                            try appendSeg(segs, a, "[IMG]", true, false);
                            continue;
                        }
                        if (part.object.get("text")) |tv| if (tv == .string) {
                            try appendSeg(segs, a, tv.string, false, true);
                        };
                    } else if (part == .string) {
                        try appendSeg(segs, a, part.string, false, true);
                    }
                }
            },
            else => {
                problem.* = "message content must be a string, list, or null";
                return error.Template;
            },
        }
    }

    fn mapEffort(effort: ?[]const u8) []const u8 {
        const e = effort orelse return "high";
        if (std.mem.eql(u8, e, "low") or std.mem.eql(u8, e, "minimal")) return "low";
        if (std.mem.eql(u8, e, "max") or std.mem.eql(u8, e, "xhigh")) return "max";
        return "high";
    }

    fn render(_: *anyopaque, a: A, messages: json.Value, options: mt.RenderOptions, problem: *[]const u8) mt.Error!mt.Rendered {
        if (messages != .array) {
            problem.* = "messages must be a JSON array";
            return error.Template;
        }
        var segs: std.ArrayList(Segment) = .empty;
        try appendSeg(&segs, a, "<s>", true, false);

        // Collect leading system/developer prompt if present.
        const items = messages.array;
        var start_idx: usize = 0;
        var sys_buf: std.ArrayList(u8) = .empty;
        while (start_idx < items.len) : (start_idx += 1) {
            const m = items[start_idx];
            if (m != .object) break;
            const role = if (m.object.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
            if (!std.mem.eql(u8, role, "system") and !std.mem.eql(u8, role, "developer")) break;
            const txt = try contentText(a, m.object.get("content"));
            if (txt.len > 0) {
                if (sys_buf.items.len > 0) try sys_buf.appendSlice(a, "\n\n");
                try sys_buf.appendSlice(a, txt);
            }
        }
        if (sys_buf.items.len > 0) {
            try appendSeg(&segs, a, "[SYSTEM_PROMPT]", true, false);
            try appendSeg(&segs, a, sys_buf.items, false, true);
            try appendSeg(&segs, a, "[/SYSTEM_PROMPT]", true, false);
        }

        // Model settings block (reasoning_effort: low / high / max; xhigh maps to max)
        const effort_none = if (options.reasoning_effort) |e| std.mem.eql(u8, e, "none") else false;
        if (!effort_none and (options.enable_thinking or options.reasoning_effort != null)) {
            const eff = mapEffort(options.reasoning_effort);
            const settings = try std.fmt.allocPrint(a, "{{\"reasoning_effort\": \"{s}\"}}", .{eff});
            try appendSeg(&segs, a, "[MODEL_SETTINGS]", true, false);
            try appendSeg(&segs, a, settings, false, false);
            try appendSeg(&segs, a, "[/MODEL_SETTINGS]", true, false);
        }

        // Available tools block
        if (options.tools) |tools| if (tools == .array and tools.array.len > 0) {
            var aw: std.Io.Writer.Allocating = .init(a);
            json.write(&aw.writer, tools, .{ .ascii = false, .compact = true }) catch return error.OutOfMemory;
            const tools_json = aw.written();
            try appendSeg(&segs, a, "[AVAILABLE_TOOLS]", true, false);
            try appendSeg(&segs, a, tools_json, false, true);
            try appendSeg(&segs, a, "[/AVAILABLE_TOOLS]", true, false);
        };

        // Conversation turns
        var i: usize = start_idx;
        while (i < items.len) : (i += 1) {
            const m = items[i];
            if (m != .object) {
                problem.* = "each message must be an object";
                return error.Template;
            }
            const role = if (m.object.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
            if (std.mem.eql(u8, role, "user")) {
                try appendSeg(&segs, a, "[INST]", true, false);
                try appendContent(&segs, a, m.object.get("content"), options.images, problem);
                try appendSeg(&segs, a, "[/INST]", true, false);
            } else if (std.mem.eql(u8, role, "assistant")) {
                const txt = try contentText(a, m.object.get("content"));
                const reasoning = try contentText(a, m.object.get("reasoning_content") orelse m.object.get("reasoning"));
                if (reasoning.len > 0) {
                    try appendSeg(&segs, a, "[THINK]", true, false);
                    try appendSeg(&segs, a, reasoning, false, true);
                    try appendSeg(&segs, a, "[/THINK]", true, false);
                }
                if (txt.len > 0) try appendSeg(&segs, a, txt, false, true);
                if (m.object.get("tool_calls")) |tcs| if (tcs == .array) {
                    for (tcs.array) |tc| if (tc == .object) {
                        const fn_obj = tc.object.get("function") orelse continue;
                        if (fn_obj != .object) continue;
                        const name = if (fn_obj.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                        const args = if (fn_obj.object.get("arguments")) |av| switch (av) {
                            .string => |st| if (st.len > 0) st else "{}",
                            .null => "{}",
                            else => blk: {
                                var aw: std.Io.Writer.Allocating = .init(a);
                                json.write(&aw.writer, av, .{ .ascii = false, .compact = true }) catch return error.OutOfMemory;
                                break :blk aw.written();
                            },
                        } else "{}";
                        try appendSeg(&segs, a, "[TOOL_CALLS]", true, false);
                        try appendSeg(&segs, a, name, false, true);
                        try appendSeg(&segs, a, "[ARGS]", true, false);
                        try appendSeg(&segs, a, args, false, true);
                    };
                };
                try appendSeg(&segs, a, "</s>", true, false);
            } else if (std.mem.eql(u8, role, "tool")) {
                try appendSeg(&segs, a, "[TOOL_RESULTS]", true, false);
                try appendSeg(&segs, a, "[TOOL_CONTENT]", true, false);
                try appendContent(&segs, a, m.object.get("content"), options.images, problem);
                try appendSeg(&segs, a, "[/TOOL_RESULTS]", true, false);
            } else if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
                const txt = try contentText(a, m.object.get("content"));
                try appendSeg(&segs, a, "[SYSTEM_PROMPT]", true, false);
                try appendSeg(&segs, a, txt, false, true);
                try appendSeg(&segs, a, "[/SYSTEM_PROMPT]", true, false);
            }
        }

        if (effort_none or (!options.enable_thinking and options.reasoning_effort == null)) {
            try appendSeg(&segs, a, "[THINK][/THINK]", true, false);
        }

        // Assemble text + spans + segments matching the native text provenance contract.
        var bytes: std.ArrayList(u8) = .empty;
        var spans: std.ArrayList(mt.Span) = .empty;
        const cuts = try a.alloc(mt.Segment, segs.items.len);
        for (segs.items, cuts) |s, *cut| {
            const start = bytes.items.len;
            try bytes.appendSlice(a, s.text);
            cut.* = .{ .end = bytes.items.len, .allow_special = s.allow_special };
            if (s.request) try spans.append(a, .{ start, bytes.items.len });
        }
        return .{ .text = bytes.items, .spans = spans.items, .segments = cuts };
    }
};

test "nemochonk grammarTokenizerJson keeps eos and tool markers and encodes ByteLevel pieces" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"config":{"default_num_special_tokens":6,"default_vocab_size":10},
        \\"special_tokens":[
        \\{"rank":0,"token_str":"<unk>","is_control":true},
        \\{"rank":1,"token_str":"<s>","is_control":true},
        \\{"rank":2,"token_str":"</s>","is_control":true},
        \\{"rank":3,"token_str":"[INST]","is_control":true},
        \\{"rank":4,"token_str":"[TOOL_CALLS]","is_control":true},
        \\{"rank":5,"token_str":"[ARGS]","is_control":true}
        \\],
        \\"vocab":[
        \\{"rank":0,"token_bytes":"IA=="},
        \\{"rank":1,"token_bytes":"Ilw="},
        \\{"rank":2,"token_bytes":"Cg=="},
        \\{"rank":3,"token_bytes":"rQ=="}
        \\]}
    ;
    var nt: NemochonkText = .{ .gpa = gpa, .tok = try Tekken.parse(gpa, raw) };
    defer nt.tok.deinit();
    const out = (try nt.text().grammarTokenizerJson(gpa)) orelse return error.ExpectedGrammarJson;
    defer gpa.free(out);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const parsed = (try json.parse(arena.allocator(), out)).ok;
    const dec = parsed.get("decoder") orelse return error.MissingDecoder;
    try std.testing.expectEqualStrings("ByteLevel", dec.strField("type") orelse "");
    const added = (parsed.get("added_tokens") orelse return error.MissingAdded).array;
    try std.testing.expectEqual(@as(usize, 7), added.len);
    const want = [_]struct { []const u8, []const u8 }{
        .{ "2", "</s>" },
        .{ "4", "[TOOL_CALLS]" },
        .{ "5", "[ARGS]" },
        .{ "6", "Ġ" },
        .{ "7", "\"\\" },
        .{ "8", "Ċ" },
        .{ "9", "Ń" },
    };
    for (added, want) |entry, exp| {
        try std.testing.expectEqualStrings(exp[0], entry.get("id").?.int);
        try std.testing.expectEqualStrings(exp[1], entry.strField("content") orelse "");
    }
}

test "nemochonk decode replaces split UTF-8 with U+FFFD for Incremental hold-back while tokenBytes stays raw" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"config":{"default_num_special_tokens":3,"default_vocab_size":5},
        \\"special_tokens":[
        \\{"rank":0,"token_str":"<unk>","is_control":true},
        \\{"rank":1,"token_str":"<s>","is_control":true},
        \\{"rank":2,"token_str":"</s>","is_control":true}
        \\],
        \\"vocab":[
        \\{"rank":0,"token_bytes":"8J8="},
        \\{"rank":1,"token_bytes":"mIA="}
        \\]}
    ;
    var nt: NemochonkText = .{ .gpa = gpa, .tok = try Tekken.parse(gpa, raw) };
    defer nt.tok.deinit();
    const t = nt.text();
    const raw_lead = (try t.tokenBytes(gpa, 3)) orelse return error.MissingTokenBytes;
    defer gpa.free(raw_lead);
    try std.testing.expectEqualSlices(u8, "\xF0\x9F", raw_lead);

    const lead_text = try t.decode(gpa, &.{3});
    defer gpa.free(lead_text);
    try std.testing.expectEqualStrings("\u{FFFD}", lead_text);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const rt = @import("reply_text.zig");
    var inc: rt.Incremental = .{};
    try std.testing.expectEqualStrings("", try inc.extend(a, t, rt.decodeText, &.{3}));
    try std.testing.expect(inc.pending());
    try std.testing.expectEqualStrings("😀", try inc.extend(a, t, rt.decodeText, &.{4}));
    try std.testing.expect(!inc.pending());
}

test "nemochonk render formats MODEL_SETTINGS JSON with mistral_common spacing" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const msgs = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"hi\"}]")).ok;
    var nt: NemochonkText = .{ .gpa = gpa, .tok = undefined };
    var problem: []const u8 = "";
    const r = try nt.text().render(a, msgs, .{ .enable_thinking = true, .reasoning_effort = "high" }, &problem);
    try std.testing.expect(std.mem.indexOf(u8, r.text, "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]") != null);
}

test "nemochonk vision rendering emits [IMG], reorders lone trailing image, and refuses without --vision" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    const msgs_single = (try json.parse(a,
        \\[{"role":"user","content":[{"type":"text","text":"Describe"},{"type":"image_url","image_url":{"url":"x"}}]}]
    )).ok;
    const r1 = try NemochonkText.render(undefined, a, msgs_single, .{ .images = true }, &problem);
    try std.testing.expect(std.mem.indexOf(u8, r1.text, "[INST][IMG]Describe[/INST]") != null);
    try std.testing.expectError(error.Template, NemochonkText.render(undefined, a, msgs_single, .{ .images = false }, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--vision") != null);

    const msgs_multi = (try json.parse(a,
        \\[{"role":"user","content":[{"type":"text","text":"A:"},{"type":"image_url","image_url":{"url":"a"}},{"type":"text","text":"B:"},{"type":"image_url","image_url":{"url":"b"}}]}]
    )).ok;
    const r2 = try NemochonkText.render(undefined, a, msgs_multi, .{ .images = true }, &problem);
    try std.testing.expect(std.mem.indexOf(u8, r2.text, "[INST]A:[IMG]B:[IMG][/INST]") != null);
}
