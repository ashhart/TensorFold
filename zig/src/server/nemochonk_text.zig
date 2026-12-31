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
    const ok = blk: {
        const p_params = std.fmt.bufPrint(&buf, "{s}/params.json", .{dir}) catch return false;
        if (std.Io.Dir.cwd().readFileAlloc(io, p_params, std.heap.page_allocator, .limited(2 * 1024 * 1024))) |raw| {
            defer std.heap.page_allocator.free(raw);
            break :blk std.mem.indexOf(u8, raw, "\"hybrid_layer_pattern\"") != null and
                std.mem.indexOf(u8, raw, "\"gdp\"") != null;
        } else |_| {}
        const p_cfg = std.fmt.bufPrint(&buf, "{s}/config.json", .{dir}) catch return false;
        const raw = std.Io.Dir.cwd().readFileAlloc(io, p_cfg, std.heap.page_allocator, .limited(2 * 1024 * 1024)) catch return false;
        defer std.heap.page_allocator.free(raw);
        break :blk std.mem.indexOf(u8, raw, "\"mistral_large5\"") != null and
            std.mem.indexOf(u8, raw, "\"hybrid_layer_pattern\"") != null;
    };
    if (!ok) return false;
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
        return .{ .raw = @import("fast_sse/source.zig").Source.tekken(&t.tok), .ctx = t, .vtable = &.{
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
            if (tok.replyBytes(id)) |bytes| try raw.appendSlice(a, bytes);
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

    fn grammarTokenizerJson(ctx: *anyopaque, a: A) A.Error![]u8 {
        return self(ctx).tok.grammarTokenizerJson(a) catch error.OutOfMemory;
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

    const SchemaKind = union(enum) { none, object_only, schema: json.Value };

    fn extractResponseSchema(rf: ?json.Value) SchemaKind {
        const v = rf orelse return .none;
        if (v != .object) return .none;
        const kind = if (v.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
        if (std.mem.eql(u8, kind, "json_object")) return .object_only;
        if (std.mem.eql(u8, kind, "json_schema")) {
            if (v.object.get("json_schema")) |js| if (js == .object) {
                if (js.object.get("schema")) |sc| if (sc == .object) return .{ .schema = sc };
            };
        }
        return .none;
    }

    fn isHiddenTool(hidden: ?json.Value, name: []const u8) bool {
        const h = hidden orelse return false;
        if (h != .array) return false;
        for (h.array) |item| if (item == .string and std.mem.eql(u8, item.string, name)) return true;
        return false;
    }

    fn renderCanonicalTools(a: A, tools: json.Value, hidden: ?json.Value) A.Error!?[]const u8 {
        if (tools != .array or tools.array.len == 0) return null;
        var aw: std.Io.Writer.Allocating = .init(a);
        const w = &aw.writer;
        const fmt_opts: json.Options = .{ .ascii = false, .compact = false };
        var emitted: usize = 0;
        for (tools.array) |entry| {
            if (entry != .object) continue;
            const fn_val = if (entry.object.get("function")) |f| (if (f == .object) f else entry) else entry;
            const fn_obj = fn_val.object;
            const name_v = fn_obj.get("name") orelse continue;
            if (name_v != .string or name_v.string.len == 0) continue;
            if (isHiddenTool(hidden, name_v.string)) continue;
            w.writeAll(if (emitted == 0) "[" else ", ") catch return error.OutOfMemory;
            w.writeAll("{\"type\": \"function\", \"function\": {\"name\": ") catch return error.OutOfMemory;
            json.writeString(w, name_v.string, fmt_opts) catch return error.OutOfMemory;
            if (fn_obj.get("description")) |dv| if (dv != .null) {
                w.writeAll(", \"description\": ") catch return error.OutOfMemory;
                json.write(w, dv, fmt_opts) catch return error.OutOfMemory;
            };
            if (fn_obj.get("parameters")) |pv| if (pv != .null) {
                w.writeAll(", \"parameters\": ") catch return error.OutOfMemory;
                json.write(w, pv, fmt_opts) catch return error.OutOfMemory;
            };
            w.writeAll("}}") catch return error.OutOfMemory;
            emitted += 1;
        }
        if (emitted == 0) return null;
        w.writeByte(']') catch return error.OutOfMemory;
        return aw.written();
    }

    fn messageRole(m: json.Value) []const u8 {
        if (m != .object) return "";
        return if (m.object.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
    }

    fn hasToolCalls(m: json.Value) bool {
        if (m != .object) return false;
        const tcs = m.object.get("tool_calls") orelse return false;
        return tcs == .array and tcs.array.len > 0;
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
            const role = messageRole(items[start_idx]);
            if (!std.mem.eql(u8, role, "system") and !std.mem.eql(u8, role, "developer")) break;
            const txt = try contentText(a, items[start_idx].object.get("content"));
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

        // Model settings block (sorted keys: json_schema, reasoning_effort).
        const effort_none = if (options.reasoning_effort) |e| std.mem.eql(u8, e, "none") else false;
        const emit_effort = !effort_none and (options.enable_thinking or options.reasoning_effort != null);
        const schema_kind = extractResponseSchema(options.response_format);
        if (emit_effort or schema_kind != .none) {
            var aw: std.Io.Writer.Allocating = .init(a);
            const w = &aw.writer;
            const fmt_opts: json.Options = .{ .ascii = false, .compact = false };
            w.writeByte('{') catch return error.OutOfMemory;
            var need_comma = false;
            switch (schema_kind) {
                .none => {},
                .object_only => {
                    w.writeAll("\"json_schema\": {\"type\": \"object\"}") catch return error.OutOfMemory;
                    need_comma = true;
                },
                .schema => |sc| {
                    w.writeAll("\"json_schema\": ") catch return error.OutOfMemory;
                    json.write(w, sc, fmt_opts) catch return error.OutOfMemory;
                    need_comma = true;
                },
            }
            if (emit_effort) {
                if (need_comma) w.writeAll(", ") catch return error.OutOfMemory;
                w.print("\"reasoning_effort\": \"{s}\"", .{mapEffort(options.reasoning_effort)}) catch return error.OutOfMemory;
            }
            w.writeByte('}') catch return error.OutOfMemory;
            try appendSeg(&segs, a, "[MODEL_SETTINGS]", true, false);
            // Keep json_schema untrusted (request=true) to block control-tag injection.
            try appendSeg(&segs, a, aw.written(), false, schema_kind != .none);
            try appendSeg(&segs, a, "[/MODEL_SETTINGS]", true, false);
        }

        // Canonical Mistral v15 [AVAILABLE_TOOLS] (strips extra fields, honors hidden_tools).
        if (options.tools) |tools| if (try renderCanonicalTools(a, tools, options.hidden_tools)) |tools_json| {
            try appendSeg(&segs, a, "[AVAILABLE_TOOLS]", true, false);
            try appendSeg(&segs, a, tools_json, false, true);
            try appendSeg(&segs, a, "[/AVAILABLE_TOOLS]", true, false);
        };

        // Conversation turns (merges consecutive user turns and consecutive plain assistant turns).
        var i: usize = start_idx;
        while (i < items.len) : (i += 1) {
            const m = items[i];
            if (m != .object) {
                problem.* = "each message must be an object";
                return error.Template;
            }
            const role = messageRole(m);
            if (std.mem.eql(u8, role, "user")) {
                try appendSeg(&segs, a, "[INST]", true, false);
                var wrote = false;
                while (true) {
                    const before = segs.items.len;
                    if (wrote) try appendSeg(&segs, a, "\n\n", false, true);
                    const sep_idx = segs.items.len;
                    try appendContent(&segs, a, items[i].object.get("content"), options.images, problem);
                    if (segs.items.len > sep_idx) {
                        wrote = true;
                    } else if (wrote) {
                        segs.items.len = before;
                    }
                    if (i + 1 < items.len and std.mem.eql(u8, messageRole(items[i + 1]), "user")) {
                        i += 1;
                        continue;
                    }
                    break;
                }
                try appendSeg(&segs, a, "[/INST]", true, false);
            } else if (std.mem.eql(u8, role, "assistant")) {
                while (true) {
                    const cur = items[i];
                    const cur_txt = try contentText(a, cur.object.get("content"));
                    const reasoning = try contentText(a, cur.object.get("reasoning_content") orelse cur.object.get("reasoning"));
                    if (reasoning.len > 0) {
                        try appendSeg(&segs, a, "[THINK]", true, false);
                        try appendSeg(&segs, a, reasoning, false, true);
                        try appendSeg(&segs, a, "[/THINK]", true, false);
                    }
                    if (cur_txt.len > 0) try appendSeg(&segs, a, cur_txt, false, true);
                    if (cur.object.get("tool_calls")) |tcs| if (tcs == .array) {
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
                    if (!hasToolCalls(cur) and i + 1 < items.len and std.mem.eql(u8, messageRole(items[i + 1]), "assistant")) {
                        if (cur_txt.len > 0) try appendSeg(&segs, a, "\n\n", false, true);
                        i += 1;
                        continue;
                    }
                    break;
                }
                try appendSeg(&segs, a, "</s>", true, false);
            } else if (std.mem.eql(u8, role, "tool")) {
                try appendSeg(&segs, a, "[TOOL_RESULTS]", true, false);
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

test {
    _ = @import("nemochonk_text_test.zig");
}
