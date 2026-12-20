//! Mistral Tekken v15 chat prompt formatter, Pixtral image span emitter, and [THINK]/[/THINK] parser.
const std = @import("std");
const tekken = @import("tekken");
const Allocator = std.mem.Allocator;

pub const Special = struct {
    pub const unk: u32 = 0;
    pub const bos: u32 = 1;
    pub const eos: u32 = 2;
    pub const inst: u32 = 3;
    pub const inst_end: u32 = 4;
    pub const available_tools: u32 = 5;
    pub const available_tools_end: u32 = 6;
    pub const tool_results: u32 = 7;
    pub const tool_results_end: u32 = 8;
    pub const tool_calls: u32 = 9;
    pub const image: u32 = 10;
    pub const pad: u32 = 11;
    pub const image_break: u32 = 12;
    pub const image_end: u32 = 13;
    pub const system: u32 = 17;
    pub const system_end: u32 = 18;
    pub const tool_content: u32 = 19;
    pub const args: u32 = 32;
    pub const call_id: u32 = 33;
    pub const think: u32 = 34;
    pub const think_end: u32 = 35;
    pub const model_settings: u32 = 36;
    pub const model_settings_end: u32 = 37;
};

pub const ImageGrid = struct {
    merged_rows: u32,
    merged_cols: u32,
};

pub const ContentPart = union(enum) {
    text: []const u8,
    image: ImageGrid,
};

pub const ToolCall = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments: []const u8,
};

pub const Message = struct {
    role: []const u8,
    content: []const u8 = "",
    reasoning: []const u8 = "",
    tool_call_id: []const u8 = "",
    tool_calls: []const ToolCall = &.{},
    parts: []const ContentPart = &.{},
};

/// Appends Pixtral image span tokens: ([IMG] * cols + [IMG_BREAK]) * (rows - 1) + [IMG] * cols + [IMG_END].
pub fn appendPixtralImageTokens(a: Allocator, out: *std.ArrayList(u32), grid: ImageGrid) !void {
    if (grid.merged_rows == 0 or grid.merged_cols == 0) return error.EmptyImageGrid;
    for (0..grid.merged_rows) |r| {
        for (0..grid.merged_cols) |_| try out.append(a, Special.image);
        const delim = if (r + 1 == grid.merged_rows) Special.image_end else Special.image_break;
        try out.append(a, delim);
    }
}

/// Encodes OpenAI-format chat messages (text and/or Pixtral image grids) into Tekken v15 token IDs.
pub fn formatMessages(a: Allocator, tk: *const tekken.Tekken, messages: []const Message) ![]u32 {
    return formatMessagesWithTools(a, tk, messages, null);
}

/// Encodes OpenAI chat messages + optional tools JSON array into Tekken v15 (InstructTokenizerV15) token IDs.
pub fn formatMessagesWithTools(a: Allocator, tk: *const tekken.Tekken, messages: []const Message, tools_json: ?[]const u8) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);

    var first_user_idx: ?usize = null;
    for (messages, 0..) |m, idx| {
        if (std.mem.eql(u8, m.role, "user")) {
            first_user_idx = idx;
            break;
        }
    }
    var tools_emitted = false;
    const has_tools = if (tools_json) |tj| tj.len > 0 else false;

    try ids.append(a, Special.bos);
    for (messages, 0..) |m, idx| {
        if (std.mem.eql(u8, m.role, "system") or std.mem.eql(u8, m.role, "developer")) {
            try ids.append(a, Special.system);
            try appendMessageBody(a, tk, &ids, m);
            try ids.append(a, Special.system_end);
        } else if (std.mem.eql(u8, m.role, "user")) {
            if (has_tools and !tools_emitted and first_user_idx == idx) {
                try appendAvailableTools(a, tk, &ids, tools_json.?);
                tools_emitted = true;
            }
            try ids.append(a, Special.inst);
            try appendMessageBody(a, tk, &ids, m);
            try ids.append(a, Special.inst_end);
        } else if (std.mem.eql(u8, m.role, "assistant")) {
            if (m.reasoning.len > 0) {
                try ids.append(a, Special.think);
                try appendText(a, tk, &ids, m.reasoning);
                try ids.append(a, Special.think_end);
            }
            try appendMessageBody(a, tk, &ids, m);
            for (m.tool_calls) |tc| {
                try ids.append(a, Special.tool_calls);
                try appendText(a, tk, &ids, tc.name);
                try ids.append(a, Special.args);
                try appendText(a, tk, &ids, if (tc.arguments.len > 0) tc.arguments else "{}");
            }
            try ids.append(a, Special.eos);
        } else if (std.mem.eql(u8, m.role, "tool")) {
            try ids.append(a, Special.tool_results);
            try appendMessageBody(a, tk, &ids, m);
            try ids.append(a, Special.tool_results_end);
        } else {
            if (has_tools and !tools_emitted and first_user_idx == null) {
                try appendAvailableTools(a, tk, &ids, tools_json.?);
                tools_emitted = true;
            }
            try ids.append(a, Special.inst);
            try appendMessageBody(a, tk, &ids, m);
            try ids.append(a, Special.inst_end);
        }
    }
    if (has_tools and !tools_emitted) {
        try appendAvailableTools(a, tk, &ids, tools_json.?);
    }
    return ids.toOwnedSlice(a);
}

fn appendAvailableTools(a: Allocator, tk: *const tekken.Tekken, ids: *std.ArrayList(u32), tools_json: []const u8) !void {
    try ids.append(a, Special.available_tools);
    try appendText(a, tk, ids, tools_json);
    try ids.append(a, Special.available_tools_end);
}

fn appendText(a: Allocator, tk: *const tekken.Tekken, ids: *std.ArrayList(u32), text: []const u8) !void {
    if (text.len == 0) return;
    try tk.encodeOrdinaryAlloc(a, text, ids);
}

fn appendMessageBody(a: Allocator, tk: *const tekken.Tekken, ids: *std.ArrayList(u32), m: Message) !void {
    if (m.parts.len > 0) {
        for (m.parts) |p| {
            switch (p) {
                .text => |txt| try appendText(a, tk, ids, txt),
                .image => |grid| try appendPixtralImageTokens(a, ids, grid),
            }
        }
        return;
    }
    try appendText(a, tk, ids, m.content);
}

test "mistral5 chat: Pixtral image span layout matches Mistral reference" {
    const a = std.testing.allocator;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    try appendPixtralImageTokens(a, &ids, .{ .merged_rows = 2, .merged_cols = 3 });
    try std.testing.expectEqualSlices(u32, &.{ 10, 10, 10, 12, 10, 10, 10, 13 }, ids.items);
}

test "mistral5 chat: Tekken v15 special token IDs and multi-turn tool formatting" {
    try std.testing.expectEqual(@as(u32, 5), Special.available_tools);
    try std.testing.expectEqual(@as(u32, 6), Special.available_tools_end);
    try std.testing.expectEqual(@as(u32, 7), Special.tool_results);
    try std.testing.expectEqual(@as(u32, 8), Special.tool_results_end);
    try std.testing.expectEqual(@as(u32, 9), Special.tool_calls);
    try std.testing.expectEqual(@as(u32, 19), Special.tool_content);
    try std.testing.expectEqual(@as(u32, 32), Special.args);
    try std.testing.expectEqual(@as(u32, 33), Special.call_id);
    try std.testing.expectEqual(@as(u32, 34), Special.think);
    try std.testing.expectEqual(@as(u32, 35), Special.think_end);

    const a = std.testing.allocator;
    const tk_json =
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":44},
        \\"special_tokens":[],
        \\"vocab":[
        \\{"rank":0,"token_bytes":"YQ=="},
        \\{"rank":1,"token_bytes":"Yg=="},
        \\{"rank":2,"token_bytes":"Yw=="},
        \\{"rank":3,"token_bytes":"ZA=="}]}
    ;
    var tk = try tekken.Tekken.parse(a, tk_json);
    defer tk.deinit();

    const tc = [_]ToolCall{.{ .id = "call_1", .name = "a", .arguments = "b" }};
    const msgs = [_]Message{
        .{ .role = "system", .content = "a" },
        .{ .role = "user", .content = "b" },
        .{ .role = "assistant", .tool_calls = &tc },
        .{ .role = "tool", .tool_call_id = "call_1", .content = "c" },
        .{ .role = "user", .content = "d" },
    };
    const ids = try formatMessagesWithTools(a, &tk, &msgs, "a");
    defer a.free(ids);
    const want = [_]u32{
        1, // <s>
        17, 40, 18, // [SYSTEM_PROMPT] a [/SYSTEM_PROMPT]
        5, 40, 6, // [AVAILABLE_TOOLS] a [/AVAILABLE_TOOLS] (before first user only)
        3, 41, 4, // [INST] b [/INST]
        9, 40, 32, 41, 2, // [TOOL_CALLS] a [ARGS] b </s>
        7, 42, 8, // [TOOL_RESULTS] c [/TOOL_RESULTS]
        3, 43, 4, // [INST] d [/INST]
    };
    try std.testing.expectEqualSlices(u32, &want, ids);
}
