//! Mistral Tekken v15 chat prompt formatter and [THINK]/[/THINK] reasoning parser.
const std = @import("std");
const tekken = @import("tekken");
const Allocator = std.mem.Allocator;

pub const Special = struct {
    pub const bos: u32 = 1;
    pub const eos: u32 = 2;
    pub const inst: u32 = 3;
    pub const inst_end: u32 = 4;
    pub const system: u32 = 17;
    pub const system_end: u32 = 18;
    pub const think: u32 = 34;
    pub const think_end: u32 = 35;
};

pub const Message = struct {
    role: []const u8,
    content: []const u8,
};

/// Encodes OpenAI-format chat messages into Tekken v15 token IDs:
///   <s> [SYSTEM_PROMPT] ... [/SYSTEM_PROMPT] [INST] user [/INST] assistant </s> [INST] user [/INST]
pub fn formatMessages(a: Allocator, tk: *const tekken.Tekken, messages: []const Message) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);

    try ids.append(a, Special.bos);
    for (messages) |m| {
        const enc = try tk.encode(m.content, false);
        defer a.free(enc);
        if (std.mem.eql(u8, m.role, "system") or std.mem.eql(u8, m.role, "developer")) {
            try ids.append(a, Special.system);
            try ids.appendSlice(a, enc);
            try ids.append(a, Special.system_end);
        } else if (std.mem.eql(u8, m.role, "user")) {
            try ids.append(a, Special.inst);
            try ids.appendSlice(a, enc);
            try ids.append(a, Special.inst_end);
        } else if (std.mem.eql(u8, m.role, "assistant")) {
            try ids.appendSlice(a, enc);
            try ids.append(a, Special.eos);
        } else {
            // Fallback (e.g. tool output) wrapped in [INST]
            try ids.append(a, Special.inst);
            try ids.appendSlice(a, enc);
            try ids.append(a, Special.inst_end);
        }
    }
    return ids.toOwnedSlice(a);
}
