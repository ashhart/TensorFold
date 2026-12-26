//! A token's own bytes, from tokenizers whose decoded text is their tokens' bytes joined, read as lossy UTF-8.
const std = @import("std");
const tokenizer = @import("tokenizer");
const Allocator = std.mem.Allocator;

pub const Source = struct {
    ctx: *const anyopaque,
    /// Appends `id`'s bytes to `out`; false for an id that turns any text holding it into one U+FFFD.
    append: *const fn (ctx: *const anyopaque, out: *std.ArrayList(u8), a: Allocator, id: u32) Allocator.Error!bool,

    /// A tokenizer.json's; null if its decoder reads tokens together, or the server respells its family's markers.
    pub fn hf(t: *const tokenizer.Tokenizer) ?Source {
        if (!tokenizer.byte_join.holds(t)) return null;
        if (@import("../hf_hy4.zig").active(t) or @import("../hf_marks.zig").ernieActive(t)) return null;
        return .{ .ctx = t, .append = hfAppend };
    }

    /// Mistral's Tekken, with the control markers a reply shows.
    pub fn tekken(t: *const tokenizer.tekken.Tekken) Source {
        return .{ .ctx = t, .append = tekkenAppend };
    }

    /// Kimi's tiktoken, which decodes no text that holds an id it lacks.
    pub fn tiktoken(t: *const tokenizer.kimi_tiktoken.TikToken) Source {
        return .{ .ctx = t, .append = tiktokenAppend };
    }
};

fn hfAppend(ctx: *const anyopaque, out: *std.ArrayList(u8), a: Allocator, id: u32) Allocator.Error!bool {
    const t: *const tokenizer.Tokenizer = @ptrCast(@alignCast(ctx));
    try tokenizer.byte_join.append(t, out, a, id);
    return true;
}

fn tekkenAppend(ctx: *const anyopaque, out: *std.ArrayList(u8), a: Allocator, id: u32) Allocator.Error!bool {
    const t: *const tokenizer.tekken.Tekken = @ptrCast(@alignCast(ctx));
    if (t.replyBytes(id)) |bytes| try out.appendSlice(a, bytes);
    return true;
}

fn tiktokenAppend(ctx: *const anyopaque, out: *std.ArrayList(u8), a: Allocator, id: u32) Allocator.Error!bool {
    const t: *const tokenizer.kimi_tiktoken.TikToken = @ptrCast(@alignCast(ctx));
    try out.appendSlice(a, t.tokenBytes(id) orelse return false);
    return true;
}
