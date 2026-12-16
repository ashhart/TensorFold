//! tokenizer.json's post_processor as the token ids ``add_special_tokens`` puts around one text.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// The deepest Sequence processors nest one in another; a tokenizer's own nest once.
const max_depth = 8;

pub const Tokens = struct { prefix: std.ArrayList(u32) = .empty, suffix: std.ArrayList(u32) = .empty };

/// TemplateProcessing's single template, or Bert and Roberta's cls and sep; an id outside `vocab` ids is refused.
pub fn read(a: Allocator, pp: std.json.Value, vocab: usize) !Tokens {
    var out: Tokens = .{};
    try add(a, pp, &out, vocab, 0);
    return out;
}

/// `id` as a token id below `vocab`: the prompt carries it, so it must be one the model can embed.
fn tokenId(id: i64, vocab: usize) error{BadPostProcessor}!u32 {
    const n = std.math.cast(u32, id) orelse return error.BadPostProcessor;
    return if (n < vocab) n else error.BadPostProcessor;
}

fn add(a: Allocator, pp: std.json.Value, out: *Tokens, vocab: usize, depth: usize) !void {
    if (pp != .object) return;
    if (depth > max_depth) return error.BadPostProcessor;
    const kind = pp.object.get("type") orelse return;
    if (kind != .string) return;
    if (std.mem.eql(u8, kind.string, "Sequence")) {
        const list = pp.object.get("processors") orelse return;
        if (list == .array) for (list.array.items) |p| try add(a, p, out, vocab, depth + 1);
        return;
    }
    if (std.mem.eql(u8, kind.string, "BertProcessing") or std.mem.eql(u8, kind.string, "RobertaProcessing")) {
        if (pp.object.get("cls")) |c| if (c == .array and c.array.items.len == 2 and c.array.items[1] == .integer) try out.prefix.append(a, try tokenId(c.array.items[1].integer, vocab));
        if (pp.object.get("sep")) |s| if (s == .array and s.array.items.len == 2 and s.array.items[1] == .integer) try out.suffix.append(a, try tokenId(s.array.items[1].integer, vocab));
        return;
    }
    if (!std.mem.eql(u8, kind.string, "TemplateProcessing")) return;
    const single = pp.object.get("single") orelse return;
    const specials = pp.object.get("special_tokens") orelse return;
    if (single != .array or specials != .object) return;
    var after = false;
    for (single.array.items) |piece| {
        if (piece != .object) continue;
        if (piece.object.get("Sequence") != null) {
            after = true;
            continue;
        }
        const st = piece.object.get("SpecialToken") orelse continue;
        if (st != .object) continue;
        const id = st.object.get("id") orelse continue;
        if (id != .string) continue;
        const entry = specials.object.get(id.string) orelse continue;
        if (entry != .object) continue;
        const ids = entry.object.get("ids") orelse continue;
        if (ids != .array) continue;
        for (ids.array.items) |x| if (x == .integer) try (if (after) &out.suffix else &out.prefix).append(a, try tokenId(x.integer, vocab));
    }
}
