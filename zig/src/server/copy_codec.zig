//! Bridges `model_text.Text` to `lanes.proposer.TextCodec` for shadow copy proposers.
const std = @import("std");
const api = @import("engine_api");
const model_text = @import("model_text.zig");
const Allocator = std.mem.Allocator;

/// Borrows `text` (owned by `Server`) for the lifetime of a submitted request.
pub fn of(text: *const model_text.Text) api.CopyCodec {
    return .{ .ctx = @constCast(text), .decode = decodeFn, .encode = encodeFn, .piece = if (text.vtable.token_piece != null) pieceFn else null };
}

fn pieceFn(ctx: *anyopaque, id: u32) ?[]const u8 {
    const text: *const model_text.Text = @ptrCast(@alignCast(ctx));
    return text.tokenPiece(id);
}

fn decodeFn(ctx: *anyopaque, gpa: Allocator, ids: []const u32) anyerror![]u8 {
    const text: *const model_text.Text = @ptrCast(@alignCast(ctx));
    if (text.vtable.special == null) return text.decode(gpa, ids);
    var plain: std.ArrayList(u32) = .empty;
    defer plain.deinit(gpa);
    try plain.ensureTotalCapacity(gpa, ids.len);
    for (ids) |id| if (!text.isSpecial(id)) plain.appendAssumeCapacity(id);
    if (plain.items.len == 0) return gpa.dupe(u8, "");
    return text.decode(gpa, plain.items);
}

fn encodeFn(ctx: *anyopaque, gpa: Allocator, text_bytes: []const u8) anyerror![]u32 {
    const text: *const model_text.Text = @ptrCast(@alignCast(ctx));
    return text.encodePlain(gpa, text_bytes);
}

test "copy codec skips special tokens on decode and forwards plain encoding" {
    const gpa = std.testing.allocator;
    const Fake = struct {
        plain_calls: usize = 0,
        fn encode(_: *anyopaque, _: Allocator, _: []const u8, _: bool) model_text.Error![]u32 {
            return error.Template;
        }
        fn encodePlain(ptr: *anyopaque, a: Allocator, s: []const u8) model_text.Error![]u32 {
            const f: *@This() = @ptrCast(@alignCast(ptr));
            f.plain_calls += 1;
            const out = try a.alloc(u32, s.len);
            for (s, out) |c, *dst| dst.* = c;
            return out;
        }
        fn decode(_: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
            const out = try a.alloc(u8, ids.len);
            for (ids, out) |id, *dst| dst.* = @intCast(id);
            return out;
        }
        fn special(_: *anyopaque, id: u32) bool {
            return id == 999;
        }
        fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
            return null;
        }
        fn tokenString(_: *anyopaque, a: Allocator, _: u32) Allocator.Error![]u8 {
            return a.dupe(u8, "");
        }
        fn vocabSize(_: *anyopaque) u32 {
            return 1000;
        }
        fn eosIds(_: *anyopaque) []const u32 {
            return &.{};
        }
        fn render(_: *anyopaque, _: Allocator, _: @import("json").Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
            return error.Template;
        }
        fn source(_: *anyopaque) []const u8 {
            return "";
        }
    };
    var fake: Fake = .{};
    const text: model_text.Text = .{
        .ctx = &fake,
        .vtable = &.{
            .encode = Fake.encode,
            .encode_plain = Fake.encodePlain,
            .decode = Fake.decode,
            .special = Fake.special,
            .token_id = Fake.tokenId,
            .token_string = Fake.tokenString,
            .vocab_size = Fake.vocabSize,
            .eos_ids = Fake.eosIds,
            .render = Fake.render,
            .template_source = Fake.source,
        },
    };
    const codec = of(&text);
    const decoded = try codec.decode(codec.ctx, gpa, &.{ 999, 'a', 'b', 999, 'c' });
    defer gpa.free(decoded);
    try std.testing.expectEqualStrings("abc", decoded);
    const encoded = try codec.encode(codec.ctx, gpa, "xy");
    defer gpa.free(encoded);
    try std.testing.expectEqualSlices(u32, &.{ 'x', 'y' }, encoded);
    try std.testing.expectEqual(@as(usize, 1), fake.plain_calls);
}
