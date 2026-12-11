//! Loads a SentencePiece ModelProto into the tokenizer's parts: Unigram, Precompiled normalizer, Metaspace decoder.
const std = @import("std");
const models = @import("model.zig");
const unigram = @import("unigram.zig");
const precompiled = @import("precompiled.zig");
const proto = @import("spiece_proto.zig");
const steps = @import("steps.zig");
const Allocator = std.mem.Allocator;

pub const Error = error{ InvalidTokenizer, UnsupportedModel, UnknownTokenMissing } || proto.Error || precompiled.Error || Allocator.Error;

/// What `Tokenizer` needs, built here so this file never imports the tokenizer itself.
pub const Parts = struct {
    vocab: std.StringHashMap(u32),
    tokens: std.ArrayList(?[]const u8),
    model: models.Model,
    unk_id: ?u32 = null,
    normalizer: ?steps.Normalizer = null,
    pre_tokenizer: ?steps.PreTokenizer = null,
    decoder: ?steps.Decoder = null,
    specials: std.StringHashMapUnmanaged(void) = .empty,
};

/// `backing` owns the tables the tokenizer frees; `keep` is its arena and owns every string and the model.
pub fn parse(backing: Allocator, keep: Allocator, bytes: []const u8) Error!Parts {
    const parsed = try proto.parse(backing, bytes);
    defer parsed.deinit(backing);
    if (parsed.trainer.model_type != 1) return error.UnsupportedModel; // UNIGRAM
    if (parsed.pieces.len > @as(usize, models.max_id) + 1) return error.InvalidTokenizer;
    const pieces = try keep.alloc([]const u8, parsed.pieces.len);
    const scores = try keep.alloc(f64, parsed.pieces.len);
    const match = try keep.alloc(bool, parsed.pieces.len);
    var vocab = std.StringHashMap(u32).init(backing);
    errdefer vocab.deinit();
    var tokens: std.ArrayList(?[]const u8) = .empty;
    errdefer tokens.deinit(backing);
    var specials: std.StringHashMapUnmanaged(void) = .empty;
    var byte_ids: [256]?u32 = @splat(null);
    for (parsed.pieces, 0..) |piece, id| {
        pieces[id] = try keep.dupe(u8, piece.piece);
        scores[id] = if (piece.kind == .user_defined) 0.0 else piece.score;
        match[id] = switch (piece.kind) {
            .normal, .user_defined => true,
            else => false,
        };
        try vocab.put(pieces[id], @intCast(id));
        try tokens.append(backing, pieces[id]);
        if (piece.kind == .byte) {
            if (unigram.byteOf(pieces[id])) |b| byte_ids[b] = @intCast(id);
        }
        if (piece.kind == .control or piece.kind == .unknown) try specials.put(keep, pieces[id], {});
    }
    const unk_id: ?u32 = if (parsed.trainer.unk_id < 0) null else blk: {
        const id: u32 = @intCast(parsed.trainer.unk_id);
        if (@as(usize, id) >= parsed.pieces.len) return error.InvalidTokenizer;
        break :blk id;
    };
    if (unk_id) |id| match[id] = false;
    const built = try keep.create(unigram.Unigram);
    built.* = try unigram.Unigram.create(keep, pieces, scores, match, .{ .unk_id = unk_id, .byte_fallback = parsed.trainer.byte_fallback, .byte_ids = byte_ids });
    const spec = parsed.normalizer;
    const charsmap = if (spec.charsmap.len > 0) try keep.dupe(u8, spec.charsmap) else "";
    const map: ?precompiled.Map = if (charsmap.len > 0) try precompiled.Map.parse(charsmap) else null;
    const normalizer = steps.Normalizer{ .spiece = .{
        .map = map,
        .nfkc = map == null and std.mem.indexOf(u8, spec.name, "nfkc") != null,
        .add_dummy_prefix = spec.add_dummy_prefix,
        .remove_extra_whitespaces = spec.remove_extra_whitespaces,
        .escape_whitespaces = spec.escape_whitespaces,
    } };
    var decoders: [4]steps.Decoder = undefined;
    var count: usize = 0;
    if (spec.escape_whitespaces) {
        decoders[count] = .{ .metaspace = .{ .replacement = 0x2581, .scheme = .never } };
        count += 1;
    }
    if (parsed.trainer.byte_fallback) {
        decoders[count] = .{ .byte_fallback = {} };
        count += 1;
    }
    decoders[count] = .{ .fuse = {} };
    count += 1;
    if (spec.add_dummy_prefix) {
        decoders[count] = .{ .strip = .{ .content = ' ', .start = 1, .stop = 0 } };
        count += 1;
    }
    return .{
        .vocab = vocab,
        .tokens = tokens,
        .model = .{
            .kind = .unigram,
            .unk_token = if (unk_id) |id| pieces[id] else null,
            .byte_fallback = parsed.trainer.byte_fallback,
            .size = @intCast(parsed.pieces.len),
            .byte_ids = byte_ids,
            .unigram = built,
        },
        .unk_id = unk_id,
        .normalizer = normalizer,
        .decoder = .{ .sequence = try keep.dupe(steps.Decoder, decoders[0..count]) },
        .specials = specials,
    };
}
