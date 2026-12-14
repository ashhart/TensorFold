//! A served model's owned metadata (#4816): one immutable generation, published with the engine it describes.
const std = @import("std");
const api = @import("engine_api");
const switching_text = @import("model_switch_text.zig");
const Allocator = std.mem.Allocator;

pub const Fields = struct {
    name: []const u8,
    dir: []const u8,
    model_type: []const u8,
    text: switching_text.Identity = .{},
    /// The model-folder hold the cold start takes, kept while this generation serves.
    hold: ?api.originals.Hold = null,
    /// Every id this generation answers to: the startup's `--name` and `--alias`, else just `name`.
    ids: []const []const u8 = &.{},
};

/// The name, folder, family, text identity and folder hold one engine serves with; immutable once published.
pub const Generation = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    name: []const u8 = "",
    dir: []const u8 = "",
    model_type: []const u8 = "",
    text: switching_text.Identity = .{},
    hold: ?api.originals.Hold = null,
    /// The ids this generation answers to; empty: `name` alone.
    known: []const []const u8 = &.{},
    /// The next generation this process published: a link, not an allocation, so publishing can never fail on memory.
    next: ?*Generation = null,
    ids: [1][]const u8 = undefined,

    pub fn create(gpa: Allocator) !*Generation {
        const g = try gpa.create(Generation);
        g.* = .{ .gpa = gpa, .arena = .init(gpa) };
        return g;
    }

    /// Fills an owned copy of `f`; error.OutOfMemory leaves the generation empty but freeable.
    pub fn adopt(g: *Generation, f: Fields) !void {
        const a = g.arena.allocator();
        g.name = try a.dupe(u8, f.name);
        g.dir = try a.dupe(u8, f.dir);
        g.model_type = try a.dupe(u8, f.model_type);
        g.text = .{
            .kind = f.text.kind,
            .template = try a.dupe(u8, f.text.template),
            .eos = try a.dupe(u32, f.text.eos),
            .tokenizer = f.text.tokenizer,
            // a Clef checkpoint's pretokenize regex: a value outside tokenizer.json that changes its tokens
            .extra = try a.dupe(u8, f.text.extra),
            .structure = f.text.structure,
        };
        g.hold = f.hold;
        if (f.ids.len > 0) {
            const known = try a.alloc([]const u8, f.ids.len);
            for (f.ids, known) |id, *slot| slot.* = try a.dupe(u8, id);
            g.known = known;
        }
    }

    pub fn idsOf(g: *Generation) []const []const u8 {
        if (g.known.len > 0) return g.known;
        g.ids[0] = g.name;
        return &g.ids;
    }

    /// Releases the folder hold only when the generation is retired for good, at shutdown.
    pub fn destroy(g: *Generation) void {
        if (g.hold) |h| h.release();
        const gpa = g.gpa;
        g.arena.deinit();
        gpa.destroy(g);
    }
};
