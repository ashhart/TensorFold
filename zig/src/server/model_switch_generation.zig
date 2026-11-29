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
        };
        g.hold = f.hold;
    }

    pub fn idsOf(g: *Generation) []const []const u8 {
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
