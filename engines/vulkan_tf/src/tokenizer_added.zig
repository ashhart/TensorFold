//! Added-token lookup for encode: one hash probe per distinct token length, longest first, instead of a full scan.
const std = @import("std");
const SpecialToken = @import("tokenizer.zig").SpecialToken;

pub const AddedIndex = struct {
    by_content: std.StringHashMapUnmanaged(u32) = .empty,
    lens: std.ArrayList(usize) = .empty,

    /// `specials` must already be in match-priority order; the first token with a given content keeps its id.
    pub fn build(a: std.mem.Allocator, specials: []const SpecialToken) !AddedIndex {
        var self: AddedIndex = .{};
        errdefer self.deinit(a);
        for (specials) |sp| {
            if (sp.content.len == 0) continue;
            const gop = try self.by_content.getOrPut(a, sp.content);
            if (!gop.found_existing) gop.value_ptr.* = sp.id;
            if (std.mem.indexOfScalar(usize, self.lens.items, sp.content.len) == null) {
                try self.lens.append(a, sp.content.len);
            }
        }
        std.mem.sort(usize, self.lens.items, {}, std.sort.desc(usize));
        return self;
    }

    pub fn deinit(self: *AddedIndex, a: std.mem.Allocator) void {
        self.by_content.deinit(a);
        self.lens.deinit(a);
    }

    /// The longest non-empty added token that `rest` starts with; byte lengths, so multi-byte UTF-8 needs no care.
    pub fn match(self: *const AddedIndex, rest: []const u8) ?SpecialToken {
        for (self.lens.items) |len| {
            if (len > rest.len) continue;
            if (self.by_content.getEntry(rest[0..len])) |e| return .{ .content = e.key_ptr.*, .id = e.value_ptr.* };
        }
        return null;
    }
};
