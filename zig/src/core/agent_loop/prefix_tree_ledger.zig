//! Live prefix_tree_cow ledger for the serving host's in-flight fills; enabled by TENSORFOLD_PREFIX_TREE.

const std = @import("std");
const ptc = @import("../prefix_tree_cow/root.zig");

const Allocator = std.mem.Allocator;

/// Pool sizing knobs: 4,096 pages x 64 tokens x 4 bytes, 1 MiB of prompt-token storage, plus metadata.
pub const default_pages: u32 = 4096;
pub const default_block_tokens: u32 = 64;
pub const Config = struct {
    total_pages: u32 = default_pages,
    block_tokens: u32 = default_block_tokens,
};

pub const Stats = struct {
    sequences: usize = 0,
    pinned_pages: u32 = 0,
    evictable_pages: u32 = 0,
    free_pages: u32 = 0,
    indexed_blocks: usize = 0,
    evictions: u64 = 0,
    cow_copies: u64 = 0,
    dedup_hits: u64 = 0,
};

/// A request's cache tenant: unsalted shares one zero tenant; salted values mix under the top bit.
pub fn tenantId(cache_salt: ?u64) [8]u8 {
    var out: [8]u8 = undefined;
    const v: u64 = if (cache_salt) |s| v: {
        var key: [8]u8 = undefined;
        std.mem.writeInt(u64, &key, s, .little);
        break :v std.hash.Wyhash.hash(0x6a09e667f3bcc909, &key) | (1 << 63);
    } else 0;
    std.mem.writeInt(u64, &out, v, .little);
    return out;
}

/// Lazily-initialized ledger: every in-flight fill is a sequence, each full prompt block a page.
pub const Ledger = struct {
    gpa: ?Allocator = null,
    config: Config = .{},
    model_digest: [32]u8 = @splat(0),
    tree: ?ptc.PrefixTreeCow = null,

    /// Releases the tree and every sequence it still books (host shutdown or drained ledger).
    pub fn deinit(self: *Ledger) void {
        if (self.tree) |*t| t.deinit();
        self.tree = null;
        self.gpa = null;
    }

    /// Whether the ledger is live: it activates only under an explicit model digest and flag config.
    pub fn live(self: *const Ledger) bool {
        return self.tree != null;
    }

    fn open(self: *Ledger, gpa: Allocator) ?*ptc.PrefixTreeCow {
        if (self.tree) |*t| return t;
        if (self.config.total_pages == 0 or self.config.block_tokens == 0) return null;
        self.tree = ptc.PrefixTreeCow.init(gpa, .{
            .total_pages = self.config.total_pages,
            .block_size = self.config.block_tokens,
            .model_digest = &self.model_digest,
        }) catch return null;
        self.gpa = gpa;
        return &self.tree.?;
    }

    /// Registers a fill's whole prompt under `seq`; a waiter's sequence commits the blocks past its prefix.
    pub fn openFill(self: *Ledger, gpa: Allocator, seq: u64, tenant: *const [8]u8, tokens: []const u32) void {
        const tree = self.open(gpa) orelse return;
        const created = tree.sequencePages(seq) == null;
        if (created) tree.createSequence(seq, tenant) catch return;
        const full = tokens.len / @as(usize, tree.block_size);
        for (tree.sequencePages(seq).?.len..full) |b| {
            const slice = tokens[b * @as(usize, tree.block_size) .. (b + 1) * @as(usize, tree.block_size)];
            _ = tree.commitBlock(seq, slice) catch {
                if (created) tree.releaseSequence(seq) catch {};
                return;
            };
        }
    }

    /// Attaches a queued waiter's prompt as a sequence and reports its content-verified match.
    pub fn attachWaiter(self: *Ledger, gpa: Allocator, seq: u64, tenant: *const [8]u8, tokens: []const u32) ?ptc.PrefixMatch {
        const tree = self.open(gpa) orelse return null;
        if (tree.sequencePages(seq) == null) {
            tree.createSequence(seq, tenant) catch return null;
        }
        return tree.attachPrefix(seq, tokens) catch null;
    }

    /// Leading prompt blocks two live sequences provably share, by equal page ids at a depth.
    pub fn sharedBlocks(self: *const Ledger, a: u64, b: u64) usize {
        const tree = if (self.tree) |*t| t else return 0;
        const pa = tree.sequencePages(a) orelse return 0;
        const pb = tree.sequencePages(b) orelse return 0;
        const n = @min(pa.len, pb.len);
        var i: usize = 0;
        while (i < n and pa[i] == pb[i]) : (i += 1) {}
        return i;
    }

    /// Releases a sequence's pages; a fully drained tree deinitializes so an idle host retains nothing.
    pub fn close(self: *Ledger, seq: u64) void {
        const tree = if (self.tree) |*t| t else return;
        _ = tree.releaseSequence(seq) catch {};
        if (tree.sequences.count() == 0) {
            tree.deinit();
            self.tree = null;
            self.gpa = null;
        }
    }

    /// The pool's live counts, or null while no sequence has ever been tracked.
    pub fn stats(self: *const Ledger) ?Stats {
        const tree = if (self.tree) |*t| t else return null;
        const s = tree.stats();
        return .{
            .sequences = s.active_sequences,
            .pinned_pages = s.pinned_pages,
            .evictable_pages = s.evictable_pages,
            .free_pages = s.free_pages,
            .indexed_blocks = s.indexed_blocks,
            .evictions = s.total_evictions,
            .cow_copies = s.total_cow_copies,
            .dedup_hits = s.total_dedup_hits,
        };
    }
};
