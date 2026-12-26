//! A toy paged model and the device stages of a round, so tests can hold a burst to the serial loop bit for bit.
const std = @import("std");
const sampling = @import("sampling");
const cb = @import("control_block.zig");
const ring = @import("ring.zig");
const round = @import("round.zig");
const tree_round = @import("../tree_round.zig");

const Allocator = std.mem.Allocator;
const max_rows = tree_round.max_rows;

pub const vocab = 24;
pub const Words = [vocab]u16;

/// BF16 logits hashed from every cached row, near flat so that a misplaced row or a mistimed draw shows at once.
pub const Model = struct {
    salt: u64,
    /// One cached row in this many has a nonfinite logit; zero for none.
    poison: u64 = 0,

    fn cached(context: u64, token: u32, position: u64) u64 {
        return sampling.mix(context ^ (position *% 0x9E3779B97F4A7C15) ^ (@as(u64, token) << 40));
    }

    fn seen(context: u64, row: u64) u64 {
        return sampling.mix((context ^ row) +% 0x632BE59BD9B4E019);
    }

    fn logits(self: Model, context: u64, row: u64) Words {
        var words: Words = undefined;
        for (&words, 0..) |*word, id| {
            const h = sampling.mix(context +% row *% 3 +% id);
            const sign: u16 = @truncate((h >> 63) << 15);
            const size: u16 = @truncate(((120 + (h >> 8) % 7) << 7) | ((h & 7) << 4));
            word.* = if ((h >> 16) & 15 == 0) sign else sign | size;
        }
        const nonfinite = [_]u16{ 0x7fc0, 0x7f80, 0xff80 };
        const poisoned = self.poison != 0 and sampling.mix(row) % self.poison == 0;
        if (poisoned) words[row % vocab] = nonfinite[row % nonfinite.len];
        return words;
    }
};

/// What the host loop samples with: the production draw over one row, greedy at temperature zero.
fn draw(gpa: Allocator, words: *const Words, position: u64, rule: sampling.Sampling) !u32 {
    var values: [vocab]f64 = undefined;
    var ids: [vocab]u64 = undefined;
    for (words, &values, &ids, 0..) |word, *value, *id, i| {
        value.* = @as(f32, @bitCast(@as(u32, word) << 16));
        id.* = i;
    }
    return @intCast(try sampling.choose(gpa, &values, &ids, position, rule));
}

/// The device's pick stage: the BF16 argmax also finds nonfinite rows, and a sampled row draws by its position.
fn pick(gpa: Allocator, words: *const Words, position: u64, rule: sampling.Sampling) !tree_round.Pick {
    const greedy = tree_round.rowArgmax(words);
    if (greedy.nonfinite != 0 or rule.temperature <= 0) return greedy;
    return .{ .token = try draw(gpa, words, position, rule) };
}

pub const Case = struct {
    model: Model,
    rule: sampling.Sampling,
    /// Rows the prompt left in the cache; `pending` is the token after them.
    prompt: []const u64,
    pending: u32,
    budget: u32,
    stops: []const u32,
};

/// Everything a stream leaves behind: its tokens, the logit words behind each, its cache and why it ended.
pub const Trace = struct {
    tokens: std.ArrayList(u32) = .empty,
    words: std.ArrayList(Words) = .empty,
    rows: std.ArrayList(u64) = .empty,
    end: cb.Phase = .running,
};

/// The reference: serial host steps over a flat cache, one token in and one out, a stop token before the length.
pub fn serial(gpa: Allocator, case: Case) !Trace {
    var trace: Trace = .{};
    try trace.rows.appendSlice(gpa, case.prompt);
    var pending = case.pending;
    while (trace.end == .running) {
        var context = case.model.salt;
        for (trace.rows.items) |row| context = Model.seen(context, row);
        const row = Model.cached(context, pending, trace.rows.items.len);
        const words = case.model.logits(context, row);
        for (words) |word| if (word & 0x7f80 == 0x7f80) {
            trace.end = .fault;
            return trace;
        };
        try trace.rows.append(gpa, row);
        pending = try draw(gpa, &words, trace.rows.items.len, case.rule);
        try trace.words.append(gpa, words);
        try trace.tokens.append(gpa, pending);
        if (std.mem.indexOfScalar(u32, case.stops, pending) != null) {
            trace.end = .eos;
        } else if (trace.tokens.items.len == case.budget) trace.end = .length;
    }
    return trace;
}

/// One round's draft tree: row 0 is the pending token and a parent precedes its children, so any prefix is a tree.
pub const Draft = struct {
    rows: u32 = 1,
    tokens: [max_rows]u32 = @splat(0),
    parents: [max_rows]i32 = @splat(-1),
    depths: [max_rows]u32 = @splat(0),
};

/// Faults to plant in the device, each of which the comparison with the serial loop has to catch.
pub const Plant = enum { none, draw_keyed_by_row, accepted_rows_not_moved, page_table_ignored };

/// One stream's device: a cache reached only through the block's page table, and the stages of a round.
pub const Device = struct {
    block: *cb.DecodeControlBlock,
    arena: []u64,
    model: Model,
    /// Its seed is unused: the key comes from the block.
    rule: sampling.Sampling,
    words: std.ArrayList(Words) = .empty,
    plant: Plant = .none,

    /// The cached row at `position`, found as a kernel finds it: the table's page id, then the row in that page.
    pub fn at(self: *const Device, position: u64) !*u64 {
        const setup = &self.block.setup;
        const entry = position / setup.page_rows;
        if (entry >= setup.kv_pages) return error.RowOutsideGrant;
        const table: [*]const u32 = @ptrFromInt(setup.kv_table);
        const page: u64 = if (self.plant == .page_table_ignored) entry else table[entry];
        return &self.arena[page * setup.page_rows + position % setup.page_rows];
    }

    /// One encoded round: gate, forward, pick, verify, commit, then close the gaps between accepted rows.
    pub fn step(self: *Device, gpa: Allocator, launch: u24, draft: *const Draft) !void {
        const b = self.block;
        const slots: ring.Slots = .{ .words = @as([*]u32, @ptrFromInt(b.setup.ring))[0..b.setup.ring_slots] };
        const rows = round.open(&b.setup, &b.device, &b.host, launch, draft.rows, slots);
        if (rows == 0) return;
        const base: u64 = b.device.kv_rows;
        var contexts: [max_rows]u64 = undefined;
        var words: [max_rows]Words = undefined;
        var picks: [max_rows]tree_round.Pick = undefined;
        var rule = self.rule;
        rule.seed = b.setup.seed;
        contexts[0] = self.model.salt;
        for (0..base) |i| contexts[0] = Model.seen(contexts[0], (try self.at(i)).*);
        for (0..rows) |r| {
            if (r > 0) {
                const parent: usize = @intCast(draft.parents[r]);
                contexts[r] = Model.seen(contexts[parent], (try self.at(base + parent)).*);
            }
            const row = Model.cached(contexts[r], draft.tokens[r], base + draft.depths[r]);
            (try self.at(base + r)).* = row;
            words[r] = self.model.logits(contexts[r], row);
            const offset = if (self.plant == .draw_keyed_by_row) r else draft.depths[r];
            picks[r] = try pick(gpa, &words[r], b.device.draw_at + offset, rule);
        }
        const tokens = draft.tokens[0..rows];
        const parents = draft.parents[0..rows];
        const stops = b.setup.stops[0..b.setup.stop_count];
        const verdict = try tree_round.oracle(b.device.round, tokens, parents, picks[0..rows], stops);
        round.commit(&b.setup, &b.device, launch, &verdict, slots);
        var accepted = b.device.accept_mask;
        // The commit has moved `kv_rows` past the kept rows, so this stage counts back to the round's first row.
        const first: u64 = b.device.kv_rows - @popCount(accepted);
        var to = first;
        while (accepted != 0) : (accepted &= accepted - 1) {
            const r: usize = @ctz(accepted);
            if (self.plant != .accepted_rows_not_moved) (try self.at(to)).* = (try self.at(first + r)).*;
            try self.words.append(gpa, words[r]);
            to += 1;
        }
    }
};
