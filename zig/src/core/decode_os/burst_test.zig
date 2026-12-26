//! Streams decoded in bursts on the simulated device, held to serial steps in every bit they leave behind.
const std = @import("std");
const prop = @import("prop");
const cb = @import("control_block.zig");
const host = @import("host.zig");
const sim = @import("sim.zig");

const Allocator = std.mem.Allocator;
const max_prompt = 9;
const max_budget = 60;
const max_streams = 3;
const max_slots = 64;

/// What the cases reached, so a generator that stops exercising the protocol fails the test.
const Seen = struct { phases: [20]usize = @splat(0), branched: usize = 0, retries: usize = 0 };

fn oneOf(comptime T: type, rng: *prop.Rng, from: []const T) T {
    return from[rng.range(usize, 0, from.len - 1)];
}

/// The page arena every stream of a case shares; its pages are handed out in a shuffled order.
const Pages = struct {
    rows: u32,
    arena: []u64,
    free: []u32,

    fn init(gpa: Allocator, rng: *prop.Rng, rows: u32) !Pages {
        const free = try gpa.alloc(u32, max_streams * tableEntries(rows));
        for (free, 0..) |*page, i| page.* = @intCast(i);
        for (free, 0..) |*page, i| {
            const other = &free[rng.range(usize, 0, i)];
            const moved = other.*;
            other.* = page.*;
            page.* = moved;
        }
        const arena = try gpa.alloc(u64, free.len * rows);
        @memset(arena, 0xAAAA_AAAA_AAAA_AAAA);
        return .{ .rows = rows, .arena = arena, .free = free };
    }

    fn take(self: *Pages) !u32 {
        if (self.free.len == 0) return error.ArenaEmpty;
        const last = self.free.len - 1;
        const page = self.free[last];
        self.free = self.free[0..last];
        return page;
    }

    /// Enough entries for the longest stream and every page it may be granted ahead of need.
    fn tableEntries(rows: u32) usize {
        return (max_prompt + max_budget) / rows + 6;
    }
};

/// One stream in flight: the reply it must reproduce, its shared memory, the host's handle and its device.
const Flight = struct {
    gpa: Allocator,
    pages: *Pages,
    case: sim.Case,
    want: sim.Trace,
    drafts: u32,
    block: cb.DecodeControlBlock,
    words: []u32,
    table: []u32,
    granted: u32,
    stream: host.Stream,
    device: sim.Device,
    launch: u24,
    rounds_left: u32,
    got: std.ArrayList(u32),
    last: host.Settled,
    end: cb.Phase,

    fn create(gpa: Allocator, rng: *prop.Rng, pages: *Pages, plant: sim.Plant) !*Flight {
        const prompt = try gpa.alloc(u64, rng.range(usize, 0, max_prompt));
        for (prompt) |*row| row.* = rng.nextU64();
        const stops = try gpa.alloc(u32, rng.range(usize, 0, 2));
        for (stops) |*id| id.* = rng.range(u32, 0, sim.vocab - 1);
        const self = try gpa.create(Flight);
        self.gpa = gpa;
        self.pages = pages;
        self.case = .{
            .model = .{ .salt = rng.nextU64(), .poison = oneOf(u64, rng, &.{ 0, 0, 40, 150 }) },
            .rule = .{ .seed = rng.nextU64(), .temperature = oneOf(f64, rng, &.{ 0, 0.7, 1.3 }) },
            .prompt = prompt,
            .pending = rng.range(u32, 0, sim.vocab - 1),
            .budget = rng.range(u32, 1, max_budget),
            .stops = stops,
        };
        self.want = try sim.serial(gpa, self.case);
        self.drafts = oneOf(u32, rng, &.{ 0, 4, 12, 63 });
        self.words = try gpa.alloc(u32, oneOf(usize, rng, &.{ 2, 8, 16, max_slots }));
        self.table = try gpa.alloc(u32, Pages.tableEntries(pages.rows));
        self.granted = 0;
        self.launch = 0;
        self.rounds_left = 0;
        self.got = .empty;
        self.end = .running;
        self.stream = try host.Stream.open(&self.block, self.words, .{
            .ring_address = @intFromPtr(self.words.ptr),
            .table_address = @intFromPtr(self.table.ptr),
            .seed = self.case.rule.seed,
            .vocab = sim.vocab,
            .page_rows = pages.rows,
            .budget = self.case.budget,
            .burst_rounds = oneOf(u32, rng, &.{ 1, 2, 5, 16 }),
            .window = oneOf(u32, rng, &.{ 1, 4, 16, 64 }),
            .stops = stops,
            .kv_rows = @intCast(prompt.len),
            .pending = self.case.pending,
        });
        self.device = .{
            .block = &self.block,
            .arena = pages.arena,
            .model = self.case.model,
            .rule = .{ .seed = 0, .temperature = self.case.rule.temperature },
            .plant = plant,
        };
        const needed: u32 = @intCast(prompt.len / pages.rows + 1);
        try self.grant(needed + rng.range(u32, 0, 2));
        for (prompt, 0..) |row, i| pages.arena[self.table[i / pages.rows] * pages.rows + i % pages.rows] = row;
        return self;
    }

    /// The host's half of paging: new table entries, written while no launch runs.
    fn grant(self: *Flight, count: u32) !void {
        for (self.table[self.granted..][0..count]) |*entry| entry.* = try self.pages.take();
        self.granted += count;
    }

    /// One move of this stream's host or device; false once the stream is over.
    fn step(self: *Flight, rng: *prop.Rng, seen: *Seen) !bool {
        if (self.rounds_left == 0) {
            if (self.launch != 0 and !try self.settle(seen)) return false;
            if (self.granted * self.pages.rows <= self.block.device.kv_rows) try self.grant(rng.range(u32, 1, 2));
            self.launch = self.stream.arm(self.granted) catch |err| switch (err) {
                error.Cancelled => {
                    self.end = .cancelled;
                    return false;
                },
                else => return err,
            };
            self.rounds_left = self.block.setup.burst_rounds + rng.range(u32, 0, 2);
            return true;
        }
        self.rounds_left -= 1;
        if (rng.boolChance(1, 24)) self.stream.requestYield();
        if (rng.boolChance(1, 400)) self.stream.cancel();
        const draft = self.propose(rng);
        if (self.launch > 1) try self.leftover(&draft);
        try self.device.step(self.gpa, self.launch, &draft);
        const mask = self.block.device.accept_mask;
        if (mask & (mask +% 1) != 0) seen.branched += 1;
        if (rng.boolChance(1, 2)) try self.take(rng.range(usize, 1, 4));
        return true;
    }

    /// Hides the serial reply in a tree of decoys, so kept rows often sit past rejected ones and past their depth.
    fn propose(self: *const Flight, rng: *prop.Rng) sim.Draft {
        const device = &self.block.device;
        const reply = self.want.tokens.items;
        var draft: sim.Draft = .{ .rows = 1 + rng.range(u32, 0, self.drafts) };
        draft.tokens[0] = device.pending;
        const right = rng.range(u64, 1, 7);
        var tip: u32 = 0;
        for (1..draft.rows) |r| {
            const parent = if (rng.boolChance(7, 8)) tip else rng.range(u32, 0, @intCast(r - 1));
            const next = device.emitted + draft.depths[parent];
            const follows = parent == tip and next < reply.len and rng.boolChance(right, 8);
            draft.tokens[r] = if (follows) reply[next] else rng.range(u32, 0, sim.vocab - 1);
            draft.parents[r] = @intCast(parent);
            draft.depths[r] = draft.depths[parent] + 1;
            if (follows) tip = @intCast(r);
        }
        return draft;
    }

    /// A round still encoded for the launch before must leave the block and the ring exactly as they are.
    fn leftover(self: *Flight, draft: *const sim.Draft) !void {
        const block = self.block;
        const words = try self.gpa.dupe(u32, self.words);
        try self.device.step(self.gpa, self.launch - 1, draft);
        if (!std.mem.eql(u8, std.mem.asBytes(&block), std.mem.asBytes(&self.block))) return error.LeftoverRoundRan;
        if (!std.mem.eql(u32, words, self.words)) return error.LeftoverRoundRan;
    }

    fn take(self: *Flight, most: usize) !void {
        var buffer: [max_slots + 1]u32 = undefined;
        const got = try self.stream.drain(buffer[0..most]);
        try self.got.appendSlice(self.gpa, got.tokens);
    }

    /// The launch has completed, so all it published is visible. Returns whether the stream goes on.
    fn settle(self: *Flight, seen: *Seen) !bool {
        try self.take(self.words.len + 1);
        self.last = try self.stream.settle();
        seen.phases[@backingInt(self.last.phase)] += 1;
        if (self.last.phase.resumable()) return true;
        self.end = self.last.phase;
        return false;
    }

    /// Everything the stream left, against serial steps; a cancelled stream holds an exact prefix of them.
    fn compare(self: *const Flight) !void {
        const got = self.got.items;
        const want = self.want.tokens.items;
        if (self.end != .cancelled and (self.end != self.want.end or got.len != want.len)) return error.EndDiffers;
        if (got.len > want.len or !std.mem.eql(u32, got, want[0..got.len])) return error.TokensDiffer;
        const words = std.mem.sliceAsBytes(self.device.words.items);
        if (!std.mem.eql(u8, words, std.mem.sliceAsBytes(self.want.words.items[0..got.len]))) return error.LogitsDiffer;
        const rows = self.case.prompt.len + got.len;
        const pending = if (got.len == 0) self.case.pending else got[got.len - 1];
        if (self.last.kv_rows != rows or self.last.draw_at != rows + 1) return error.CountersDiffer;
        if (self.last.emitted != got.len or self.last.pending != pending) return error.CountersDiffer;
        if ((self.end == .fault) != (self.last.fault == .nonfinite)) return error.FaultDiffers;
        for (self.want.rows.items[0..rows], 0..) |row, i| {
            if ((try self.device.at(i)).* != row) return error.CacheDiffers;
        }
    }
};

/// Decodes one to `most` streams over one arena, their rounds interleaved at random, then compares every stream.
fn decode(rng: *prop.Rng, most: usize, plant: sim.Plant, seen: *Seen) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var pages = try Pages.init(gpa, rng, oneOf(u32, rng, &.{ 1, 2, 3, 4, 8, 256 }));
    const flights = try gpa.alloc(*Flight, rng.range(usize, 1, most));
    for (flights) |*flight| flight.* = try Flight.create(gpa, rng, &pages, plant);
    var live = flights.len;
    while (live > 0) {
        const i = rng.range(usize, 0, live - 1);
        const flight = flights[i];
        if (try flight.step(rng, seen)) continue;
        seen.retries += flight.last.retries;
        live -= 1;
        flights[i] = flights[live];
        flights[live] = flight;
    }
    for (flights) |flight| try flight.compare();
}

const BurstsMatchSerial = struct {
    seen: *Seen,

    pub fn run(self: BurstsMatchSerial, rng: *prop.Rng, _: usize) !void {
        try decode(rng, max_streams, .none, self.seen);
    }
};

test "bursts leave what serial steps leave: tokens, logit words, cache rows, counters and the reason to end" {
    var seen: Seen = .{};
    try prop.check(.{ .cases = 200 }, BurstsMatchSerial{ .seen = &seen });
    for (std.enums.values(cb.Phase)) |phase| {
        if (phase.halted() and seen.phases[@backingInt(phase)] == 0) return error.HaltNeverReached;
    }
    try std.testing.expect(seen.branched > 0 and seen.retries > 0);
}

test "the comparison catches a draw keyed by row, a kept row left in place and an ignored page table" {
    for ([_]sim.Plant{ .draw_keyed_by_row, .accepted_rows_not_moved, .page_table_ignored }) |plant| {
        var seen: Seen = .{};
        var caught: usize = 0;
        for (0..60) |i| {
            var rng = prop.Rng.init(prop.caseSeed(0x5446_4445_434F_4445, i));
            decode(&rng, 1, plant, &seen) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => caught += 1,
            };
        }
        if (caught < 5) return error.PlantedFaultMissed;
    }
}
