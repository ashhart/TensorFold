//! Opt-in async PLE row staging: two row tables filled off the encode thread, each fenced by its generation.
const std = @import("std");
const rows = @import("rows.zig");

/// idle: free, last rows reusable; staging: being filled; ready, failed: awaiting the consumer; reading: lent to it.
pub const State = enum { idle, staging, ready, failed, reading };

pub const Stats = struct { staged: usize = 0, reused: usize = 0, waits: usize = 0, cancelled: usize = 0 };

pub fn Ring(comptime Source: type) type {
    return struct {
        const Self = @This();

        pub const Slot = struct {
            table: rows.Table,
            ids: []u32, // the request it holds, copied: `count` ids
            count: usize = 0,
            gen: u64 = 0,
            ticket: u64 = 0, // its stage instance, new on every stage: a rolled-back gen staged again is another one
            state: State = .idle,
            queued: bool = false,
            cancelled: bool = false,
            failure: ?anyerror = null,
        };

        gpa: std.mem.Allocator,
        io: std.Io,
        source: Source,
        slots: [2]Slot,
        mutex: std.Io.Mutex = .init,
        changed: std.Io.Condition = .init,
        stopping: bool = false,
        tickets: u64 = 0,
        worker: std.Thread = undefined,
        stats: Stats = .{},

        /// Two tables over the caller's two slab sets (its ping and pong buffers) and the one worker that fills them.
        pub fn create(gpa: std.mem.Allocator, io: std.Io, source: Source, shards: []const rows.Shard, maximum: usize, slabs: [2][3][]u8) !*Self {
            const s = try gpa.create(Self);
            errdefer gpa.destroy(s);
            var made: usize = 0;
            errdefer for (s.slots[0..made]) |*slot| {
                slot.table.deinit();
                gpa.free(slot.ids);
            };
            s.* = .{ .gpa = gpa, .io = io, .source = source, .slots = undefined };
            for (&s.slots, slabs) |*slot, set| {
                var table = try rows.Table.init(gpa, shards, maximum, set);
                errdefer table.deinit();
                slot.* = .{ .table = table, .ids = try gpa.alloc(u32, maximum) };
                made += 1;
            }
            s.worker = try std.Thread.spawn(.{}, work, .{s});
            return s;
        }

        /// Stops the worker after any read in flight, joins it and frees both tables.
        pub fn destroy(s: *Self) void {
            s.mutex.lockUncancelable(s.io);
            s.stopping = true;
            s.changed.broadcast(s.io);
            s.mutex.unlock(s.io);
            s.worker.join();
            for (&s.slots) |*slot| {
                slot.table.deinit();
                s.gpa.free(slot.ids);
            }
            s.gpa.destroy(s);
        }

        /// Queues `gen`'s rows and returns at once: a free slot holding these exact ids is reused unread.
        pub fn stage(s: *Self, gen: u64, ids: []const u32) !void {
            if (gen == 0) return error.InvalidGeneration;
            if (ids.len == 0 or ids.len > s.slots[0].ids.len) return error.InvalidRowCount;
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            for (s.slots) |slot| if (slot.state != .idle and slot.gen == gen) return error.GenerationStaged;
            for (&s.slots) |*slot| if (slot.state == .idle and std.mem.eql(u32, slot.ids[0..slot.count], ids)) {
                slot.gen = gen;
                slot.ticket = s.issue();
                slot.state = .ready;
                s.stats.reused += 1;
                s.changed.broadcast(s.io);
                return;
            };
            const free = for (&s.slots) |*slot| {
                if (slot.state == .idle) break slot;
            } else return error.RingFull; // never a wait: the encode thread must not block on its own release
            @memcpy(free.ids[0..ids.len], ids);
            free.count = ids.len;
            free.gen = gen;
            free.ticket = s.issue();
            free.state = .staging;
            free.queued = true;
            free.cancelled = false;
            free.failure = null;
            s.changed.broadcast(s.io);
        }

        /// Waits for `gen`'s fence and lends its table to this caller alone: the synchronous gather's bytes or error.
        pub fn acquire(s: *Self, gen: u64) !*const rows.Table {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            const slot = s.pending(gen) orelse return error.NotStaged;
            const ticket = slot.ticket; // the stage instance this caller waits on, whatever the slot holds later
            if (slot.state == .staging) s.stats.waits += 1;
            while (slot.ticket == ticket and slot.state == .staging and !slot.cancelled) s.changed.waitUncancelable(s.io, &s.mutex);
            if (slot.ticket != ticket or slot.gen != gen or slot.cancelled) return error.NotStaged; // rolled back
            switch (slot.state) {
                .ready => {
                    slot.state = .reading; // the one lend: another waiter on this fence then finds it taken
                    return &slot.table;
                },
                .failed => {
                    const failure = slot.failure.?;
                    forget(slot);
                    s.changed.broadcast(s.io);
                    return failure;
                },
                else => return error.NotStaged,
            }
        }

        /// Ends the consumer's use of `gen`, once the GPU work that reads it has completed; its rows stay reusable.
        pub fn release(s: *Self, gen: u64) !void {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            for (&s.slots) |*slot| if (slot.state == .reading and slot.gen == gen) {
                slot.state = .idle;
                slot.gen = 0;
                s.changed.broadcast(s.io);
                return;
            };
            return error.NotHeld;
        }

        /// Rollback or cancel: pending generations after `keep` are dropped; a lent slot stays until released.
        pub fn rollback(s: *Self, keep: u64) void {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            for (&s.slots) |*slot| if (slot.gen > keep) switch (slot.state) {
                .ready, .failed => forget(slot),
                .staging => slot.cancelled = true, // the read in flight lands in its own slot and is discarded
                .idle, .reading => {},
            };
            s.changed.broadcast(s.io);
        }

        /// Cache eviction: no later request reuses rows staged before it, and nothing pending survives it.
        pub fn evict(s: *Self) void {
            s.rollback(0);
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            for (&s.slots) |*slot| if (slot.state == .idle or slot.state == .reading) {
                slot.count = 0; // a lent table stays readable: only its reuse is withdrawn
            };
        }

        /// Blocks until no read is queued or in flight: a caller that must not race the worker (tests, teardown).
        pub fn settle(s: *Self) void {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            while (s.slots[0].state == .staging or s.slots[1].state == .staging) s.changed.waitUncancelable(s.io, &s.mutex);
        }

        fn pending(s: *Self, gen: u64) ?*Slot {
            for (&s.slots) |*slot| if (slot.gen == gen and !slot.cancelled and (slot.state == .staging or slot.state == .ready or slot.state == .failed)) return slot;
            return null;
        }

        fn issue(s: *Self) u64 {
            s.tickets += 1;
            return s.tickets;
        }

        fn forget(slot: *Slot) void {
            slot.state = .idle;
            slot.gen = 0;
            slot.count = 0;
            slot.failure = null;
        }

        fn next(s: *Self) ?*Slot {
            var best: ?*Slot = null;
            for (&s.slots) |*slot| if (slot.queued) {
                if (best == null or slot.gen < best.?.gen) best = slot;
            };
            return best;
        }

        fn work(s: *Self) void {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            while (true) {
                const slot = s.next() orelse {
                    if (s.stopping) return;
                    s.changed.waitUncancelable(s.io, &s.mutex);
                    continue;
                };
                slot.queued = false;
                const ids = slot.ids[0..slot.count];
                const stopping = s.stopping;
                s.mutex.unlock(s.io); // only this thread writes a staging slot, and no one reads it
                const result = if (stopping) error.Stopping else slot.table.gather(s.source, ids);
                s.mutex.lockUncancelable(s.io);
                if (slot.cancelled or s.stopping) {
                    slot.cancelled = false;
                    forget(slot);
                    s.stats.cancelled += 1;
                } else if (result) |_| {
                    slot.state = .ready;
                    s.stats.staged += 1;
                } else |err| {
                    slot.state = .failed;
                    slot.failure = err;
                    slot.count = 0;
                }
                s.changed.broadcast(s.io);
            }
        }
    };
}
