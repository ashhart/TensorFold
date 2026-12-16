//! A seeded schedule over concurrent streams on one paged KV pool, guarded on every step and replayed solo.
const std = @import("std");
const guard = @import("kv_sched_guard.zig");
const World = guard.World;
const Stream = guard.Stream;
const StepSlots = guard.StepSlots;

pub const Config = struct {
    seed: u64,
    steps: usize = 10_000,
    streams: u8, // 1 to 16
    slots: u8, // a step's batch slots, 1 to 16
    pages: u32 = 48,
    page_tokens: u32 = 4,
    most_budget: usize = 12, // pages a lifetime first asks for, at most
};

/// A lifetime's operation as it applied, so a solo replay repeats exactly what the schedule did.
pub const Op = union(enum) { open: usize, write: usize, draft: usize, resolve: usize, shrink: usize, keep, grow: usize };

/// What a schedule did, for coverage checks and to compare runs of one seed.
pub const Report = struct {
    steps: usize = 0,
    lifetimes: usize = 0,
    cancels: usize = 0,
    finishes: usize = 0,
    rollbacks: usize = 0,
    rolled_back_pages: usize = 0,
    shrinks: usize = 0,
    grows: usize = 0,
    refused: usize = 0,
    evictions: usize = 0,
    copies: usize = 0,
    keeps: usize = 0,
    most_live: usize = 0,
    most_slots: usize = 0,
    replayed: usize = 0,
    digest: u64 = 0, // every lifetime's committed tokens, in the order lifetimes ended
};

/// A fault planted into a schedule; the guard must name it.
pub const Plant = enum {
    free_duplicate,
    class_free_drift,
    free_lost,
    double_lease,
    cancel_leaks_pages,
    end_skips_finish,
    take_past_promise,
    holder_extra,
    lease_count_drift,
    kept_count_drift,
    table_swap,
    rollback_keeps_page,
    promise_drift,
    cancel_keeps_promise,
    committed_flip,
    kept_overwrite,
    slot_twice,
    slot_orphan,
    slot_leak,
    commit_reorder,

    pub fn expected(f: Plant) guard.Fault {
        return switch (f) {
            .free_duplicate, .class_free_drift => error.FreeListCorrupt,
            .free_lost => error.Conservation,
            .double_lease => error.DoubleLeased,
            .cancel_leaks_pages, .end_skips_finish => error.LeakedPage,
            .holder_extra, .lease_count_drift, .kept_count_drift => error.HolderMismatch,
            .table_swap, .rollback_keeps_page => error.OwnershipMismatch,
            .promise_drift, .cancel_keeps_promise, .take_past_promise => error.PromiseDrift,
            .committed_flip => error.CommittedMismatch,
            .kept_overwrite => error.KeptPageChanged,
            .slot_twice => error.SlotDoubleLeased,
            .slot_orphan => error.SlotOrphan,
            .slot_leak => error.SlotLeaked,
            .commit_reorder => error.SerialMismatch,
        };
    }
};

const Life = struct {
    lifetime: u64,
    ops: std.ArrayList(Op) = .empty,
    committed: std.ArrayList(u64) = .empty, // read back through its lease as it ended
};

const Run = struct {
    gpa: std.mem.Allocator,
    cfg: Config,
    w: World,
    streams: [StepSlots.most]Stream = @splat(.{}),
    life: [StepSlots.most]usize = @splat(0),
    lives: std.ArrayList(Life) = .empty,
    slots: StepSlots,
    rng: std.Random.DefaultPrng,
    r: Report = .{},
    plant: ?Plant,
    from: usize,
    planted: bool = false,
    hash: std.hash.Wyhash = .init(0),

    fn deinit(sched: *Run) void {
        for (&sched.streams) |*s| s.deinit(sched.gpa);
        for (sched.lives.items) |*l| {
            l.ops.deinit(sched.gpa);
            l.committed.deinit(sched.gpa);
        }
        sched.lives.deinit(sched.gpa);
        sched.w.deinit();
    }

    fn below(sched: *Run, n: usize) usize {
        return sched.rng.random().uintLessThan(usize, n);
    }

    fn check(sched: *Run, phase: guard.Phase) guard.Fault!void {
        const c = try guard.check(&sched.w, sched.streams[0..sched.cfg.streams], &sched.slots, phase);
        std.debug.assert(c.free + c.leased + c.reserved == c.total);
    }

    fn log(sched: *Run, i: usize, op: Op) guard.Error!void {
        try sched.lives.items[sched.life[i]].ops.append(sched.gpa, op);
    }

    fn open(sched: *Run, i: u8) guard.Error!bool {
        const budget = 1 + sched.below(sched.cfg.most_budget);
        const lifetime: u64 = sched.lives.items.len + 1;
        const s = &sched.streams[i];
        if (!s.open(&sched.w, lifetime, budget)) {
            sched.r.evictions += @intFromBool(sched.w.evictOldest());
            if (!s.open(&sched.w, lifetime, budget)) {
                s.* = .{};
                sched.r.refused += 1;
                return false;
            }
        }
        sched.life[i] = sched.lives.items.len;
        try sched.lives.append(sched.gpa, .{ .lifetime = lifetime });
        try sched.log(i, .{ .open = budget });
        sched.r.lifetimes += 1;
        return true;
    }

    /// The lifetime ends: its committed KV read back through its lease is what a solo replay must reproduce.
    fn end(sched: *Run, i: u8, cancelled: bool, release_slot: bool) guard.Error!void {
        const s = &sched.streams[i];
        const l = &sched.lives.items[sched.life[i]];
        try l.committed.resize(sched.gpa, s.committed.items.len);
        s.readBack(&sched.w, l.committed.items);
        sched.hash.update(std.mem.sliceAsBytes(l.committed.items));
        sched.r.copies += s.copies;
        s.end(&sched.w);
        if (release_slot) sched.slots.release(i);
        if (cancelled) sched.r.cancels += 1 else sched.r.finishes += 1;
    }

    fn grow(sched: *Run, i: u8, extra: usize) guard.Error!bool {
        if (!sched.streams[i].grow(&sched.w, extra)) {
            sched.r.evictions += @intFromBool(sched.w.evictOldest());
            if (!sched.streams[i].grow(&sched.w, extra)) return false;
        }
        try sched.log(i, .{ .grow = extra });
        sched.r.grows += 1;
        return true;
    }

    /// One operation for the live stream in a slot, chosen by the seed.
    fn step(sched: *Run, i: u8) guard.Error!void {
        const s = &sched.streams[i];
        const pt = sched.cfg.page_tokens;
        const roll = sched.below(100);
        if (roll < 40 or (roll < 70 and s.spec.items.len == 0)) {
            if (s.spec.items.len != 0) return sched.resolve(i);
            const drafted = roll >= 40;
            const k = 1 + sched.below(if (drafted) 4 else 2 * pt);
            if (try s.write(&sched.w, k, drafted)) return sched.log(i, if (drafted) .{ .draft = k } else .{ .write = k });
            if (sched.w.evictOldest()) {
                sched.r.evictions += 1;
                if (try s.write(&sched.w, k, drafted)) return sched.log(i, if (drafted) .{ .draft = k } else .{ .write = k });
            }
            const need = sched.w.pagesFor(s.tokens() + k);
            if (need > s.budget and try sched.grow(i, need - s.budget)) {
                if (try s.write(&sched.w, k, drafted)) return sched.log(i, if (drafted) .{ .draft = k } else .{ .write = k });
            }
            return sched.end(i, false, true);
        }
        if (roll < 70) return sched.resolve(i);
        if (roll < 78) {
            if (s.spec.items.len != 0) return sched.resolve(i);
            const d = s.droppable(&sched.w, 1 + sched.below(2 * pt));
            s.shrink(&sched.w, d);
            sched.r.shrinks += 1;
            return sched.log(i, .{ .shrink = d });
        }
        if (roll < 85) {
            try s.keepFull(&sched.w);
            sched.r.keeps += 1;
            return sched.log(i, .keep);
        }
        if (roll < 90) {
            _ = try sched.grow(i, 1 + sched.below(3));
            return;
        }
        if (roll < 95) {
            sched.r.evictions += @intFromBool(sched.w.evictOldest());
            return;
        }
        return sched.end(i, true, true);
    }

    fn resolve(sched: *Run, i: u8) guard.Error!void {
        const s = &sched.streams[i];
        const drafts = s.spec.items.len;
        const accept = sched.below(drafts + 1);
        const before = s.ids.items.len;
        try s.resolve(&sched.w, accept);
        sched.r.rollbacks += @intFromBool(accept < drafts);
        sched.r.rolled_back_pages += before - s.ids.items.len;
        return sched.log(i, .{ .resolve = accept });
    }

    /// The schedule: each step leases slots to a seeded subset of streams, runs one operation each, gives slots back.
    fn go(sched: *Run) guard.Error!void {
        const n = sched.cfg.streams;
        while (sched.r.steps < sched.cfg.steps) {
            for (0..n) |i| if (!sched.streams[i].live and sched.below(2) == 0 and sched.r.steps < sched.cfg.steps) {
                _ = try sched.open(@intCast(i));
                sched.r.steps += 1;
                try sched.maybePlant();
                try sched.check(.between);
            };
            const first = sched.below(n);
            for (0..n) |j| {
                const i: u8 = @intCast((first + j) % n);
                if (sched.streams[i].live and sched.below(4) != 0) _ = sched.slots.lease(i);
            }
            var leased: usize = 0;
            for (sched.slots.owner[0..sched.slots.n]) |o| leased += @intFromBool(o != null);
            sched.r.most_slots = @max(sched.r.most_slots, leased);
            try sched.check(.in_step);
            var k: usize = 0;
            while (k < sched.slots.n and sched.r.steps < sched.cfg.steps) : (k += 1) {
                const i = sched.slots.owner[k] orelse continue;
                try sched.step(i);
                sched.r.steps += 1;
                try sched.maybePlant();
                try sched.check(.in_step);
                var live: usize = 0;
                for (sched.streams[0..n]) |*s| live += @intFromBool(s.live);
                sched.r.most_live = @max(sched.r.most_live, live);
            }
            const leak = sched.plant == .slot_leak and !sched.planted and sched.r.steps >= sched.from and held(&sched.slots);
            if (leak) sched.planted = true else sched.slots.releaseAll();
            try sched.check(.between);
        }
        for (0..n) |i| if (sched.streams[i].live) try sched.end(@intCast(i), false, false);
        sched.r.evictions += sched.w.kept.count();
        sched.w.evictAll();
        try sched.check(.between); // nothing live or kept: every page free, nothing promised
        sched.r.digest = sched.hash.final();
    }

    fn maybePlant(sched: *Run) guard.Error!void {
        const f = sched.plant orelse return;
        if (sched.planted or sched.r.steps < sched.from) return;
        sched.planted = try plantNow(sched, f);
    }

    /// Every finished lifetime again, alone on a fresh pool of the same size: its committed KV must match.
    fn replay(sched: *Run) guard.Error!void {
        for (sched.lives.items) |*l| {
            var w = try World.init(sched.gpa, sched.cfg.pages, sched.cfg.page_tokens);
            defer w.deinit();
            var one = [1]Stream{.{}};
            defer one[0].deinit(sched.gpa);
            const s = &one[0];
            const none: StepSlots = .{ .n = 0 };
            for (l.ops.items) |op| {
                switch (op) {
                    .open => |b| if (!s.open(&w, l.lifetime, b)) return error.SerialMismatch,
                    .write, .draft => |k| if (!try s.write(&w, k, op == .draft)) {
                        w.evictAll();
                        if (!try s.write(&w, k, op == .draft)) return error.SerialMismatch;
                    },
                    .resolve => |a| try s.resolve(&w, a),
                    .shrink => |d| {
                        if (s.droppable(&w, d) != d) w.evictAll(); // the store's pages are not the stream's KV
                        s.shrink(&w, d);
                    },
                    .keep => try s.keepFull(&w),
                    .grow => |e| if (!s.grow(&w, e)) {
                        w.evictAll();
                        if (!s.grow(&w, e)) return error.SerialMismatch;
                    },
                }
                _ = try guard.check(&w, &one, &none, .between);
            }
            const solo = try sched.gpa.alloc(u64, s.committed.items.len);
            defer sched.gpa.free(solo);
            s.readBack(&w, solo);
            if (!std.mem.eql(u64, solo, l.committed.items)) return error.SerialMismatch;
            s.end(&w);
            w.evictAll();
            if (!w.pool.idle()) return error.LeakedPage;
            sched.r.replayed += 1;
        }
    }
};

/// A seeded schedule, guarded every step, then each lifetime solo; `plant` goes in at the first fit step from `from`.
pub fn run(gpa: std.mem.Allocator, cfg: Config, plant: ?Plant, from: usize) guard.Error!Report {
    if (cfg.streams == 0 or cfg.streams > StepSlots.most or cfg.slots == 0 or cfg.slots > StepSlots.most) return error.BadConfig;
    if (cfg.most_budget == 0 or cfg.most_budget > cfg.pages) return error.BadConfig;
    var r: Run = .{
        .gpa = gpa,
        .cfg = cfg,
        .w = try World.init(gpa, cfg.pages, cfg.page_tokens),
        .slots = .{ .n = cfg.slots },
        .rng = .init(cfg.seed),
        .plant = plant,
        .from = from,
    };
    defer r.deinit();
    try r.go();
    try r.replay();
    if (plant != null and !r.planted) return error.BadConfig;
    return r.r;
}

/// Plants `f` if the schedule's state allows it now; true once it is in.
fn plantNow(sched: *Run, f: Plant) guard.Error!bool {
    const w = &sched.w;
    const p = &w.pool;
    const n = sched.cfg.streams;
    const streams = sched.streams[0..n];
    switch (f) {
        .free_duplicate => {
            const s = firstWith(streams, 1) orelse return false;
            if (p.nfree == p.total()) return false;
            p.free[p.nfree] = s.ids.items[0];
            p.nfree += 1;
            p.cfree[0] += 1;
        },
        .class_free_drift => p.cfree[0] += 1,
        .free_lost => {
            if (p.nfree == 0) return false;
            p.nfree -= 1;
            p.cfree[0] -= 1;
        },
        .double_lease => {
            const a = firstWith(streams, 1) orelse return false;
            for (streams) |*b| if (b.live and b != a) {
                try b.lease.ids.append(sched.gpa, a.ids.items[0]);
                try b.ids.append(sched.gpa, a.ids.items[0]);
                return true;
            };
            return false;
        },
        .cancel_leaks_pages => {
            for (streams, 0..) |*s, i| if (s.live and s.ids.items.len > 0 and !anyKept(w, s)) {
                p.unpromise(&s.lease);
                s.deinit(sched.gpa);
                sched.slots.release(@intCast(i));
                return true;
            };
            return false;
        },
        .end_skips_finish => {
            for (streams) |*s| if (s.live and s.ids.items.len == 0 and s.lease.promised > 0) {
                s.live = false;
                sched.slots.release(@intCast(s - streams.ptr));
                return true;
            };
            return false;
        },
        .take_past_promise => {
            const s = firstWith(streams, 0) orelse return false;
            if (p.nfree == 0) return false;
            p.nfree -= 1;
            p.cfree[0] -= 1;
            const id = p.free[p.nfree];
            p.refs[id] = 1;
            p.leased[id] = 1;
            p.nleased += 1;
            try s.lease.ids.append(sched.gpa, id);
            try s.ids.append(sched.gpa, id);
        },
        .holder_extra => p.refs[(firstWith(streams, 1) orelse return false).ids.items[0]] += 1,
        .lease_count_drift => p.nleased += 1,
        .kept_count_drift => p.nkept += 1,
        .table_swap => {
            const s = firstWith(streams, 2) orelse return false;
            std.mem.swap(u32, &s.lease.ids.items[0], &s.lease.ids.items[1]);
        },
        .rollback_keeps_page => {
            for (streams) |*s| if (s.live and s.lease.promised > 0) {
                try s.ids.append(sched.gpa, p.take(&s.lease) catch return false);
                return true;
            };
            return false;
        },
        .promise_drift => (firstWith(streams, 0) orelse return false).lease.promised += 1,
        .cancel_keeps_promise => {
            for (streams, 0..) |*s, i| if (s.live and s.lease.promised > 0) {
                for (s.lease.ids.items) |id| p.unlease(id);
                s.deinit(sched.gpa);
                sched.slots.release(@intCast(i));
                return true;
            };
            return false;
        },
        .committed_flip => {
            for (streams) |*s| if (s.live and s.committed.items.len > 0 and !w.kept.contains(s.ids.items[0])) {
                w.page(s.ids.items[0])[0] ^= 1;
                return true;
            };
            return false;
        },
        .kept_overwrite => {
            if (w.kept.count() == 0) return false;
            w.page(w.kept.keys()[0])[0] ^= 1;
        },
        .slot_twice => {
            const owners = sched.slots.owner[0..sched.slots.n];
            const at = for (owners, 0..) |o, k| (if (o != null) break k) else return false;
            for (owners) |*o| if (o.* == null) {
                o.* = owners[at];
                return true;
            };
            return false;
        },
        .slot_orphan => {
            for (sched.slots.owner[0..sched.slots.n]) |o| if (o) |i| if (sched.streams[i].live) {
                try sched.end(i, true, false);
                return true;
            };
            return false;
        },
        .slot_leak => return false, // planted at a step's end, in `go`
        .commit_reorder => {
            for (streams) |*s| if (s.live and s.committed.items.len >= 2 and !w.kept.contains(s.ids.items[0])) {
                const c = s.committed.items;
                if (s.ids.items.len == 0 or w.page_tokens < 2 or c[0] == c[1]) continue;
                std.mem.swap(u64, &c[0], &c[1]);
                const pg = w.page(s.ids.items[0]);
                std.mem.swap(u64, &pg[0], &pg[1]);
                return true;
            };
            return false;
        },
    }
    return true;
}

fn held(t: *const StepSlots) bool {
    for (t.owner[0..t.n]) |o| if (o != null) return true;
    return false;
}

fn firstWith(streams: []Stream, pages: usize) ?*Stream {
    for (streams) |*s| if (s.live and s.ids.items.len >= pages) return s;
    return null;
}

fn anyKept(w: *const World, s: *const Stream) bool {
    for (s.ids.items) |id| if (w.kept.contains(id)) return true;
    return false;
}
