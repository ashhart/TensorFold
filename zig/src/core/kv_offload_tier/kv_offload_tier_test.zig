const std = @import("std");
const testing = std.testing;
const api = @import("root.zig");

fn makeDigest(seed: u8) api.Digest {
    var out: api.Digest = undefined;
    for (&out, 0..) |*b, i| b.* = @intCast((@as(usize, seed) * 37 + i * 19 + 5) & 0xff);
    return out;
}

fn sampleKeySpec(page_index: u32, dtype: api.KvDtype) api.KeySpec {
    const rope = api.hashRopeConfig(.{
        .rope_theta_bits = @bitCast(@as(f64, 1_000_000.0)),
        .rope_scale_bits = @bitCast(@as(f64, 1.0)),
        .rope_dim = 128,
        .yarn_factor_bits = 0,
        .sliding_window = 0,
    });
    const salt = api.derivePageSalt(.{
        .layer_index = 4,
        .page_index = page_index,
        .num_kv_heads = 8,
        .head_dim = 128,
        .page_tokens = 16,
    });
    const tokens = [_]u32{ 101, 202, 303 + page_index, 404 };
    const prefix = api.hashTokenPrefix(api.root_prefix_hash, &tokens);
    return .{
        .model_weight_sha256 = makeDigest(11),
        .rope_config_hash = rope,
        .kv_dtype = dtype,
        .page_salt = salt,
        .token_prefix_hash = prefix,
    };
}

fn sampleKey(page_index: u32) api.SpillKey {
    return api.deriveSpillKey(sampleKeySpec(page_index, .bf16));
}

test "cryptographic spill key has 1-bit sensitivity across all five binding fields" {
    const base_spec = sampleKeySpec(0, .bf16);
    const base_key = api.deriveSpillKey(base_spec);
    try testing.expectEqualSlices(u8, &base_key, &api.deriveSpillKey(base_spec));

    const hex = api.formatHex(base_key);
    const parsed = try api.parseHex(&hex);
    try testing.expectEqualSlices(u8, &base_key, &parsed);
    try testing.expectError(error.InvalidHexLength, api.parseHex(hex[0..63]));

    for (0..32) |byte_idx| {
        for (0..8) |bit_idx| {
            const mask: u8 = @as(u8, 1) << @intCast(bit_idx);

            var mod_weight = base_spec;
            mod_weight.model_weight_sha256[byte_idx] ^= mask;
            try testing.expect(!std.mem.eql(u8, &base_key, &api.deriveSpillKey(mod_weight)));

            var mod_rope = base_spec;
            mod_rope.rope_config_hash[byte_idx] ^= mask;
            try testing.expect(!std.mem.eql(u8, &base_key, &api.deriveSpillKey(mod_rope)));

            var mod_salt = base_spec;
            mod_salt.page_salt[byte_idx] ^= mask;
            try testing.expect(!std.mem.eql(u8, &base_key, &api.deriveSpillKey(mod_salt)));

            var mod_prefix = base_spec;
            mod_prefix.token_prefix_hash[byte_idx] ^= mask;
            try testing.expect(!std.mem.eql(u8, &base_key, &api.deriveSpillKey(mod_prefix)));
        }
    }

    const dtypes = [_]api.KvDtype{ .bf16, .f16, .f32, .fp8_e4m3, .fp8_e5m2, .q8_0 };
    var keys: [dtypes.len]api.SpillKey = undefined;
    for (dtypes, 0..) |dt, i| {
        var mod_dtype = base_spec;
        mod_dtype.kv_dtype = dt;
        keys[i] = api.deriveSpillKey(mod_dtype);
        for (0..i) |j| {
            try testing.expect(!std.mem.eql(u8, &keys[i], &keys[j]));
        }
    }
}

test "preemption-only admission strictly protects active decode pages including shared prefixes" {
    const gpa = testing.allocator;
    var reg = api.EvictionRegistry.init(gpa, .{ .max_bytes = 64 * 1024, .max_page_bytes = 8 * 1024 });
    defer reg.deinit();
    var planner = api.SpillPlanner.init(gpa, .{ .max_page_bytes = 8 * 1024 });
    defer planner.deinit();

    const k_active = sampleKey(1);
    const k_shared = sampleKey(2);
    const k_preempt_hi = sampleKey(3);
    const k_preempt_lo = sampleKey(4);
    const k_idle = sampleKey(5);

    try planner.registerPage(k_active, .bf16, 1024, .active_decode);
    try planner.registerPage(k_shared, .bf16, 1024, .idle_shared_prefix);
    try planner.registerPage(k_preempt_hi, .bf16, 1024, .preempted_interactive);
    try planner.registerPage(k_preempt_lo, .bf16, 1024, .preempted_batch);
    try planner.registerPage(k_idle, .bf16, 1024, .idle_cold_prefix);

    // Steady decode without preemption trigger must plan zero spills.
    {
        var idle_plan = try planner.planSpill(gpa, .none, 8192, &reg);
        defer idle_plan.deinit();
        try testing.expectEqual(@as(usize, 0), idle_plan.actions.items.len);
        try testing.expectEqual(@as(u64, 8192), idle_plan.shortfall_bytes);
    }

    // Attaching two active decode requests to a shared prefix page immediately bars it from spilling.
    try planner.attachActiveDecode(k_shared);
    try planner.attachActiveDecode(k_shared);
    try testing.expectEqual(
        api.AdmissionResult{ .refuse = .active_decode_protected },
        planner.evaluateAdmission(k_active, .preemption, &reg),
    );
    try testing.expectEqual(
        api.AdmissionResult{ .refuse = .active_decode_protected },
        planner.evaluateAdmission(k_shared, .preemption, &reg),
    );

    // Preempting only one of the two active decode owners keeps the shared page protected.
    try planner.preemptActiveDecode(k_shared, true);
    try testing.expectEqual(
        api.AdmissionResult{ .refuse = .active_decode_protected },
        planner.evaluateAdmission(k_shared, .preemption, &reg),
    );

    // Full pressure plan must skip both active pages, order preempted before idle, and report shortfall.
    {
        var plan = try planner.planSpill(gpa, .preemption, 5 * 1024, &reg);
        defer plan.deinit();
        try testing.expectEqual(@as(usize, 3), plan.actions.items.len);
        try testing.expectEqual(@as(usize, 2), plan.skipped_active_decode);
        try testing.expectEqual(@as(u64, 3072), plan.planned_hbm_bytes);
        try testing.expectEqual(@as(u64, 2048), plan.shortfall_bytes);
        try testing.expectEqualSlices(u8, &k_preempt_hi, &plan.actions.items[0].key);
        try testing.expectEqualSlices(u8, &k_preempt_lo, &plan.actions.items[1].key);
        try testing.expectEqualSlices(u8, &k_idle, &plan.actions.items[2].key);
    }

    // Preempting the second active decode owner unlocks spilling, and resuming re-protects immediately.
    try planner.preemptActiveDecode(k_shared, false);
    try testing.expectEqual(
        api.AdmissionResult{ .admit = .preempted_interactive },
        planner.evaluateAdmission(k_shared, .preemption, &reg),
    );
    try planner.resumePreemptedToActive(k_shared, true);
    try testing.expectEqual(
        api.AdmissionResult{ .refuse = .active_decode_protected },
        planner.evaluateAdmission(k_shared, .preemption, &reg),
    );

    // Idle-only trigger admits only idle prefix pages and excludes preempted pages.
    try testing.expectEqual(
        api.AdmissionResult{ .refuse = .not_eligible },
        planner.evaluateAdmission(k_preempt_hi, .preemption_idle_only, &reg),
    );
    try testing.expectEqual(
        api.AdmissionResult{ .admit = .idle_cold_prefix },
        planner.evaluateAdmission(k_idle, .preemption_idle_only, &reg),
    );
}

test "spill planner order is permutation-invariant across registration orders" {
    const gpa = testing.allocator;
    var reg = api.EvictionRegistry.init(gpa, .{ .max_bytes = 64 * 1024, .max_page_bytes = 8 * 1024 });
    defer reg.deinit();

    const Item = struct { key: api.SpillKey, state: api.InitialState };
    const items = [_]Item{
        .{ .key = sampleKey(10), .state = .idle_cold_prefix },
        .{ .key = sampleKey(11), .state = .preempted_batch },
        .{ .key = sampleKey(12), .state = .idle_shared_prefix },
        .{ .key = sampleKey(13), .state = .preempted_interactive },
        .{ .key = sampleKey(14), .state = .active_decode },
    };

    var p_fwd = api.SpillPlanner.init(gpa, .{});
    defer p_fwd.deinit();
    for (items) |it| try p_fwd.registerPage(it.key, .bf16, 512, it.state);

    var p_rev = api.SpillPlanner.init(gpa, .{});
    defer p_rev.deinit();
    var idx: usize = items.len;
    while (idx > 0) {
        idx -= 1;
        try p_rev.registerPage(items[idx].key, .bf16, 512, items[idx].state);
    }

    var plan_a = try p_fwd.planSpill(gpa, .preemption, 4096, &reg);
    defer plan_a.deinit();
    var plan_b = try p_rev.planSpill(gpa, .preemption, 4096, &reg);
    defer plan_b.deinit();

    try testing.expectEqual(plan_a.actions.items.len, plan_b.actions.items.len);
    for (plan_a.actions.items, plan_b.actions.items) |a, b| {
        try testing.expectEqualSlices(u8, &a.key, &b.key);
        try testing.expectEqual(a.priority, b.priority);
    }
}

test "active-transfer leases block eviction, guard multi-readers, and prevent wasteful eviction" {
    const gpa = testing.allocator;
    const page_disk = try api.encodedSize(256);
    var reg = api.EvictionRegistry.init(gpa, .{
        .max_bytes = page_disk * 2,
        .max_page_bytes = 4096,
    });
    defer reg.deinit();

    const k1 = sampleKey(20);
    const k2 = sampleKey(21);
    const k3 = sampleKey(22);

    // Spill k1 (coldest) and k2 (warmer) to fill exact budget.
    const l1 = (try reg.beginSpill(k1, .bf16, page_disk, .idle_cold_prefix, null, gpa)).leased;
    try testing.expectEqual(api.EvictKeyResult.refused_active_lease, reg.tryEvictKey(k1));
    try testing.expectEqual(
        api.BeginSpillOutcome.spill_in_flight,
        try reg.beginSpill(k1, .bf16, page_disk, .idle_cold_prefix, null, gpa),
    );
    try testing.expectEqual(
        api.BeginRestoreOutcome{ .miss = .not_resident },
        try reg.beginRestore(k1),
    );
    try reg.commitSpill(l1, page_disk);
    try reg.verifyInvariants(true);

    const l2 = (try reg.beginSpill(k2, .bf16, page_disk, .idle_cold_prefix, null, gpa)).leased;
    try reg.commitSpill(l2, page_disk);
    try reg.verifyInvariants(true);

    // Hold two overlapping restore leases on k1 (the LRU victim); k3 must skip k1 and evict k2 instead.
    const r1a = (try reg.beginRestore(k1)).leased;
    const r1b = (try reg.beginRestore(k1)).leased;
    try testing.expectEqual(@as(u64, 2), reg.entryLeaseCount(k1));
    try testing.expectEqual(api.EvictKeyResult.refused_active_lease, reg.tryEvictKey(k1));

    var victims: std.ArrayList(api.EvictionDecision) = .empty;
    defer victims.deinit(gpa);
    const l3 = (try reg.beginSpill(k3, .bf16, page_disk, .idle_cold_prefix, &victims, gpa)).leased;
    try testing.expectEqual(@as(usize, 1), victims.items.len);
    try testing.expectEqualSlices(u8, &k2, &victims.items[0].key);
    try testing.expect(reg.isResident(k1));
    try reg.commitSpill(l3, page_disk);
    try reg.verifyInvariants(true);

    // Releasing only one of two restore leases on k1 still refuses eviction.
    try testing.expect(!(try reg.endRestore(r1a, .bf16)));
    try testing.expectEqual(@as(u64, 1), reg.entryLeaseCount(k1));
    try testing.expectEqual(api.EvictKeyResult.refused_active_lease, reg.tryEvictKey(k1));

    // Double-releasing r1a must fail closed without touching r1b.
    try testing.expectError(error.InvalidOrReleasedLease, reg.endRestore(r1a, .bf16));
    try testing.expectEqual(@as(u64, 1), reg.entryLeaseCount(k1));

    // With k1 leased (1 page) and k3 unleased (1 page), a 2-page spill cannot fit and must NOT evict k3.
    const k_big = sampleKey(23);
    const big_disk = page_disk * 2;
    try testing.expectEqual(
        api.BeginSpillOutcome.budget_exhausted,
        try reg.beginSpill(k_big, .bf16, big_disk, .preempted_interactive, null, gpa),
    );
    try testing.expect(reg.isResident(k3));
    try testing.expect(reg.isResident(k1));
    try reg.verifyInvariants(true);

    // Releasing the final restore lease unlocks eviction of k1.
    try testing.expect(!(try reg.endRestore(r1b, .bf16)));
    try testing.expectEqual(@as(u64, 0), reg.entryLeaseCount(k1));
    try testing.expectEqual(api.EvictKeyResult.evicted, reg.tryEvictKey(k1));
    try reg.verifyInvariants(true);
}

test "aborted spill frees reserved budget and cleans uncommitted entry" {
    const gpa = testing.allocator;
    const page_disk = try api.encodedSize(512);
    var reg = api.EvictionRegistry.init(gpa, .{
        .max_bytes = page_disk,
        .max_page_bytes = 4096,
    });
    defer reg.deinit();

    const k1 = sampleKey(30);
    const k2 = sampleKey(31);

    const lease = (try reg.beginSpill(k1, .f16, page_disk, .preempted_batch, null, gpa)).leased;
    try testing.expectEqual(page_disk, reg.reserved_inflight_bytes);
    try testing.expectEqual(
        api.BeginSpillOutcome.budget_exhausted,
        try reg.beginSpill(k2, .f16, page_disk, .preempted_interactive, null, gpa),
    );

    try reg.abortSpill(lease);
    try testing.expectError(error.InvalidOrReleasedLease, reg.abortSpill(lease));
    try testing.expectEqual(@as(u64, 0), reg.reserved_inflight_bytes);
    try testing.expectEqual(@as(usize, 0), reg.entryCount());
    try reg.verifyInvariants(true);

    const lease2 = (try reg.beginSpill(k2, .f16, page_disk, .preempted_interactive, null, gpa)).leased;
    try reg.commitSpill(lease2, page_disk);
    try testing.expect(reg.isResident(k2));
    try reg.verifyInvariants(true);
}

test "deterministic priority-then-LRU eviction and budget boundary enforcement" {
    const gpa = testing.allocator;
    const page_disk = try api.encodedSize(256);
    var reg = api.EvictionRegistry.init(gpa, .{
        .max_bytes = page_disk * 3,
        .max_page_bytes = 4096,
    });
    defer reg.deinit();

    const k_preempt = sampleKey(40);
    const k_shared = sampleKey(41);
    const k_cold_old = sampleKey(42);
    const k_cold_new = sampleKey(43);
    const k_extra = sampleKey(44);

    // Insert highest priority first so its LRU tick is oldest; priority must still protect it over colder tiers.
    const lp = (try reg.beginSpill(k_preempt, .bf16, page_disk, .preempted_interactive, null, gpa)).leased;
    try reg.commitSpill(lp, page_disk);
    const ls = (try reg.beginSpill(k_shared, .bf16, page_disk, .idle_shared_prefix, null, gpa)).leased;
    try reg.commitSpill(ls, page_disk);
    const lc = (try reg.beginSpill(k_cold_old, .bf16, page_disk, .idle_cold_prefix, null, gpa)).leased;
    try reg.commitSpill(lc, page_disk);

    // Oversized page exceeding max_bytes must refuse without evicting any resident entry.
    try testing.expectEqual(
        api.BeginSpillOutcome.budget_exhausted,
        try reg.beginSpill(k_extra, .bf16, page_disk * 4, .preempted_interactive, null, gpa),
    );
    try testing.expectEqual(@as(usize, 3), reg.entryCount());

    // Spilling k_cold_new evicts k_cold_old (lowest priority), keeping k_preempt and k_shared intact.
    var victims: std.ArrayList(api.EvictionDecision) = .empty;
    defer victims.deinit(gpa);
    const ln = (try reg.beginSpill(k_cold_new, .bf16, page_disk, .idle_cold_prefix, &victims, gpa)).leased;
    try reg.commitSpill(ln, page_disk);
    try testing.expectEqual(@as(usize, 1), victims.items.len);
    try testing.expectEqualSlices(u8, &k_cold_old, &victims.items[0].key);
    try testing.expect(reg.isResident(k_preempt));
    try testing.expect(reg.isResident(k_shared));

    // Touching k_shared via restore promotes its LRU; spilling k_extra evicts k_cold_new first.
    victims.clearRetainingCapacity();
    const rs = (try reg.beginRestore(k_shared)).leased;
    try testing.expect(!(try reg.endRestore(rs, .bf16)));
    const le = (try reg.beginSpill(k_extra, .bf16, page_disk, .idle_shared_prefix, &victims, gpa)).leased;
    try reg.commitSpill(le, page_disk);
    try testing.expectEqual(@as(usize, 1), victims.items.len);
    try testing.expectEqualSlices(u8, &k_cold_new, &victims.items[0].key);
    try reg.verifyInvariants(true);
}

test "zero budget and u64 counter overflow fail closed before mutating state" {
    const gpa = testing.allocator;
    const page_disk = try api.encodedSize(64);

    var zero_reg = api.EvictionRegistry.init(gpa, .{ .max_bytes = 0, .max_page_bytes = 1024 });
    defer zero_reg.deinit();
    try testing.expectEqual(
        api.BeginSpillOutcome.budget_exhausted,
        try zero_reg.beginSpill(sampleKey(50), .bf16, page_disk, .preempted_interactive, null, gpa),
    );

    var ovf_reg = api.EvictionRegistry.init(gpa, .{ .max_bytes = 4096, .max_page_bytes = 1024 });
    defer ovf_reg.deinit();
    ovf_reg.access_clock = std.math.maxInt(u64);
    try testing.expectError(
        error.CounterOverflow,
        ovf_reg.beginSpill(sampleKey(51), .bf16, page_disk, .preempted_interactive, null, gpa),
    );
    try testing.expectEqual(@as(usize, 0), ovf_reg.entryCount());
    try ovf_reg.verifyInvariants(true);
}

test "planner admits unverified reopened entries and mismatched sizes until verified resident" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const k1 = api.deriveSpillKey(sampleKeySpec(60, .fp8_e4m3));
    const payload = try gpa.alloc(u8, 300);
    defer gpa.free(payload);
    for (payload, 0..) |*b, i| b.* = @intCast((i * 19 + 5) & 0xff);

    {
        var store = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_unverified", .{ .max_bytes = 64 * 1024 });
        defer store.deinit();
        try testing.expectEqual(
            api.SpillOutcome.spilled,
            try store.spillAdmitted(k1, .fp8_e4m3, payload, .preempted_interactive),
        );
    }

    var reopened = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_unverified", .{ .max_bytes = 64 * 1024 });
    defer reopened.deinit();
    try testing.expect(reopened.registry.isResident(k1));
    try testing.expect(!reopened.registry.getView(k1).?.verified);

    var planner = api.SpillPlanner.init(gpa, .{});
    defer planner.deinit();
    try planner.registerPage(k1, .fp8_e4m3, payload.len, .preempted_interactive);

    // Unverified reopened entry must be admitted by both evaluateAdmission and planSpill for re-sealing.
    try testing.expectEqual(
        api.AdmissionResult{ .admit = .preempted_interactive },
        planner.evaluateAdmission(k1, .preemption, &reopened.registry),
    );
    {
        var plan = try planner.planSpill(gpa, .preemption, 1024, &reopened.registry);
        defer plan.deinit();
        try testing.expectEqual(@as(usize, 1), plan.actions.items.len);
        try testing.expectEqualSlices(u8, &k1, &plan.actions.items[0].key);
    }

    // Re-spilling via policy verifies the entry; subsequent planning must treat it as already_resident_on_tier.
    try testing.expectEqual(
        api.SpillOutcome.spilled,
        try reopened.spillWithPolicy(&planner, .preemption, k1, payload),
    );
    try testing.expectEqual(
        api.AdmissionResult{ .refuse = .already_resident_on_tier },
        planner.evaluateAdmission(k1, .preemption, &reopened.registry),
    );
    try reopened.registry.verifyInvariants(true);
}

test "planSpill OOM leaves planner statistics unchanged" {
    const gpa = testing.allocator;
    var reg = api.EvictionRegistry.init(gpa, .{ .max_bytes = 64 * 1024, .max_page_bytes = 8 * 1024 });
    defer reg.deinit();
    var planner = api.SpillPlanner.init(gpa, .{});
    defer planner.deinit();

    try planner.registerPage(sampleKey(70), .bf16, 256, .active_decode);
    try planner.registerPage(sampleKey(71), .bf16, 256, .preempted_interactive);
    try planner.registerPage(sampleKey(72), .bf16, 256, .idle_cold_prefix);

    const before = planner.stats;
    for ([_]usize{ 0, 1 }) |fail_at| {
        var failing = testing.FailingAllocator.init(gpa, .{ .fail_index = fail_at });
        try testing.expectError(
            error.OutOfMemory,
            planner.planSpill(failing.allocator(), .preemption, 1024, &reg),
        );
        try testing.expectEqualDeep(before, planner.stats);
    }

    var ok_plan = try planner.planSpill(gpa, .preemption, 1024, &reg);
    defer ok_plan.deinit();
    try testing.expectEqual(@as(u64, 1), planner.stats.plans_computed);
    try testing.expectEqual(@as(u64, 2), planner.stats.pages_admitted);
    try testing.expectEqual(@as(u64, 1), planner.stats.refused_active_decode);
}

const Owner = enum { absent, running, paused };

fn expectedSpill(owners: [2]Owner, trigger: api.Trigger) api.AdmissionResult {
    if (trigger == .none) return .{ .refuse = .trigger_inactive };
    if (owners[0] == .running or owners[1] == .running) return .{ .refuse = .active_decode_protected };
    if (owners[0] == .absent and owners[1] == .absent) return .{ .admit = .idle_shared_prefix };
    if (trigger == .preemption_idle_only) return .{ .refuse = .not_eligible };
    return .{ .admit = if (owners[0] == .paused) .preempted_interactive else .preempted_batch };
}

test "bounded cache: shared KV spill decisions follow two owners through preemption, resume and release" {
    const key = sampleKey(42);
    var registry = api.EvictionRegistry.init(testing.allocator, .{});
    defer registry.deinit();
    const triggers = [_]api.Trigger{ .none, .preemption_idle_only, .preemption };
    var complete: usize = 0;
    var admitted: usize = 0;
    var protected: usize = 0;
    // Each two-bit choice selects an owner (interactive or batch) and whether to release or toggle it.
    const depth = 5;
    for (0..1 << (2 * depth)) |trace| {
        var bytes: [8192]u8 = undefined;
        var arena = std.heap.FixedBufferAllocator.init(&bytes);
        var planner = api.SpillPlanner.init(arena.allocator(), .{});
        defer planner.deinit();
        try planner.registerPage(key, .bf16, 1024, .idle_shared_prefix);
        var owners = [2]Owner{ .running, .running };
        for (owners) |_| try planner.attachActiveDecode(key);
        var digits = trace;
        for (0..depth) |step| {
            const i = digits & 1;
            const release = digits & 2 != 0;
            digits >>= 2;
            errdefer std.debug.print("trace {b}, step {d}, owners {any}\n", .{ trace, step, owners });
            switch (owners[i]) {
                .absent => {
                    if (release) break;
                    try planner.attachActiveDecode(key);
                    owners[i] = .running;
                },
                .running => {
                    if (release) try planner.detachActiveDecode(key, false, false) else try planner.preemptActiveDecode(key, i == 0);
                    owners[i] = if (release) .absent else .paused;
                },
                .paused => {
                    if (release) try planner.releasePreempted(key, i == 0, false) else try planner.resumePreemptedToActive(key, i == 0);
                    owners[i] = if (release) .absent else .running;
                },
            }
            for (triggers) |trigger| {
                const want = expectedSpill(owners, trigger);
                try testing.expectEqual(want, planner.evaluateAdmission(key, trigger, &registry));
                var plan = try planner.planSpill(arena.allocator(), trigger, 1024, &registry);
                defer plan.deinit();
                try testing.expectEqual(@as(usize, @intFromBool(want == .admit)), plan.actions.items.len);
                try testing.expectEqual(@as(u64, if (want == .admit) 0 else 1024), plan.shortfall_bytes);
                if (want == .admit) {
                    try testing.expectEqual(want.admit, plan.actions.items[0].priority);
                    admitted += 1;
                } else if (want.refuse == .active_decode_protected) protected += 1;
            }
        } else complete += 1;
    }
    try testing.expectEqual(@as(usize, 486), complete);
    try testing.expect(admitted > 0 and protected > 0);
}
