const std = @import("std");
const testing = std.testing;
const api = @import("root.zig");

fn makeKey(page_index: u32, dtype: api.KvDtype) api.SpillKey {
    var weight_sha: api.Digest = undefined;
    for (&weight_sha, 0..) |*b, i| b.* = @intCast((i * 29 + 7) & 0xff);
    const rope = api.hashRopeConfig(.{
        .rope_theta_bits = @bitCast(@as(f64, 500_000.0)),
        .rope_scale_bits = @bitCast(@as(f64, 1.0)),
        .rope_dim = 128,
    });
    const salt = api.derivePageSalt(.{
        .layer_index = 2,
        .page_index = page_index,
        .num_kv_heads = 8,
        .head_dim = 128,
        .page_tokens = 32,
    });
    const toks = [_]u32{ 1, 2, 3, 100 + page_index };
    return api.deriveSpillKey(.{
        .model_weight_sha256 = weight_sha,
        .rope_config_hash = rope,
        .kv_dtype = dtype,
        .page_salt = salt,
        .token_prefix_hash = api.hashTokenPrefix(api.root_prefix_hash, &toks),
    });
}

fn makePayload(allocator: std.mem.Allocator, len: usize, tag: u8) ![]u8 {
    const buf = try allocator.alloc(u8, len);
    for (buf, 0..) |*b, i| b.* = @intCast((i * 41 + @as(usize, tag) * 13 + 3) & 0xff);
    return buf;
}

fn writeRawFile(io: std.Io, dir: std.Io.Dir, name: []const u8, bytes: []const u8) !void {
    const file = try dir.createFile(io, name, .{ .truncate = true });
    defer file.close(io);
    if (bytes.len > 0) try file.writePositionalAll(io, bytes, 0);
}

test "atomic spill, stray tmp cleanup, cross-restart bit-exact restore, and dtype verification" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const k_empty = makeKey(1, .bf16);
    const k_odd = makeKey(2, .f16);
    const k_large = makeKey(3, .fp8_e4m3);

    const p_empty = try makePayload(gpa, 0, 1);
    defer gpa.free(p_empty);
    const p_odd = try makePayload(gpa, 37, 2);
    defer gpa.free(p_odd);
    const p_large = try makePayload(gpa, 4096, 3);
    defer gpa.free(p_large);

    {
        var store = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_rt", .{ .max_bytes = 64 * 1024 });
        defer store.deinit();
        try testing.expectEqual(
            api.SpillOutcome.spilled,
            try store.spillAdmitted(k_empty, .bf16, p_empty, .idle_cold_prefix),
        );
        try testing.expectEqual(
            api.SpillOutcome.spilled,
            try store.spillAdmitted(k_odd, .f16, p_odd, .preempted_batch),
        );
        try testing.expectEqual(
            api.SpillOutcome.spilled,
            try store.spillAdmitted(k_large, .fp8_e4m3, p_large, .preempted_interactive),
        );
        try store.registry.verifyInvariants(true);
    }

    // Plant stray torn temporary files simulating crashes before rename.
    {
        var sub = try tmp.dir.openDir(io, "tier_rt", .{ .iterate = true });
        defer sub.close(io);
        try writeRawFile(io, sub, "deadbeef.1.tmp", "partial torn write");
        try writeRawFile(io, sub, "00000000.99.tmp", "");
    }

    {
        var reopened = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_rt", .{ .max_bytes = 64 * 1024 });
        defer reopened.deinit();
        try testing.expectEqual(@as(u64, 2), reopened.telemetry.stray_tmp_cleaned);
        try testing.expectEqual(@as(usize, 3), reopened.entryCount());

        var r_empty = (try reopened.restorePage(gpa, k_empty, .bf16)).hit;
        defer r_empty.deinit();
        try testing.expectEqualSlices(u8, p_empty, r_empty.payload);

        var r_odd = (try reopened.restorePage(gpa, k_odd, .f16)).hit;
        defer r_odd.deinit();
        try testing.expectEqualSlices(u8, p_odd, r_odd.payload);

        var r_large = (try reopened.restorePage(gpa, k_large, .fp8_e4m3)).hit;
        defer r_large.deinit();
        try testing.expectEqual(api.KvDtype.fp8_e4m3, r_large.kv_dtype);
        try testing.expectEqualSlices(u8, p_large, r_large.payload);

        // Verified reopen hit updates cached dtype so re-spilling recognizes already_resident.
        try testing.expectEqual(
            api.SpillOutcome.already_resident,
            try reopened.spillAdmitted(k_large, .fp8_e4m3, p_large, .preempted_interactive),
        );

        // Requesting wrong dtype against the valid file fails closed as a clean miss.
        const wrong_dtype = try reopened.restorePage(gpa, k_odd, .bf16);
        try testing.expectEqual(api.RestoreOutcome{ .miss = .dtype_mismatch }, wrong_dtype);
        try reopened.registry.verifyInvariants(true);
    }

    // Reopening with a tighter byte budget trims oldest scanned files on startup to enforce max_bytes.
    {
        const tight_cap = (try api.encodedSize(p_empty.len)) + (try api.encodedSize(p_large.len));
        var tight = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_rt", .{ .max_bytes = tight_cap - 1 });
        defer tight.deinit();
        try testing.expect(tight.residentBytes() <= tight_cap - 1);
        try tight.registry.verifyInvariants(true);
    }
}

test "torn files, trailing bytes, oversized files, and swapped keys resolve as clean misses" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const payload = try makePayload(gpa, 512, 9);
    defer gpa.free(payload);

    // Exhaustive torn-length cases on real disk files.
    const trunc_cases = [_]struct { len: usize, want: api.MissReason }{
        .{ .len = 0, .want = .truncated_header },
        .{ .len = 1, .want = .truncated_header },
        .{ .len = 60, .want = .truncated_header },
        .{ .len = api.header_size - 1, .want = .truncated_header },
        .{ .len = api.header_size, .want = .short_payload },
        .{ .len = api.header_size + 255, .want = .short_payload },
        .{ .len = api.header_size + payload.len - 1, .want = .short_payload },
    };

    var store = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_torn", .{
        .max_bytes = 64 * 1024,
        .max_page_bytes = 1024,
    });
    defer store.deinit();

    var sub = try tmp.dir.openDir(io, "tier_torn", .{ .iterate = true });
    defer sub.close(io);

    for (trunc_cases, 0..) |tc, idx| {
        const key = makeKey(@intCast(100 + idx), .bf16);
        const spilled = try store.spillAdmitted(key, .bf16, payload, .idle_cold_prefix);
        try testing.expectEqual(api.SpillOutcome.spilled, spilled);
        const fname = api.fileNameForKey(key);
        const full = try sub.readFileAlloc(io, &fname, gpa, .limited(4096));
        defer gpa.free(full);
        try writeRawFile(io, sub, &fname, full[0..tc.len]);

        const res = try store.restorePage(gpa, key, .bf16);
        try testing.expectEqual(api.RestoreOutcome{ .miss = tc.want }, res);
        try testing.expectEqual(@as(u64, 0), store.residentBytes());
        try testing.expectEqual(@as(usize, 0), store.entryCount());
        try store.registry.verifyInvariants(true);
    }

    // Trailing garbage bytes appended to a valid spill file must miss cleanly.
    {
        const key = makeKey(200, .bf16);
        const spilled = try store.spillAdmitted(key, .bf16, payload, .idle_cold_prefix);
        try testing.expectEqual(api.SpillOutcome.spilled, spilled);
        const fname = api.fileNameForKey(key);
        const full = try sub.readFileAlloc(io, &fname, gpa, .limited(4096));
        defer gpa.free(full);
        const extended = try gpa.alloc(u8, full.len + 1);
        defer gpa.free(extended);
        @memcpy(extended[0..full.len], full);
        extended[full.len] = 0xaa;
        try writeRawFile(io, sub, &fname, extended);

        try testing.expectEqual(api.RestoreOutcome{ .miss = .trailing_bytes }, try store.restorePage(gpa, key, .bf16));
        try testing.expectEqual(@as(u64, 0), store.residentBytes());
    }

    // Valid file for key A swapped onto key B's path must miss cleanly with key_mismatch.
    {
        const key_a = makeKey(201, .bf16);
        const key_b = makeKey(202, .bf16);
        const out_a = try store.spillAdmitted(key_a, .bf16, payload, .idle_cold_prefix);
        const out_b = try store.spillAdmitted(key_b, .bf16, payload, .idle_cold_prefix);
        try testing.expectEqual(api.SpillOutcome.spilled, out_a);
        try testing.expectEqual(api.SpillOutcome.spilled, out_b);
        const name_a = api.fileNameForKey(key_a);
        const name_b = api.fileNameForKey(key_b);
        const bytes_a = try sub.readFileAlloc(io, &name_a, gpa, .limited(4096));
        defer gpa.free(bytes_a);
        try writeRawFile(io, sub, &name_b, bytes_a);

        try testing.expectEqual(api.RestoreOutcome{ .miss = .key_mismatch }, try store.restorePage(gpa, key_b, .bf16));
        try testing.expectEqual(api.EvictKeyResult.evicted, store.tryEvictKey(key_a));
        try testing.expectEqual(@as(u64, 0), store.residentBytes());
    }

    // Oversized file exceeding max_page_bytes resolves as oversized_file miss and cleans up.
    {
        const key_over = makeKey(203, .bf16);
        const out_over = try store.spillAdmitted(key_over, .bf16, payload, .idle_cold_prefix);
        try testing.expectEqual(api.SpillOutcome.spilled, out_over);
        const fname = api.fileNameForKey(key_over);
        const huge = try makePayload(gpa, api.header_size + 2048, 77);
        defer gpa.free(huge);
        try writeRawFile(io, sub, &fname, huge);

        const over_res = try store.restorePage(gpa, key_over, .bf16);
        try testing.expectEqual(api.RestoreOutcome{ .miss = .oversized_file }, over_res);
        try testing.expectEqual(@as(u64, 0), store.residentBytes());
        try store.registry.verifyInvariants(true);
    }
}

test "single bit flip in every envelope header field and payload byte resolves as clean miss" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const payload = try makePayload(gpa, 256, 21);
    defer gpa.free(payload);

    var store = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_flip", .{ .max_bytes = 64 * 1024 });
    defer store.deinit();
    var sub = try tmp.dir.openDir(io, "tier_flip", .{ .iterate = true });
    defer sub.close(io);

    const flip_offsets = [_]struct { offset: usize, want: api.MissReason }{
        .{ .offset = 0, .want = .bad_magic },
        .{ .offset = 8, .want = .unsupported_version },
        .{ .offset = 12, .want = .corrupt_header },
        .{ .offset = 13, .want = .corrupt_header },
        .{ .offset = 20, .want = .corrupt_header },
        .{ .offset = 48, .want = .corrupt_header },
        .{ .offset = 60, .want = .corrupt_header },
        .{ .offset = 95, .want = .corrupt_header },
        .{ .offset = api.header_size, .want = .checksum_mismatch },
        .{ .offset = api.header_size + 128, .want = .checksum_mismatch },
        .{ .offset = api.header_size + payload.len - 1, .want = .checksum_mismatch },
    };

    for (flip_offsets, 0..) |fc, i| {
        const key = makeKey(@intCast(300 + i), .bf16);
        const spilled = try store.spillAdmitted(key, .bf16, payload, .idle_cold_prefix);
        try testing.expectEqual(api.SpillOutcome.spilled, spilled);
        const fname = api.fileNameForKey(key);
        const bytes = try sub.readFileAlloc(io, &fname, gpa, .limited(4096));
        defer gpa.free(bytes);
        bytes[fc.offset] ^= 0x01;
        try writeRawFile(io, sub, &fname, bytes);

        try testing.expectEqual(api.RestoreOutcome{ .miss = fc.want }, try store.restorePage(gpa, key, .bf16));
        try testing.expectEqual(@as(u64, 0), store.residentBytes());
    }
    try testing.expectEqual(@as(u64, flip_offsets.len), store.telemetry.corrupt_misses);
    try store.registry.verifyInvariants(true);
}

test "short-read and io-error injection during active restore lease blocks concurrent eviction" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const payload = try makePayload(gpa, 256, 55);
    defer gpa.free(payload);
    const page_disk = try api.encodedSize(payload.len);

    var store = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_short", .{ .max_bytes = page_disk });
    defer store.deinit();

    const k1 = makeKey(400, .bf16);
    const k2 = makeKey(401, .bf16);
    try testing.expectEqual(api.SpillOutcome.spilled, try store.spillAdmitted(k1, .bf16, payload, .idle_cold_prefix));

    const FaultCtx = struct {
        store: *api.SpillStore,
        key: api.SpillKey,
        rival_key: api.SpillKey,
        payload: []const u8,
        mode: enum { short_read, io_failure },
        evict_was_refused: bool = false,
        rival_was_blocked: bool = false,

        fn read(raw_ctx: *anyopaque, alloc: std.mem.Allocator, _: usize) api.ReaderError![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx));
            self.evict_was_refused = self.store.tryEvictKey(self.key) == .refused_active_lease;
            const rival_out = self.store.spillAdmitted(
                self.rival_key,
                .bf16,
                self.payload,
                .preempted_interactive,
            ) catch {
                return error.IoFailure;
            };
            self.rival_was_blocked = rival_out == .refused_budget_exhausted;
            if (self.mode == .io_failure) return error.IoFailure;
            const hdr = api.encodeHeader(self.key, .bf16, self.payload);
            const partial = try alloc.alloc(u8, api.header_size + 64);
            @memcpy(partial[0..api.header_size], &hdr);
            @memcpy(partial[api.header_size..], self.payload[0..64]);
            return partial;
        }
    };

    // First inject a transient I/O error: lease blocks eviction mid-read, entry stays intact after miss.
    var io_ctx = FaultCtx{ .store = &store, .key = k1, .rival_key = k2, .payload = payload, .mode = .io_failure };
    const io_res = try store.restoreFromReader(gpa, k1, .bf16, &io_ctx, FaultCtx.read);
    try testing.expectEqual(api.RestoreOutcome{ .miss = .io_error }, io_res);
    try testing.expect(io_ctx.evict_was_refused);
    try testing.expect(io_ctx.rival_was_blocked);
    try testing.expectEqual(@as(usize, 0), store.registry.activeLeaseCount());
    try testing.expect(store.registry.isResident(k1));

    // Next inject a short read: lease blocks eviction mid-read, then short payload resolves as clean corrupt miss.
    var short_ctx = FaultCtx{ .store = &store, .key = k1, .rival_key = k2, .payload = payload, .mode = .short_read };
    const short_res = try store.restoreFromReader(gpa, k1, .bf16, &short_ctx, FaultCtx.read);
    try testing.expectEqual(api.RestoreOutcome{ .miss = .short_payload }, short_res);
    try testing.expect(short_ctx.evict_was_refused);
    try testing.expect(short_ctx.rival_was_blocked);
    try testing.expectEqual(@as(usize, 0), store.registry.activeLeaseCount());
    try testing.expectEqual(@as(u64, 0), store.residentBytes());
    try store.registry.verifyInvariants(true);
}

test "multi-reader corrupt quarantine waits for final lease before unlinking and reclaiming budget" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const payload = try makePayload(gpa, 256, 88);
    defer gpa.free(payload);

    var store = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_quar", .{ .max_bytes = 16 * 1024 });
    defer store.deinit();
    var sub = try tmp.dir.openDir(io, "tier_quar", .{ .iterate = true });
    defer sub.close(io);

    const k1 = makeKey(500, .bf16);
    try testing.expectEqual(api.SpillOutcome.spilled, try store.spillAdmitted(k1, .bf16, payload, .idle_shared_prefix));

    const l1 = (try store.beginRestore(k1)).leased;
    const l2 = (try store.beginRestore(k1)).leased;

    // Flip a payload bit on disk while both readers hold active restore leases.
    const fname = api.fileNameForKey(k1);
    const bytes = try sub.readFileAlloc(io, &fname, gpa, .limited(4096));
    defer gpa.free(bytes);
    bytes[api.header_size + 10] ^= 0x80;
    try writeRawFile(io, sub, &fname, bytes);

    try testing.expectEqual(api.RestoreOutcome{ .miss = .checksum_mismatch }, try store.readWithLease(gpa, l1, .bf16));
    try store.quarantineOnCorrupt(l1);
    try testing.expectEqual(@as(u64, 1), store.registry.entryLeaseCount(k1));
    try testing.expectEqual(api.BeginRestoreOutcome{ .miss = .quarantined }, try store.beginRestore(k1));
    try store.registry.verifyInvariants(true);

    try testing.expectEqual(api.RestoreOutcome{ .miss = .checksum_mismatch }, try store.readWithLease(gpa, l2, .bf16));
    try store.quarantineOnCorrupt(l2);
    try testing.expectEqual(@as(usize, 0), store.entryCount());
    try testing.expectEqual(@as(u64, 0), store.residentBytes());
    try testing.expectEqual(@as(u64, 1), store.telemetry.corrupt_files_unlinked);
    try store.registry.verifyInvariants(true);
}

test "end-to-end preemption policy spill, mid-restore eviction race, and zero-leak OOM checks" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const p1 = try makePayload(gpa, 300, 1);
    defer gpa.free(p1);
    const p2 = try makePayload(gpa, 300, 2);
    defer gpa.free(p2);
    const page_disk = try api.encodedSize(300);

    var store = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_e2e", .{ .max_bytes = page_disk });
    defer store.deinit();
    var planner = api.SpillPlanner.init(gpa, .{});
    defer planner.deinit();

    const k_active = makeKey(600, .bf16);
    const k_idle = makeKey(601, .bf16);
    try planner.registerPage(k_active, .bf16, 300, .active_decode);
    try planner.registerPage(k_idle, .bf16, 300, .idle_cold_prefix);

    // Active decode page is strictly refused with zero disk write.
    try testing.expectEqual(
        api.SpillOutcome.refused_active_decode,
        try store.spillWithPolicy(&planner, .preemption, k_active, p1),
    );
    try testing.expectEqual(@as(u64, 0), store.residentBytes());

    // Preempting the request allows lossless spill.
    try planner.preemptActiveDecode(k_active, true);
    try testing.expectEqual(
        api.SpillOutcome.spilled,
        try store.spillWithPolicy(&planner, .preemption, k_active, p1),
    );

    // Hold a restore lease while k_idle attempts to spill and evict; k_active stays safe and bit-exact.
    const rlease = (try store.beginRestore(k_active)).leased;
    try testing.expectEqual(
        api.SpillOutcome.refused_budget_exhausted,
        try store.spillWithPolicy(&planner, .preemption, k_idle, p2),
    );
    var restored = (try store.readWithLease(gpa, rlease, .bf16)).hit;
    defer restored.deinit();
    try testing.expectEqualSlices(u8, p1, restored.payload);
    try store.endRestore(rlease, restored.kv_dtype);
    try store.registry.verifyInvariants(true);

    // Verify zero leaks across every allocation failure point in planner and registry workflows.
    const oomScenario = struct {
        fn run(alloc: std.mem.Allocator) !void {
            const disk_sz = try api.encodedSize(128);
            var reg = api.EvictionRegistry.init(alloc, .{ .max_bytes = disk_sz * 2, .max_page_bytes = 1024 });
            defer reg.deinit();
            var pl = api.SpillPlanner.init(alloc, .{});
            defer pl.deinit();

            const ka = makeKey(700, .bf16);
            const kb = makeKey(701, .bf16);
            const kc = makeKey(702, .bf16);
            try pl.registerPage(ka, .bf16, 128, .preempted_interactive);
            try pl.registerPage(kb, .bf16, 128, .idle_cold_prefix);
            try pl.registerPage(kc, .bf16, 128, .active_decode);

            var plan = try pl.planSpill(alloc, .preemption, 512, &reg);
            defer plan.deinit();

            const la = (try reg.beginSpill(ka, .bf16, disk_sz, .preempted_interactive, null, alloc)).leased;
            try reg.commitSpill(la, disk_sz);
            const lb = (try reg.beginSpill(kb, .bf16, disk_sz, .idle_cold_prefix, null, alloc)).leased;
            try reg.commitSpill(lb, disk_sz);

            const ra = (try reg.beginRestore(ka)).leased;
            var victims: std.ArrayList(api.EvictionDecision) = .empty;
            defer victims.deinit(alloc);
            const lc = (try reg.beginSpill(kc, .bf16, disk_sz, .preempted_batch, &victims, alloc)).leased;
            try reg.abortSpill(lc);
            _ = try reg.endRestore(ra, .bf16);
            try reg.verifyInvariants(true);
        }
    }.run;
    try testing.checkAllAllocationFailures(gpa, oomScenario, .{});
}

test "stale, wrong-direction, wrong-dtype, and overflowed spill leases never overwrite disk files" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const p_good = try makePayload(gpa, 256, 7);
    defer gpa.free(p_good);
    const p_bad = try makePayload(gpa, 256, 99);
    defer gpa.free(p_bad);

    var store = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_stale_spill", .{ .max_bytes = 64 * 1024 });
    defer store.deinit();
    var sub = try tmp.dir.openDir(io, "tier_stale_spill", .{ .iterate = true });
    defer sub.close(io);

    // Replaying an already-committed spill lease must fail before writing and leave the live file intact.
    const k1 = makeKey(801, .bf16);
    const l1 = (try store.beginSpill(k1, .bf16, p_good.len, .preempted_interactive)).leased;
    try store.completeSpill(l1, .bf16, p_good);
    try testing.expectError(error.InvalidOrReleasedLease, store.completeSpill(l1, .bf16, p_bad));

    // Passing a live restore lease to completeSpill must fail without touching disk or releasing the lease.
    const r1 = (try store.beginRestore(k1)).leased;
    try testing.expectError(error.InvalidOrReleasedLease, store.completeSpill(r1, .bf16, p_bad));
    var check1 = (try store.readWithLease(gpa, r1, .bf16)).hit;
    defer check1.deinit();
    try testing.expectEqualSlices(u8, p_good, check1.payload);
    try store.endRestore(r1, check1.kv_dtype);

    // Replaying a previously aborted spill lease after a newer spill commits must leave the newer file intact.
    const k2 = makeKey(802, .bf16);
    const l2_old = (try store.beginSpill(k2, .bf16, p_good.len, .preempted_batch)).leased;
    try store.abortSpill(l2_old);
    const l2_new = (try store.beginSpill(k2, .bf16, p_good.len, .preempted_batch)).leased;
    try store.completeSpill(l2_new, .bf16, p_good);
    try testing.expectError(error.InvalidOrReleasedLease, store.completeSpill(l2_old, .bf16, p_bad));
    var check2 = (try store.restorePage(gpa, k2, .bf16)).hit;
    defer check2.deinit();
    try testing.expectEqualSlices(u8, p_good, check2.payload);

    // Wrong-dtype completeSpill must fail closed before writing to disk and release reserved budget cleanly.
    const k3 = makeKey(803, .bf16);
    const l3 = (try store.beginSpill(k3, .bf16, p_good.len, .idle_shared_prefix)).leased;
    try testing.expectError(error.DtypeMismatch, store.completeSpill(l3, .f16, p_good));
    const f3 = api.fileNameForKey(k3);
    try testing.expectError(error.FileNotFound, sub.statFile(io, &f3, .{}));
    try testing.expectEqual(@as(usize, 0), store.registry.activeLeaseCount());
    try testing.expectEqual(@as(u64, 0), store.reservedInflightBytes());

    // Counter overflow preflight must refuse completeSpill before writing to disk and release the lease.
    const k4 = makeKey(804, .bf16);
    const l4 = (try store.beginSpill(k4, .bf16, p_good.len, .idle_cold_prefix)).leased;
    const saved_clock = store.registry.access_clock;
    store.registry.access_clock = std.math.maxInt(u64);
    try testing.expectError(error.CounterOverflow, store.completeSpill(l4, .bf16, p_good));
    store.registry.access_clock = saved_clock;
    const f4 = api.fileNameForKey(k4);
    try testing.expectError(error.FileNotFound, sub.statFile(io, &f4, .{}));
    try testing.expectEqual(@as(usize, 0), store.registry.activeLeaseCount());
    try testing.expectEqual(@as(u64, 0), store.reservedInflightBytes());
    try store.registry.verifyInvariants(true);
}

test "readWithLease rejects released, forged, and spill-direction leases before disk I/O" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const payload = try makePayload(gpa, 192, 17);
    defer gpa.free(payload);

    var store = try api.SpillStore.openAt(gpa, io, tmp.dir, "tier_read_lease", .{ .max_bytes = 64 * 1024 });
    defer store.deinit();

    const k1 = makeKey(810, .bf16);
    const k2 = makeKey(811, .bf16);
    try testing.expectEqual(
        api.SpillOutcome.spilled,
        try store.spillAdmitted(k1, .bf16, payload, .idle_shared_prefix),
    );

    const r1 = (try store.beginRestore(k1)).leased;
    try store.endRestore(r1, .bf16);
    try testing.expectError(error.InvalidOrReleasedLease, store.readWithLease(gpa, r1, .bf16));

    const forged = api.TransferLease{
        .key = k1,
        .lease_id = 999_999,
        .generation = 1,
        .direction = .restore,
        .reserved_bytes = 0,
    };
    try testing.expectError(error.InvalidOrReleasedLease, store.readWithLease(gpa, forged, .bf16));

    const s2 = (try store.beginSpill(k2, .bf16, payload.len, .preempted_interactive)).leased;
    try testing.expectError(error.InvalidOrReleasedLease, store.readWithLease(gpa, s2, .bf16));
    try store.abortSpill(s2);
    try store.registry.verifyInvariants(true);
}
