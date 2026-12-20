//! Qwen4's immutable recurrent checkpoints and KV pages in one radix manifest.
const std = @import("std");
const radix = @import("engine_api").prompt_radix;
const kv_pool = @import("core").kv_pool;

pub fn Prefix(comptime E: type) type {
    const B = E.Storage;
    const Pages = @import("paged_pages.zig").Pages(B);

    return struct {
        const Self = @This();
        const Part = radix.Parts.Part;
        pub const Owner = struct { slot: *E.Slot, tokens: []const u32, at: usize };
        pub const Admission = struct {
            reusable: usize = 0,
            reclaimable_prefix: usize = 0, // a subset `Pool.fits` would otherwise count as reclaimable room
        };
        pub const CheckpointResult = struct {
            /// True only when the store reached its keep transaction; refused preconditions and duplicates are false.
            attempted: bool = false,
            status: enum { retained, already_retained, refused },
        };
        const part_specs = [_]radix.Parts.PartSpec{.{ .kind = .state, .make = .copied }};

        a: std.mem.Allocator,
        e: *E,
        pages: *Pages,
        store: radix.Store,
        namespace: u64,
        snapshot_bytes: u64,

        pub fn open(a: std.mem.Allocator, e: *E, model_key: [32]u8) !?*Self {
            if (e.pages == null or e.plan.prefix_pages == 0 or e.plan.prefix_snaps == 0) return null;
            const pages = e.pages.?;
            const x = try a.create(Self);
            errdefer a.destroy(x);
            const prefix_rows = [_]u32{pages.layout.page_tokens};
            const rules: radix.Rules = .{
                .page = pages.layout.page_tokens,
                // Checkpoint logits are exact at `at`; the shared radix still leaves one token to prefill.
                .lookahead = 0,
                .planned = true,
                .grid = pages.layout.page_tokens,
                .min_gap = pages.layout.page_tokens,
                .min_prompt = pages.layout.page_tokens,
                .tail = true,
            };
            const pool_pages = radix.pagesOf(@TypeOf(pages.pool), &pages.pool, pages.pool_layout.pageBytes());
            x.* = .{
                .a = a,
                .e = e,
                .pages = pages,
                .namespace = namespaceFor(model_key),
                .store = try radix.Store.initGroups(
                    a,
                    .{ .ptr = x, .vtable = &family },
                    pool_pages,
                    rules,
                    .{ .prefix_rows = &prefix_rows, .parts = &part_specs, .legacy = false },
                    .{ .ptr = x, .vtable = &part_hooks },
                ),
                .snapshot_bytes = e.plan.prefix_snapshot_bytes,
            };
            errdefer x.store.deinit();
            x.store.limit(.{ .pages = e.plan.prefix_pages, .snaps = e.plan.prefix_snaps });
            try pages.pool.joinReclaim(.{ .ctx = x, .call = reclaim });
            return x;
        }

        /// Called after the inference queue drains; the tree releases retained prefixes and checkpoint parts.
        pub fn deinit(x: *Self) void {
            x.pages.pool.leaveReclaim(x);
            x.store.observer = null;
            x.store.deinit();
            x.a.destroy(x);
        }

        fn reclaim(ctx: *anyopaque, want: usize) bool {
            const x: *Self = @ptrCast(@alignCast(ctx));
            return x.store.reclaim(want);
        }

        fn query(x: *Self, s: anytype) ?radix.Query {
            if (!x.e.healthy() or x.pages.pool.quarantined.load(.acquire) or s.prefix_policy != .enabled) return null;
            const prompt = s.prompt();
            const key = if (s.cache_salt != null) prompt else if (s.key.len == 0) prompt else s.key;
            return .{
                .key = key,
                .prompt_len = @intCast(prompt.len),
                .salt = s.cache_salt,
                .namespace = x.namespace,
                .starts = s.chunks,
                .message_starts = s.message_starts,
                .prefilled = @intCast(prompt.len),
            };
        }

        /// Disable shared lookups when the Qwen4 owner is unhealthy, including after failed snapshot saves.
        pub fn sharedAskQuery(ctx: *anyopaque, ask: *const @import("engine_api").ImprintAsk, namespace: u64) ?radix.Query {
            const x: *Self = @ptrCast(@alignCast(ctx));
            if (!x.e.healthy() or x.pages.pool.quarantined.load(.acquire) or !askIdentityEligible(ask)) return null;
            const prompt = if (ask.raw_prompt.len == 0) ask.prompt else ask.raw_prompt;
            return .{
                .key = prompt,
                .prompt_len = @intCast(prompt.len),
                .images = ask.images,
                .frame = ask.image_frame,
                .salt = ask.salt,
                .namespace = namespace,
                .starts = ask.starts,
                .message_starts = ask.message_starts,
                .prefilled = @intCast(prompt.len),
            };
        }

        /// The pages omitted from a reservation and the cache-only pages that stop being reclaimable after adoption.
        pub fn admission(x: *Self, request: anytype) Admission {
            if (!x.e.healthy() or x.pages.pool.quarantined.load(.acquire) or request.prefix_policy != .enabled) return .{};
            const prompt = request.prompt;
            if (prompt.len < 2) return .{};
            const q: radix.Query = .{
                .key = requestPrefixKey(request),
                .prompt_len = @intCast(prompt.len),
                .salt = request.cacheSalt(),
                .namespace = x.namespace,
                .starts = request.chunks,
                .message_starts = request.message_starts,
                .prefilled = @intCast(prompt.len),
            };
            const found = x.store.find(q) orelse return .{};
            const at = found.at();
            if (at % x.pages.layout.page_tokens != 0) return .{};
            const tokens = std.math.add(usize, prompt.len, @intCast(request.max_tokens)) catch return .{};
            const reusable = @min(at / x.pages.layout.page_tokens, x.pages.pool_layout.pages(@intCast(tokens)));
            return .{ .reusable = reusable, .reclaimable_prefix = x.reclaimablePrefixPages(found, reusable) };
        }

        /// A cache-only matched page is reclaimable now but becomes pinned when this lane adopts it.
        fn reclaimablePrefixPages(x: *Self, found: radix.Found, most: usize) usize {
            if (most == 0) return 0;
            if (found.tail != null or x.store.tree.per != 1) return most;
            const pool = &x.pages.pool;
            var node = found.node;
            var visited: usize = 0;
            var reclaimable: usize = 0;
            while (node.parent != null and visited < most) : (node = node.parent.?) {
                for (node.pages) |id| {
                    if (visited == most) break;
                    visited += 1;
                    const i: usize = id;
                    if (i >= pool.refs.len or pool.refs[i] == 0) return most;
                    if (pool.refs[i] == 1 and pool.leased[i] == 0 and
                        pool.retired.token(i) <= pool.retired.settled)
                    {
                        reclaimable += 1;
                    }
                }
            }
            // If the tree representation ever stops exposing the complete path here, fail closed for admission.
            return if (visited == most) reclaimable else most;
        }

        /// Whether this prompt has an exact reusable identity at an intermediate planned page mark.
        pub fn wantsCheckpointLogits(x: *Self, s: anytype, at: usize) bool {
            var planned = false;
            for (s.reuse.marks) |mark| planned = planned or mark == at;
            if (!planned) return false;
            return shouldComputeCheckpointLogits(true, x.query(s) != null, at, s.prompt_len, @intCast(x.pages.layout.page_tokens));
        }

        /// Restore the deepest exact prefix and adopt its immutable KV pages into this lane.
        pub fn begin(x: *Self, s: anytype, slot: *E.Slot) !radix.Plan {
            const q = x.query(s) orelse return .{ .marks = try x.a.alloc(u32, 0) };
            const found_at = if (x.store.find(q)) |found| found.at() else 0;
            var owner: Owner = .{ .slot = slot, .tokens = s.prompt(), .at = found_at };
            var adopt: std.ArrayList(u32) = .empty;
            defer adopt.deinit(x.a);
            var plan = try x.store.begin(x.a, q, s.history_len, s.shared_prefixes, &owner, &adopt);
            errdefer plan.deinit(x.a);
            defer x.store.finish(&owner, plan.copies);
            if (!x.e.healthy()) {
                for (adopt.items) |id| x.pages.pool.release(id);
                return error.Qwen4EngineFailed;
            }
            const need: usize = @intCast(plan.from / x.pages.layout.page_tokens);
            if (adopt.items.len != need) {
                for (adopt.items) |id| x.pages.pool.release(id);
                return error.Qwen4PrefixPageCount;
            }
            if (adopt.items.len > 0) x.pages.adopt(slot.state.paged.?.lane, adopt.items) catch |err| {
                x.e.fail();
                slot.state.poison();
                return err;
            };
            return plan;
        }

        /// Keep a page-aligned checkpoint: radix owns the KV path and the copied recurrent-state part.
        pub fn keep(x: *Self, s: anytype, slot: *E.Slot, at: usize) !CheckpointResult {
            const q = x.query(s) orelse return .{ .status = .refused };
            const page_tokens: usize = x.pages.layout.page_tokens;
            if (at == 0 or at % page_tokens != 0) return .{ .status = .refused };
            if (radix.support.hasCheckpoint(&x.store, q, @intCast(at))) return .{ .status = .already_retained };
            // The intermediate prefill path does not compute logits; new checkpoints cannot resume a reply yet.
            if (!slot.has_logits) return .{ .status = .refused };
            const lane = slot.state.paged.?.lane;
            const n = at / page_tokens;
            const ids = x.pages.ids(lane);
            if (n > ids.len) return .{ .status = .refused };
            const path = try x.a.alloc(u32, n);
            defer x.a.free(path);
            const retained = [_]radix.Retained{.{ .base = 0, .ids = &.{} }};
            var owner: Owner = .{ .slot = slot, .tokens = s.prompt(), .at = at };
            const kept = x.store.keepParts(q, @intCast(at), &owner, ids[0..n], &retained, path);
            if (!x.e.healthy()) return error.Qwen4EngineFailed;
            for (path[0..kept.shared], 0..) |id, i| x.pages.share(lane, i, id) catch |err| {
                // The tree already owns the retained page; fail closed until its queued table write is drained.
                x.e.fail();
                slot.state.poison();
                return err;
            };
            return .{
                .attempted = true,
                .status = if (!kept.held) .refused else if (kept.inserted) .retained else .already_retained,
            };
        }

        fn of(ptr: *anyopaque) *Self {
            return @ptrCast(@alignCast(ptr));
        }

        fn snapshotSize(ptr: *anyopaque, group: u32, _: u32) u64 {
            const x = of(ptr);
            return if (group == 0) x.snapshot_bytes else std.math.maxInt(u64);
        }

        fn copyPart(ptr: *anyopaque, owner: ?*anyopaque, group: u32, at: u32, dst: Part) anyerror!void {
            const x = of(ptr);
            const o: *Owner = @ptrCast(@alignCast(owner orelse return error.Qwen4PrefixOwner));
            if (group != 0 or o.at != @as(usize, at) or o.slot.state.pos != @as(usize, at) or !o.slot.has_logits) return error.Qwen4PrefixPhase;
            x.copySnapshot(o.slot, dst.ids, dst.bytes, true) catch |err| {
                x.e.fail();
                o.slot.state.poison();
                return err;
            };
        }

        fn restorePart(ptr: *anyopaque, owner: ?*anyopaque, group: u32, src: Part) anyerror!void {
            const x = of(ptr);
            const o: *Owner = @ptrCast(@alignCast(owner orelse return error.Qwen4PrefixOwner));
            if (group != 0 or src.bytes != x.snapshot_bytes or o.at > o.slot.state.layout.capacity or o.tokens.len < o.at or o.slot.state.pos != 0 or o.slot.state.rows != 0 or o.slot.state.base_valid) return error.Qwen4PrefixSnapshot;
            x.copySnapshot(o.slot, src.ids, src.bytes, false) catch |err| {
                x.e.fail();
                o.slot.state.poison();
                return err;
            };
            const state = &o.slot.state;
            @memcpy(state.tokens[0..o.at], o.tokens[0..o.at]);
            state.pos = o.at;
            state.base_pos = o.at;
            state.rows = 0;
            state.base_valid = false;
            state.recorded = @splat(false);
            state.phase = .ready;
            o.slot.has_logits = true;
        }

        fn copyRows(_: *anyopaque, _: ?*anyopaque, _: u32, _: u32, _: u32, _: u32) anyerror!void {
            return error.Qwen4PrefixRows;
        }

        fn fence(ptr: *anyopaque, owner: ?*anyopaque) void {
            const x = of(ptr);
            x.e.backend.drain() catch {
                x.e.fail();
                if (owner) |p| {
                    const o: *Owner = @ptrCast(@alignCast(p));
                    o.slot.state.poison();
                }
            };
        }

        fn copySnapshot(x: *Self, slot: *E.Slot, ids: []const u32, bytes: u64, save: bool) !void {
            const state_bytes = slot.state.layout.state_bytes;
            const logits_bytes = x.e.plan.last_logits;
            const total = try std.math.add(usize, state_bytes, logits_bytes);
            if (bytes != x.snapshot_bytes or @as(u64, @intCast(total)) != bytes or ids.len == 0) return error.Qwen4PrefixSnapshot;
            const page_bytes = x.pages.pool_layout.pageBytes();
            const expected_pages = std.math.cast(usize, try std.math.divCeil(u64, bytes, page_bytes)) orelse return error.Qwen4PrefixSnapshot;
            if (ids.len != expected_pages) return error.Qwen4PrefixSnapshot;
            for (ids, 0..) |id, i| {
                if (id >= x.pages.pool.total() or x.pages.pool.holders(id) == 0 or std.mem.indexOfScalar(u32, ids[0..i], id) != null) return error.Qwen4PrefixSnapshot;
            }
            if (save) try x.zeroPart(ids, 0, state_bytes);
            for (slot.state.layout.layers[0..slot.state.layout.count]) |layer| for ([_]@import("state_layout.zig").Range{ layer.conv, layer.recurrent, layer.ple }) |range| {
                if (range.bytes == 0) continue;
                const live = try slot.state.current(range);
                try x.copyPartSpan(ids, range.offset, live.buffer, live.offset, range.bytes, save);
            };
            try x.copyPartSpan(ids, state_bytes, slot.last, 0, logits_bytes, save);
        }

        fn zeroPart(x: *Self, ids: []const u32, part_offset: usize, bytes: usize) !void {
            const page_bytes = std.math.cast(usize, x.pages.pool_layout.pageBytes()) orelse return error.Qwen4PrefixSnapshot;
            var done: usize = 0;
            while (done < bytes) {
                const logical = try std.math.add(usize, part_offset, done);
                const page_index = logical / page_bytes;
                if (page_index >= ids.len) return error.Qwen4PrefixSnapshot;
                const in_page = logical % page_bytes;
                const id = ids[page_index];
                if (id >= x.pages.pool.total()) return error.Qwen4PrefixSnapshot;
                const page_base = std.math.cast(usize, try std.math.mul(u64, @as(u64, id), x.pages.pool_layout.pageBytes())) orelse return error.Qwen4PrefixSnapshot;
                const n = @min(bytes - done, page_bytes - in_page);
                try x.e.backend.zero(x.pages.arena, try std.math.add(usize, page_base, in_page), n);
                done += n;
            }
        }

        fn copyPartSpan(x: *Self, ids: []const u32, part_offset: usize, live: E.Storage.Buffer, live_offset: usize, bytes: usize, save: bool) !void {
            const page_bytes = std.math.cast(usize, x.pages.pool_layout.pageBytes()) orelse return error.Qwen4PrefixSnapshot;
            var done: usize = 0;
            while (done < bytes) {
                const logical = try std.math.add(usize, part_offset, done);
                const page_index = logical / page_bytes;
                if (page_index >= ids.len) return error.Qwen4PrefixSnapshot;
                const in_page = logical % page_bytes;
                const id = ids[page_index];
                if (id >= x.pages.pool.total()) return error.Qwen4PrefixSnapshot;
                const page_base = std.math.cast(usize, try std.math.mul(u64, @as(u64, id), x.pages.pool_layout.pageBytes())) orelse return error.Qwen4PrefixSnapshot;
                const n = @min(bytes - done, page_bytes - in_page);
                const page_offset = try std.math.add(usize, page_base, in_page);
                const source_offset = try std.math.add(usize, live_offset, done);
                if (save) try x.e.backend.copy(x.pages.arena, page_offset, live, source_offset, n) else try x.e.backend.copy(live, source_offset, x.pages.arena, page_offset, n);
                done += n;
            }
        }

        fn noLegacyBytes(_: *anyopaque, _: u32) u64 {
            return 0;
        }
        fn noLegacySave(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!radix.Saved {
            return error.Qwen4UnexpectedLegacySnapshot;
        }
        fn noLegacyRestore(_: *anyopaque, _: ?*anyopaque, _: radix.Saved) anyerror!void {
            return error.Qwen4UnexpectedLegacySnapshot;
        }
        fn noLegacyDrop(_: *anyopaque, _: radix.Saved) void {}

        const family: radix.Snapshots.VTable = .{ .bytes = noLegacyBytes, .save = noLegacySave, .restore = noLegacyRestore, .drop = noLegacyDrop };
        const part_hooks: radix.PartHooks.VTable = .{ .bytes = snapshotSize, .copy = copyPart, .restore = restorePart, .copy_rows = copyRows, .fence = fence };
    };
}

fn namespaceFor(model_key: [32]u8) u64 {
    var hash = std.hash.Wyhash.init(0);
    hash.update("qwen4-prefix-v2");
    hash.update(&model_key);
    return hash.final();
}

pub const PrefixIdentity = struct {
    prompt_only: bool = false,
    prompt_logprobs: bool = false,
    untaught: bool = false,
    private_scope: bool = false,
    keep_lifetime: bool = false,
    memory: bool = false,
    images: usize = 0,
    audios: usize = 0,
    decode_spans: usize = 0,
    prompt: []const u32,
    key: []const u32,
    salted_key: ?u64 = null,
};

/// One exact identity rule is shared by request admission and the separate imprint API.
pub fn identityEligible(identity: PrefixIdentity) bool {
    if (identity.prompt_only or identity.prompt_logprobs or identity.untaught or identity.private_scope or identity.keep_lifetime or identity.memory) return false;
    if (identity.images != 0 or identity.audios != 0 or identity.decode_spans != 0) return false;
    if (std.mem.eql(u32, identity.key, identity.prompt)) return true;
    const salt = identity.salted_key orelse return false;
    return salt != 0 and @import("engine_api").cache_salt_key.matches(identity.prompt, identity.key, salt);
}

/// Qwen4 stores request prefixes under raw token words plus the exact salt namespace.
pub fn requestPrefixKey(r: anytype) []const u32 {
    return if (r.cacheSalt() != null) r.prompt else r.cacheKey();
}

/// The host resolves this once before admission; its result follows the request into the stream.
pub fn resolveRequestPolicy(r: anytype) bool {
    return identityEligible(.{
        .prompt_only = r.promptOnly(),
        .prompt_logprobs = r.prompt_logprobs != null,
        .untaught = r.untaught,
        .private_scope = r.scope != 0,
        .keep_lifetime = r.keep_s != 0,
        .memory = r.memory_query.len != 0,
        .images = r.images.len,
        .audios = r.audios.len,
        .decode_spans = r.decode_spans.len,
        .prompt = r.prompt,
        .key = r.cacheKey(),
        .salted_key = r.cacheSalt(),
    });
}

/// Qwen4's exact-text radix policy, applied only by Qwen4's shared-store host.
pub fn askIdentityEligible(ask: *const @import("engine_api").ImprintAsk) bool {
    const raw = if (ask.raw_prompt.len == 0) ask.prompt else ask.raw_prompt;
    return identityEligible(.{
        .prompt_only = ask.prompt_only,
        .prompt_logprobs = ask.prompt_logprobs,
        .untaught = ask.untaught,
        .private_scope = ask.scope != 0,
        .keep_lifetime = ask.keep_seconds != 0,
        .memory = ask.memory_modified,
        .images = ask.images.len,
        .audios = @intFromBool(ask.has_audio),
        .decode_spans = ask.spans.len,
        .prompt = raw,
        .key = ask.prompt,
        .salted_key = ask.salt,
    });
}

/// Intermediate checkpoints need a saved last-row logit to resume generation.
pub fn shouldComputeCheckpointLogits(planned: bool, query_eligible: bool, at: usize, prompt_len: usize, page_tokens: usize) bool {
    return planned and query_eligible and page_tokens > 0 and at > 0 and at < prompt_len and at % page_tokens == 0;
}

test "Qwen4 prefix admission rejects prompt-only and non-identical request identities" {
    const tokens = [_]u32{ 3, 5, 8 };
    const base: PrefixIdentity = .{ .prompt = &tokens, .key = &tokens };
    try std.testing.expect(identityEligible(base));
    try std.testing.expect(!identityEligible(.{ .prompt_only = true, .prompt = &tokens, .key = &tokens }));
    try std.testing.expect(!identityEligible(.{ .prompt_logprobs = true, .prompt = &tokens, .key = &tokens }));
    try std.testing.expect(!identityEligible(.{ .untaught = true, .prompt = &tokens, .key = &tokens }));
    try std.testing.expect(!identityEligible(.{ .private_scope = true, .prompt = &tokens, .key = &tokens }));
    try std.testing.expect(!identityEligible(.{ .keep_lifetime = true, .prompt = &tokens, .key = &tokens }));
    try std.testing.expect(!identityEligible(.{ .memory = true, .prompt = &tokens, .key = &tokens }));
    try std.testing.expect(!identityEligible(.{ .images = 1, .prompt = &tokens, .key = &tokens }));
    try std.testing.expect(!identityEligible(.{ .audios = 1, .prompt = &tokens, .key = &tokens }));
    try std.testing.expect(!identityEligible(.{ .decode_spans = 1, .prompt = &tokens, .key = &tokens }));
    try std.testing.expect(!identityEligible(.{ .prompt = &tokens, .key = &.{ 3, 5, 9 } }));
}

test "Qwen4 request prefix policy resolves every request control once" {
    const Request = @import("engine_api").Request;
    const prompt = [_]u32{ 3, 5, 8 };
    const changed = [_]u32{ 3, 5, 9 };
    var request: Request = .{ .prompt = &prompt, .max_tokens = 4 };
    try std.testing.expect(resolveRequestPolicy(&request));

    request.prompt_logprobs = 1;
    try std.testing.expect(!resolveRequestPolicy(&request));
    request.prompt_logprobs = null;
    request.scope = 17;
    try std.testing.expect(!resolveRequestPolicy(&request));
    request.scope = 0;
    request.keep_s = 1;
    try std.testing.expect(!resolveRequestPolicy(&request));
    request.keep_s = 0;
    request.memory_query = &prompt;
    try std.testing.expect(!resolveRequestPolicy(&request));
    request.memory_query = &.{};
    request.cache_key = &changed;
    try std.testing.expect(!resolveRequestPolicy(&request));
    request.cache_key = &prompt;
    request.decode_spans = &.{.{ 1, 3 }};
    try std.testing.expect(!resolveRequestPolicy(&request));
    request.decode_spans = &.{};
    request.untaught = true;
    try std.testing.expect(!resolveRequestPolicy(&request));
}

test "Qwen4 request prefix policy accepts only the server salted-key transform" {
    const Request = @import("engine_api").Request;
    const prompt = [_]u32{ 3, 5, 8, 13, 21, 34 };
    const salt: u64 = 0x6453;
    const key = try @import("engine_api").cache_salt_key.salted(std.testing.allocator, &prompt, salt);
    defer std.testing.allocator.free(key);
    var request: Request = .{ .prompt = &prompt, .max_tokens = 4, .salted = true, .cache_salt = salt, .cache_key = key };
    try std.testing.expect(resolveRequestPolicy(&request));
    try std.testing.expectEqualSlices(u32, &prompt, requestPrefixKey(&request));
    request.cache_key = &prompt;
    try std.testing.expect(resolveRequestPolicy(&request));
    request.cache_key = key;
    request.cache_salt += 1;
    try std.testing.expect(!resolveRequestPolicy(&request));
}

test "Qwen4 shared imprint policy is family-local and exact-text only" {
    const words = [_]u32{ 3, 5, 8, 13 };
    var ask: @import("engine_api").ImprintAsk = .{ .op = .where, .prompt = &words, .raw_prompt = &words };
    try std.testing.expect(askIdentityEligible(&ask));
    ask.spans = &.{.{ 2, 4 }};
    try std.testing.expect(!askIdentityEligible(&ask));
    ask.spans = &.{};
    ask.prompt_logprobs = true;
    try std.testing.expect(!askIdentityEligible(&ask));
    ask.prompt_logprobs = false;
    ask.memory_modified = true;
    try std.testing.expect(!askIdentityEligible(&ask));
    ask.memory_modified = false;
    ask.scope = 4;
    try std.testing.expect(!askIdentityEligible(&ask));
    ask.scope = 0;
    ask.keep_seconds = 5;
    try std.testing.expect(!askIdentityEligible(&ask));
    ask.keep_seconds = 0;
    ask.prompt = &.{ 9, 5, 8, 13 };
    try std.testing.expect(!askIdentityEligible(&ask));
}

test "Qwen4 prefix namespace is derived from the complete engine model key" {
    const first: [32]u8 = @splat(0);
    var second = first;
    second[0] = 1;
    try std.testing.expectEqual(namespaceFor(first), namespaceFor(first));
    try std.testing.expect(namespaceFor(first) != namespaceFor(second));
}

test "Qwen4 prefix head rows are selected only for planned page-aligned intermediate checkpoints" {
    try std.testing.expect(shouldComputeCheckpointLogits(true, true, 256, 700, 256));
    try std.testing.expect(!shouldComputeCheckpointLogits(false, true, 256, 700, 256));
    try std.testing.expect(!shouldComputeCheckpointLogits(true, false, 256, 700, 256));
    try std.testing.expect(!shouldComputeCheckpointLogits(true, true, 255, 700, 256));
    try std.testing.expect(!shouldComputeCheckpointLogits(true, true, 700, 700, 256));
}
