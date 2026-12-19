//! Qwen4 page work stays stream-ordered; failed drains quarantine pages until recovery proves completion.
const std = @import("std");
const kv = @import("core").kv_pool;
const admission = @import("native_admission.zig");
const cfg = @import("config.zig");
const layout_mod = @import("kv_pages.zig");
const state_layout_mod = @import("state_layout.zig");
const kv_runs = @import("kv_runs.zig");
const Allocator = std.mem.Allocator;

pub fn Pages(comptime B: type) type {
    return struct {
        const Self = @This();
        const TableContext = struct { pages: *Self, lane: usize };
        pub const Address = struct { page_id: u32, offset: usize, bytes: usize };
        pub const MutationOutcome = union(enum) {
            committed,
            rolled_back: anyerror,
            quarantined: anyerror,

            pub fn check(outcome: MutationOutcome) anyerror!void {
                switch (outcome) {
                    .committed => {},
                    .rolled_back => |err| return err,
                    .quarantined => |err| return err,
                }
            }
        };

        a: Allocator,
        backend: *B,
        layout: layout_mod.Page,
        pool_layout: kv.Layout,
        state_layout: state_layout_mod.Layout,
        state_frames: usize,
        pool: kv.Pool,
        frame_runs: ?kv_runs.Runs = null,
        frame_leases: []kv.Lease,
        arena: B.Buffer,
        tables: B.Buffer,
        leases: []kv.Lease,
        writers: []TableContext,
        most_pages: usize,

        pub fn initForPlan(
            a: Allocator,
            backend: *B,
            c: *const cfg.Config,
            state_layout: state_layout_mod.Layout,
            plan: admission.Plan,
            options: admission.Options,
        ) !*Self {
            const layout = try layout_mod.Page.layout(c, plan.page_tokens);
            const state_frames = try std.math.add(usize, options.window, 2);
            const run_bytes = try std.math.mul(usize, state_frames, state_layout.state_bytes);
            const pool_layout = layout.poolLayout(plan.page_fixed_bytes, 0, run_bytes);
            return init(a, backend, layout, pool_layout, state_layout, state_frames, options.streams, @intCast(options.capacity), plan.page_count, plan.page_budget);
        }

        /// Allocates one packed page arena and a device page table for each lane.
        pub fn init(
            a: Allocator,
            backend: *B,
            layout: layout_mod.Page,
            pool_layout: kv.Layout,
            state_layout: state_layout_mod.Layout,
            state_frames: usize,
            lanes: usize,
            max_tokens: u64,
            page_count: usize,
            budget: u64,
        ) !*Self {
            if (lanes == 0 or page_count == 0 or page_count > std.math.maxInt(u32)) return error.Qwen4PagedCapacity;
            if (pool_layout.page_tokens != layout.page_tokens or pool_layout.pageBytes() != layout.page_bytes) return error.Qwen4PagedLayout;
            if (state_frames == 0 or state_layout.state_bytes == 0) return error.Qwen4PagedLayout;
            const most_pages = pool_layout.pages(max_tokens);
            const state_bytes = try std.math.mul(usize, state_frames, state_layout.state_bytes);
            const page_bytes = std.math.cast(usize, pool_layout.pageBytes()) orelse return error.Qwen4PagedCapacity;
            const state_pages = state_bytes / page_bytes + @intFromBool(state_bytes % page_bytes != 0);
            if (most_pages == 0 or most_pages > std.math.maxInt(u32)) return error.Qwen4PagedCapacity;
            const arena_bytes = std.math.cast(usize, try std.math.mul(u64, page_count, pool_layout.pageBytes())) orelse return error.Qwen4PagedCapacity;
            const table_words = try std.math.mul(usize, lanes, most_pages);
            const table_bytes = try std.math.mul(usize, table_words, @sizeOf(u32));
            const charged = try std.math.add(u64, try B.allocationBytes(arena_bytes), try B.allocationBytes(table_bytes));
            if (charged > budget) return error.Qwen4PagedBudget;

            const p = try a.create(Self);
            errdefer a.destroy(p);
            const arena = try backend.allocate(arena_bytes);
            errdefer backend.release(arena);
            const tables = try backend.allocate(table_bytes);
            errdefer backend.release(tables);
            var pool = try kv.Pool.init(a, page_count, pool_layout.pageBytes());
            errdefer pool.deinit();
            const leases = try a.alloc(kv.Lease, lanes);
            errdefer a.free(leases);
            @memset(leases, .{});
            const writers = try a.alloc(TableContext, lanes);
            errdefer a.free(writers);
            const frame_leases = try a.alloc(kv.Lease, lanes);
            errdefer a.free(frame_leases);
            @memset(frame_leases, .{});
            p.* = .{
                .a = a,
                .backend = backend,
                .layout = layout,
                .pool_layout = pool_layout,
                .state_layout = state_layout,
                .state_frames = state_frames,
                .pool = pool,
                .frame_leases = frame_leases,
                .arena = arena,
                .tables = tables,
                .leases = leases,
                .writers = writers,
                .most_pages = most_pages,
            };
            p.frame_runs = try kv_runs.Runs.init(a, &p.pool, lanes);
            // Release every earlier lane's state run if a later run cannot be admitted.
            errdefer {
                if (p.frame_runs) |*runs| {
                    for (0..lanes) |lane| {
                        if (runs.of(lane) != null) runs.releaseRun(lane) catch {};
                        runs.finish(lane, &p.frame_leases[lane]) catch {};
                    }
                    runs.deinit(a);
                }
            }
            errdefer for (p.leases) |*lease| p.pool.finish(lease);
            for (writers, 0..) |*w, lane| w.* = .{ .pages = p, .lane = lane };
            for (0..lanes) |lane| {
                _ = (try p.frame_runs.?.claimRun(lane, &p.frame_leases[lane], state_pages, state_pages)) orelse return error.LaneMemory;
            }
            return p;
        }

        /// Releases page leases and device buffers after the caller has drained their queue.
        pub fn deinit(p: *Self) void {
            for (p.leases) |*lease| p.pool.finish(lease);
            if (p.frame_runs) |*runs| {
                for (0..p.frame_leases.len) |lane| {
                    if (runs.of(lane) != null) runs.releaseRun(lane) catch unreachable;
                    runs.finish(lane, &p.frame_leases[lane]) catch unreachable;
                }
                runs.deinit(p.a);
            }
            p.a.free(p.frame_leases);
            p.a.free(p.writers);
            p.a.free(p.leases);
            p.pool.deinit();
            p.backend.release(p.tables);
            p.backend.release(p.arena);
            p.a.destroy(p);
        }

        /// The table callback the core pool writes whenever this lane takes or adopts pages.
        pub fn table(p: *Self, lane: usize) kv.Table {
            return .{ .ctx = &p.writers[lane], .write = writeTable };
        }

        fn writeTable(ctx: *anyopaque, page_ids: []const u32, from: usize) anyerror!void {
            const w: *TableContext = @ptrCast(@alignCast(ctx));
            if (w.pages.pool.quarantined.load(.acquire)) return error.PoolQuarantined;
            if (from > page_ids.len or page_ids.len > w.pages.most_pages) return error.Qwen4PagedTable;
            for (page_ids[from..]) |id| if (id >= w.pages.pool.total()) return error.Qwen4PagedPageId;
            const first = try std.math.add(usize, try std.math.mul(usize, w.lane, w.pages.most_pages), from);
            const offset = try std.math.mul(usize, first, @sizeOf(u32));
            w.pages.backend.write(w.pages.tables, offset, std.mem.sliceAsBytes(page_ids[from..])) catch |err| {
                w.pages.backend.drain() catch {
                    w.pages.pool.quarantine();
                    return err;
                };
                // Clear transaction slots after a partial upload; quarantine if the repair cannot be proven safe.
                const invalid = w.pages.a.alloc(u32, page_ids.len - from) catch {
                    w.pages.pool.quarantine();
                    return err;
                };
                defer w.pages.a.free(invalid);
                @memset(invalid, kv.retirement.none);
                w.pages.backend.write(w.pages.tables, offset, std.mem.sliceAsBytes(invalid)) catch {
                    w.pages.pool.quarantine();
                    w.pages.backend.drain() catch {};
                    return err;
                };
                w.pages.backend.drain() catch {
                    w.pages.pool.quarantine();
                    return err;
                };
                return err;
            };
        }

        /// The table's byte offset and maximum live extent for an attention launch.
        pub fn tableView(p: *const Self, lane: usize) struct { offset: usize, bytes: usize } {
            return .{ .offset = lane * p.most_pages * @sizeOf(u32), .bytes = p.most_pages * @sizeOf(u32) };
        }

        /// Feasibility helper for pool tests; production admission uses the host's priced ledger and `admit` promise.
        pub fn canSchedule(p: *const Self, prompt: u32, max_tokens: u32) bool {
            const tokens = @as(u64, prompt) + @as(u64, max_tokens);
            const need = p.pool_layout.pages(tokens);
            if (need > p.most_pages or need > p.pool.total()) return true;
            return p.pool.fits(need);
        }

        /// Reserve the pages this lane may use before it mutates the page table.
        pub fn admit(p: *Self, lane: usize, need: usize, write_from: usize) !void {
            if (p.pool.quarantined.load(.acquire)) return error.LaneMemory;
            if (need > p.most_pages) return error.Qwen4PagedCapacity;
            const lease = &p.leases[lane];
            const page_tokens: usize = p.layout.page_tokens;
            const admitted_rows = try std.math.mul(usize, need, page_tokens);
            if (write_from > admitted_rows) return error.Qwen4PagedCapacity;
            const missing = need -| lease.ids.items.len;
            const first = @min(lease.ids.items.len, write_from / page_tokens);
            const stop = @min(lease.ids.items.len, need);
            var copies: usize = 0;
            if (first < stop) for (lease.ids.items[first..stop]) |id| {
                copies += @intFromBool(id != @import("core").kv_pool.retirement.none and p.pool.holders(id) > 1);
            };
            const reserve = try std.math.add(usize, missing, copies);
            if (lease.promised < reserve) try p.pool.promise(lease, reserve - lease.promised);
            if (p.pool.quarantined.load(.acquire)) return error.LaneMemory;
        }

        /// Prepare all cache rows a forward will write, copying a shared partial prefix page before mutation.
        pub fn prepareWrite(p: *Self, lane: usize, start: usize, rows: usize) !void {
            if (p.pool.quarantined.load(.acquire)) return error.PoolQuarantined;
            if (rows == 0) return error.Qwen4PagedCapacity;
            const end = try std.math.add(usize, start, rows);
            const need = p.pool_layout.pages(@intCast(end));
            if (end > p.most_pages * p.layout.page_tokens or need > p.most_pages) return error.Qwen4PagedCapacity;
            const lease = &p.leases[lane];
            const existing = lease.ids.items.len;
            const first = start / p.layout.page_tokens;
            const last = (end - 1) / p.layout.page_tokens;
            var copies: usize = 0;
            if (first < existing) {
                const stop = @min(last + 1, existing);
                for (lease.ids.items[first..stop]) |id| copies += @intFromBool(p.pool.holders(id) > 1);
            }
            const new_pages = need -| existing;
            const reserve = try std.math.add(usize, new_pages, copies);
            if (lease.promised < reserve) return error.Qwen4PageAdmissionUnderestimated;

            if (first < existing) {
                const stop = @min(last + 1, existing);
                for (first..stop) |index| if (p.pool.holders(lease.ids.items[index]) > 1) {
                    switch (p.copyOnWrite(lane, index)) {
                        .committed => {},
                        .rolled_back => |err| return err,
                        .quarantined => |err| return err,
                    }
                };
            }
            try p.pool.cover(lease, need, p.table(lane));
            if (p.pool.quarantined.load(.acquire)) return error.PoolQuarantined;
        }

        /// Page replacement reports whether ownership committed, rolled back, or remains quarantined.
        fn copyOnWrite(p: *Self, lane: usize, index: usize) MutationOutcome {
            if (p.pool.quarantined.load(.acquire)) return .{ .quarantined = error.PoolQuarantined };
            const lease = &p.leases[lane];
            const old = lease.ids.items[index];
            const page_bytes = std.math.cast(usize, p.pool_layout.pageBytes()) orelse return .{ .rolled_back = error.Qwen4PagedCapacity };
            const from = std.math.cast(usize, std.math.mul(u64, @as(u64, old), p.pool_layout.pageBytes()) catch return .{ .rolled_back = error.Qwen4PagedCapacity }) orelse return .{ .rolled_back = error.Qwen4PagedCapacity };
            const table_index = std.math.add(usize, std.math.mul(usize, lane, p.most_pages) catch return .{ .rolled_back = error.Qwen4PagedCapacity }, index) catch return .{ .rolled_back = error.Qwen4PagedCapacity };
            const table_offset = std.math.mul(usize, table_index, @sizeOf(u32)) catch return .{ .rolled_back = error.Qwen4PagedCapacity };
            const new = p.pool.take(lease) catch |err| return if (err == error.PoolQuarantined) .{ .quarantined = err } else .{ .rolled_back = err };
            const to = std.math.cast(usize, std.math.mul(u64, @as(u64, new), p.pool_layout.pageBytes()) catch {
                p.discardPrivate(lease, new);
                return .{ .rolled_back = error.Qwen4PagedCapacity };
            }) orelse {
                p.discardPrivate(lease, new);
                return .{ .rolled_back = error.Qwen4PagedCapacity };
            };
            p.backend.copy(p.arena, to, p.arena, from, page_bytes) catch |err| {
                p.backend.drain() catch {
                    p.pool.quarantine();
                    return .{ .quarantined = err };
                };
                p.discardPrivate(lease, new);
                return .{ .rolled_back = err };
            };
            p.backend.write(p.tables, table_offset, std.mem.asBytes(&new)) catch |err| {
                p.backend.drain() catch {
                    p.pool.quarantine();
                    return .{ .quarantined = err };
                };
                p.backend.write(p.tables, table_offset, std.mem.asBytes(&old)) catch |restore_err| {
                    // A failed repair leaves table ownership uncertain, so keep both pages and quarantine.
                    p.pool.quarantine();
                    p.backend.drain() catch {
                        return .{ .quarantined = restore_err };
                    };
                    return .{ .quarantined = restore_err };
                };
                p.backend.drain() catch {
                    p.pool.quarantine();
                    return .{ .quarantined = err };
                };
                p.discardPrivate(lease, new);
                return .{ .rolled_back = err };
            };
            lease.ids.items[index] = new;
            _ = lease.ids.pop();
            p.pool.unlease(old);
            return .committed;
        }

        /// A failed queued operation keeps its page leased unless a drain proved it safe to reuse.
        fn discardPrivate(p: *Self, lease: *kv.Lease, id: u32) void {
            std.debug.assert(lease.ids.items.len > 0 and lease.ids.items[lease.ids.items.len - 1] == id);
            p.pool.trim(lease, lease.ids.items.len - 1);
        }

        /// Ensure the lane's table covers a prefix of `tokens`, taking promised pages as needed.
        pub fn coverOutcome(p: *Self, lane: usize, tokens: u64) MutationOutcome {
            p.pool.cover(&p.leases[lane], p.pool_layout.pages(tokens), p.table(lane)) catch |err| {
                return if (p.pool.quarantined.load(.acquire)) .{ .quarantined = err } else .{ .rolled_back = err };
            };
            if (p.pool.quarantined.load(.acquire)) return .{ .quarantined = error.PoolQuarantined };
            return .committed;
        }
        pub fn cover(p: *Self, lane: usize, tokens: u64) anyerror!void {
            try p.coverOutcome(lane, tokens).check();
        }

        /// Adopt prefix pages before a lane's suffix; failed drains retain their references until recovery.
        pub fn adoptOutcome(p: *Self, lane: usize, page_ids: []const u32) MutationOutcome {
            const lease = &p.leases[lane];
            if (lease.ids.items.len != 0 or lease.promised != 0 or page_ids.len > p.most_pages) {
                for (page_ids) |id| p.pool.release(id);
                return if (p.pool.quarantined.load(.acquire)) .{ .quarantined = error.PoolQuarantined } else .{ .rolled_back = error.Qwen4PagedAdoptState };
            }
            p.pool.adopt(lease, page_ids) catch |err| {
                return if (p.pool.quarantined.load(.acquire)) .{ .quarantined = err } else .{ .rolled_back = err };
            };
            if (p.pool.quarantined.load(.acquire)) return .{ .quarantined = error.PoolQuarantined };
            writeTable(&p.writers[lane], lease.ids.items, 0) catch |err| {
                // A failed drain retains the adopted lease until its queued upload is safe.
                p.backend.drain() catch {
                    p.pool.quarantine();
                    return .{ .quarantined = err };
                };
                if (p.pool.quarantined.load(.acquire)) return .{ .quarantined = err };
                // Finish without promising adopted pages that may still have a radix owner.
                p.pool.finish(lease);
                return .{ .rolled_back = err };
            };
            if (p.pool.quarantined.load(.acquire)) return .{ .quarantined = error.PoolQuarantined };
            return .committed;
        }
        pub fn adopt(p: *Self, lane: usize, page_ids: []const u32) anyerror!void {
            try p.adoptOutcome(lane, page_ids).check();
        }

        /// Replace one mapped page with a store-held page and queue the corresponding table update.
        pub fn shareOutcome(p: *Self, lane: usize, index: usize, id: u32) MutationOutcome {
            if (p.pool.quarantined.load(.acquire)) return .{ .quarantined = error.PoolQuarantined };
            const lease = &p.leases[lane];
            if (index >= lease.ids.items.len or id >= p.pool.total() or p.pool.holders(id) == 0) return .{ .rolled_back = error.Qwen4PagedShare };
            const old = lease.ids.items[index];
            const one = [_]u32{id};
            const first = std.math.add(usize, std.math.mul(usize, lane, p.most_pages) catch return .{ .rolled_back = error.Qwen4PagedCapacity }, index) catch return .{ .rolled_back = error.Qwen4PagedCapacity };
            const offset = std.math.mul(usize, first, @sizeOf(u32)) catch return .{ .rolled_back = error.Qwen4PagedCapacity };
            p.backend.write(p.tables, offset, std.mem.sliceAsBytes(&one)) catch |err| {
                p.backend.drain() catch {
                    p.pool.quarantine();
                    return .{ .quarantined = err };
                };
                p.backend.write(p.tables, offset, std.mem.asBytes(&old)) catch |repair_err| {
                    p.pool.quarantine();
                    p.backend.drain() catch {};
                    return .{ .quarantined = repair_err };
                };
                p.backend.drain() catch {
                    p.pool.quarantine();
                    return .{ .quarantined = err };
                };
                return .{ .rolled_back = err };
            };
            p.pool.share(lease, index, id) catch |err| {
                return if (p.pool.quarantined.load(.acquire)) .{ .quarantined = err } else .{ .rolled_back = err };
            };
            if (p.pool.quarantined.load(.acquire)) return .{ .quarantined = error.PoolQuarantined };
            return .committed;
        }
        pub fn share(p: *Self, lane: usize, index: usize, id: u32) anyerror!void {
            try p.shareOutcome(lane, index, id).check();
        }

        /// Call after queued readers so returned pages are not reused early.
        pub fn trim(p: *Self, lane: usize, tokens: u64) void {
            p.pool.trim(&p.leases[lane], p.pool_layout.pages(tokens));
        }

        /// Release this lane's promise and every page it owns.
        pub fn finish(p: *Self, lane: usize) void {
            p.pool.finish(&p.leases[lane]);
        }

        /// Drop request KV while keeping this lane's recurrent pieces on their state pages.
        pub fn clearLane(p: *Self, lane: usize) void {
            // Finish avoids promising radix-held request pages; recurrent frames use separate leases.
            p.pool.finish(&p.leases[lane]);
        }

        pub fn ids(p: *const Self, lane: usize) []const u32 {
            return p.leases[lane].ids.items;
        }

        /// Resolve one recurrent component from the lane's `Lease.state` page list.
        pub fn stateAddress(p: *const Self, lane: usize, frame: usize, range: state_layout_mod.Range) !Address {
            if (lane >= p.frame_leases.len or frame >= p.state_frames) return error.Qwen4PagedStateRun;
            const run = p.frame_runs.?.of(lane) orelse return error.Qwen4PagedStateRun;
            if (run.pages == 0 or run.start >= p.pool.total()) return error.Qwen4PagedStateRun;
            if (range.offset > p.state_layout.state_bytes or range.bytes > p.state_layout.state_bytes - range.offset) return error.Qwen4PagedStateRun;
            const page_bytes = p.pool_layout.pageBytes();
            const run_offset = try std.math.mul(u64, run.start, page_bytes);
            const frame_offset = try std.math.mul(usize, frame, p.state_layout.state_bytes);
            const within = try std.math.add(usize, frame_offset, range.offset);
            const offset = std.math.cast(usize, try std.math.add(u64, run_offset, @intCast(within))) orelse return error.Qwen4PagedCapacity;
            const run_bytes = try std.math.mul(usize, run.pages, std.math.cast(usize, page_bytes) orelse return error.Qwen4PagedCapacity);
            if (within > run_bytes or range.bytes > run_bytes - within) return error.Qwen4PagedStateRun;
            return .{ .page_id = run.start, .offset = offset, .bytes = range.bytes };
        }

        pub fn stateFrameOffset(p: *const Self, lane: usize, frame: usize) !usize {
            if (lane >= p.frame_leases.len or frame >= p.state_frames) return error.Qwen4PagedStateRun;
            const run = p.frame_runs.?.of(lane) orelse return error.Qwen4PagedStateRun;
            const page_bytes = std.math.cast(usize, p.pool_layout.pageBytes()) orelse return error.Qwen4PagedCapacity;
            const run_base = try std.math.mul(usize, run.start, page_bytes);
            return try std.math.add(usize, run_base, try std.math.mul(usize, frame, p.state_layout.state_bytes));
        }

        /// A strided multirow recurrent output inside one lane's standing frame run.
        pub fn stateSpanAddress(p: *const Self, lane: usize, frame: usize, range: state_layout_mod.Range, rows: usize, last_only: bool) !Address {
            if (lane >= p.frame_leases.len or frame >= p.state_frames or rows == 0) return error.Qwen4PagedStateRun;
            const required_frames = if (last_only) 1 else rows;
            if (required_frames > p.state_frames - frame) return error.Qwen4PagedStateRun;
            const run = p.frame_runs.?.of(lane) orelse return error.Qwen4PagedStateRun;
            if (range.offset > p.state_layout.state_bytes or range.bytes > p.state_layout.state_bytes - range.offset) return error.Qwen4PagedStateRun;
            const page_bytes = std.math.cast(usize, p.pool_layout.pageBytes()) orelse return error.Qwen4PagedCapacity;
            const run_bytes = try std.math.mul(usize, run.pages, page_bytes);
            const frame_offset = try std.math.mul(usize, frame, p.state_layout.state_bytes);
            const within = try std.math.add(usize, frame_offset, range.offset);
            const span_bytes = if (last_only) range.bytes else try std.math.add(usize, try std.math.mul(usize, rows - 1, p.state_layout.state_bytes), range.bytes);
            if (within > run_bytes or span_bytes > run_bytes - within) return error.Qwen4PagedStateRun;
            const run_base = try std.math.mul(usize, run.start, page_bytes);
            return .{
                .page_id = run.start,
                .offset = try std.math.add(usize, run_base, within),
                .bytes = span_bytes,
            };
        }

        /// Resolve a logical row through the lane's possibly noncontiguous page table.
        pub fn address(p: *const Self, lane: usize, layer: usize, component: layout_mod.Component, row: usize) !Address {
            const logical = try p.layout.location(layer, component, row);
            const ids_ = p.ids(lane);
            if (logical.page >= ids_.len) return error.Qwen4PagedUncovered;
            const id = ids_[logical.page];
            if (id >= p.pool.total()) return error.Qwen4PagedPageId;
            const base = std.math.cast(usize, try std.math.mul(u64, @as(u64, id), p.pool_layout.pageBytes())) orelse return error.Qwen4PagedCapacity;
            const offset = try std.math.add(usize, base, logical.offset);
            return .{ .page_id = id, .offset = offset, .bytes = logical.bytes };
        }

        pub fn idle(p: *const Self) bool {
            const state_bytes = std.math.mul(usize, p.state_frames, p.state_layout.state_bytes) catch return false;
            const page_bytes = std.math.cast(usize, p.pool_layout.pageBytes()) orelse return false;
            const expected_pages = state_bytes / page_bytes + @intFromBool(state_bytes % page_bytes != 0);
            var state_pages: usize = 0;
            for (p.leases) |lease| {
                if (lease.promised > 0 or lease.ids.items.len > 0) return false;
            }
            for (p.frame_leases, 0..) |lease, lane| {
                if (lease.promised != 0 or lease.ids.items.len != 0) return false;
                const run = p.frame_runs.?.of(lane) orelse return false;
                if (run.pages != expected_pages) return false;
                state_pages += run.pages;
            }
            const c = p.pool.census();
            return c.promised == 0 and c.pending == 0 and c.leased == state_pages and c.free + c.kept + c.leased == c.total;
        }
    };
}
