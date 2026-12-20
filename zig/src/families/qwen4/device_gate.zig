//! The real engine, GPU drawer and queued logit capture share one gate on Metal, CUDA and the host instrument.
const std = @import("std");
const fixture = @import("device_fixture.zig");
const cfg = @import("config.zig");
pub fn Gate(comptime G: type, comptime D: type, comptime L: type, comptime read: anytype) type {
    const E = @import("engine.zig").Engine(G);
    const B = G.Storage;
    return struct {
        const Self = @This();
        pub const Output = struct { logits: []u16, picks: []u32 };
        const TraceTap = @import("node_trace.zig");
        const TraceCapture = struct {
            const Entry = struct { name: []const u8, position: usize, width: usize, kind: TraceTap.Kind, buffer: B.Buffer };
            a: std.mem.Allocator,
            backend: *B,
            positions: []const usize,
            entries: std.ArrayList(Entry) = .empty,

            fn sink(c: *TraceCapture) TraceTap.Sink(B) {
                return .{ .ctx = c, .emit = emit };
            }
            fn emit(ctx: *anyopaque, name: []const u8, source: B.Buffer, offset: usize, rows: usize, width: usize, kind: TraceTap.Kind, first: usize) !void {
                const c: *TraceCapture = @ptrCast(@alignCast(ctx));
                if (rows == 0 or width == 0 or first > std.math.maxInt(usize) - rows) {
                    std.debug.print("FAIL QWEN4_TRACE_INVALID name={s} rows={d} width={d} first={d}\n", .{ name, rows, width, first });
                    return error.Qwen4TraceShape;
                }
                const elem: usize = if (kind == .bf16) 2 else 4;
                const row_bytes = try std.math.mul(usize, width, elem);
                for (c.positions) |position| {
                    if (position < first or position >= first + rows) continue;
                    try c.entries.ensureUnusedCapacity(c.a, 1);
                    const key = try c.a.dupe(u8, name);
                    var published = false;
                    errdefer if (!published) c.a.free(key);
                    const own = try c.backend.allocate(row_bytes);
                    c.entries.appendAssumeCapacity(.{ .name = key, .position = position, .width = width, .kind = kind, .buffer = own });
                    published = true;
                    const src = try std.math.add(usize, offset, try std.math.mul(usize, position - first, row_bytes));
                    try c.backend.copy(own, 0, source, src, row_bytes);
                }
            }
            fn close(c: *TraceCapture) !void {
                try c.backend.drain();
                for (c.entries.items) |entry| {
                    c.backend.release(entry.buffer);
                    c.a.free(entry.name);
                }
                c.entries.deinit(c.a);
            }
            fn same(want: *TraceCapture, got: *TraceCapture) !void {
                try want.backend.drain();
                try got.backend.drain();
                if (want.entries.items.len != got.entries.items.len) {
                    std.debug.print("FAIL QWEN4_TRACE_SHAPE paged={d} resident={d}\n", .{ want.entries.items.len, got.entries.items.len });
                    for (want.entries.items) |entry| std.debug.print("  paged {s} row={d} width={d} kind={t}\n", .{ entry.name, entry.position, entry.width, entry.kind });
                    for (got.entries.items) |entry| std.debug.print("  resident {s} row={d} width={d} kind={t}\n", .{ entry.name, entry.position, entry.width, entry.kind });
                    return error.Qwen4TraceShape;
                }
                const seen = try got.a.alloc(bool, got.entries.items.len);
                defer got.a.free(seen);
                @memset(seen, false);
                for (want.entries.items) |expected| {
                    var found: ?usize = null;
                    for (got.entries.items, 0..) |actual, i| {
                        if (seen[i] or expected.position != actual.position or expected.width != actual.width or expected.kind != actual.kind or !std.mem.eql(u8, expected.name, actual.name)) continue;
                        found = i;
                        break;
                    }
                    const i = found orelse return error.Qwen4TraceMissing;
                    seen[i] = true;
                    const bytes = try std.math.mul(usize, expected.width, if (expected.kind == .bf16) 2 else 4);
                    const a_bytes = try got.a.alloc(u8, bytes);
                    defer got.a.free(a_bytes);
                    const b_bytes = try got.a.alloc(u8, bytes);
                    defer got.a.free(b_bytes);
                    try read(want.backend, expected.buffer, a_bytes);
                    try read(got.backend, got.entries.items[i].buffer, b_bytes);
                    try fixture.same(u8, "paged CUDA storage trace == resident", a_bytes, b_bytes);
                }
                for (seen) |present| if (!present) return error.Qwen4TraceMissing;
            }
        };
        a: std.mem.Allocator,
        e: *E,
        d: *D,
        buffer: B.Buffer,
        const Capture = struct {
            gate: *Self,
            pub fn encode(c: @This(), _: *G, x: E.Tensor, items: []const E.Segment) !void {
                const s = c.gate;
                if (x.rows > 32 or x.kind != .bf16) return error.Qwen4DeviceCapture;
                try s.e.backend.copy(s.buffer, 0, x.buffer, x.offset, try x.bytes());
                var positions: [32]u64 = undefined;
                var at: usize = 0;
                for (items) |item| for (0..item.tokens.len) |r| {
                    positions[at] = item.state.pos + r;
                    at += 1;
                };
                if (at != x.rows) return error.Qwen4DeviceCapture;
                try s.d.draw(x, 0, positions[0..at], null, &.{});
            }
        };
        pub fn run(s: *Self, items: []const E.Segment) !Output {
            var count: usize = 0;
            for (items) |item| {
                count += item.tokens.len;
                if (item.state.paged) |paged| {
                    const end = try std.math.add(usize, item.state.pos, item.tokens.len);
                    try paged.pages.admit(paged.lane, paged.pages.pool_layout.pages(@intCast(end)), item.state.pos);
                }
            }
            const logits = try s.a.alloc(u16, count * s.e.c.vocab);
            const picks = try s.a.alloc(u32, count);
            var p: cfg.Problem = .{};
            try s.e.forward(items, Capture{ .gate = s }, &p);
            try s.e.backend.drain();
            try read(s.e.backend, s.buffer, std.mem.sliceAsBytes(logits));
            try s.d.read(0, picks);
            return .{ .logits = logits, .picks = picks };
        }
        pub fn one(s: *Self, slot: *E.Slot, tokens: []const u32) !Output {
            return s.run(&.{.{ .state = &slot.state, .tokens = tokens }});
        }
        pub fn equal(name: []const u8, want: Output, got: Output) !void {
            try fixture.same(u16, name, want.logits, got.logits);
            try fixture.same(u32, name, want.picks, got.picks);
        }
        pub fn slice(s: *const Self, out: Output, start: usize, end: usize) Output {
            return .{ .logits = out.logits[start * s.e.c.vocab .. end * s.e.c.vocab], .picks = out.picks[start..end] };
        }
        pub fn runAll(a: std.mem.Allocator, io: std.Io, b: *B, loader: anytype, d: *D) !void {
            return runAllWith(a, io, b, loader, d, false);
        }
        /// The same numeric and lane gate over Qwen4's shared page-backed KV state.
        pub fn runPaged(a: std.mem.Allocator, io: std.Io, b: *B, loader: anytype, d: *D) !void {
            return runAllWith(a, io, b, loader, d, true);
        }
        fn runAllWith(a: std.mem.Allocator, io: std.Io, b: *B, loader: anytype, d: *D, paged: bool) !void {
            var arena: std.heap.ArenaAllocator = .init(a);
            defer arena.deinit();
            const mem = arena.allocator();
            const config_text = if (@hasDecl(@TypeOf(loader), "config")) @TypeOf(loader).config else fixture.config;
            const capacity = if (@hasDecl(@TypeOf(loader), "capacity")) @TypeOf(loader).capacity else 32;
            const page_tokens = if (@hasDecl(@TypeOf(loader), "page_tokens")) @TypeOf(loader).page_tokens else 256;
            const check_oracle = if (@hasDecl(@TypeOf(loader), "check_oracle")) @TypeOf(loader).check_oracle else true;
            const file = try fixture.Fixture.openWithConfig(a, io, config_text);
            defer file.close();
            var p: cfg.Problem = .{};
            const e = @import("engine.zig").Engine(G).open(a, io, file.path, b, .{
                .capacity = capacity,
                .window = 16,
                .streams = 2,
                .budget = std.math.maxInt(u64),
                .page_tokens = if (paged) page_tokens else 0,
                .prefix_cache_bytes = if (paged) 32 * 1024 * 1024 else 0,
                .prefix_snaps = if (paged) 4 else null,
            }, &p, loader) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 engine open: {s}: {t}\n", .{ p.name(), err });
                return err;
            };
            var closed = false;
            defer if (!closed) e.close() catch {};
            if (paged and e.pages == null) return error.Qwen4PagedDeviceConfig;
            const buffer = try b.allocate(32 * e.c.vocab * 2);
            var released = false;
            defer if (!released) {
                if (b.drain()) |_| b.release(buffer) else |_| {}
            };
            var s: Self = .{ .a = mem, .e = e, .d = d, .buffer = buffer };
            const doc = try std.json.parseFromSlice(fixture.Oracle, mem, if (@hasDecl(@TypeOf(loader), "reference")) @TypeOf(loader).reference else fixture.reference, .{});
            const ids = doc.value.tokens;
            const left = try e.lease();
            const right = try e.lease();
            const baseline = try s.one(left, ids);
            if (check_oracle) try fixture.oracle(doc.value, baseline.logits, baseline.picks);
            try e.keep(left, ids.len);
            if (check_oracle and fixture.say == .all) std.debug.print("PASS qwen4 binary64: {d} logits and {d} GPU token picks\n", .{
                baseline.logits.len, baseline.picks.len,
            });
            for (0..5) |_| {
                try left.state.reset();
                try equal("repeat", baseline, try s.one(left, ids));
                try e.keep(left, ids.len);
            }
            for (1..ids.len) |cut| {
                try left.state.reset();
                const first = try s.one(left, ids[0..cut]);
                try e.keep(left, cut);
                try equal("prompt cut prefix", s.slice(baseline, 0, cut), first);
                try equal("prompt cut suffix", s.slice(baseline, cut, ids.len), try s.one(left, ids[cut..]));
                try e.keep(left, ids.len - cut);
                try left.state.reset();
                _ = try s.one(left, ids[0..cut]);
                try e.keep(left, cut);
                var saved = try @import("snapshot.zig").Snapshot(B).open(a, &left.state, @splat(17), std.math.maxInt(u64));
                defer saved.close() catch {};
                try saved.capture(&left.state, @splat(17));
                try right.state.reset();
                try saved.restore(&right.state, @splat(17));
                try equal("resumed suffix", s.slice(baseline, cut, ids.len), try s.one(right, ids[cut..]));
                try e.keep(right, ids.len - cut);
            }
            if (fixture.say == .all) std.debug.print(
                "PASS qwen4 prompt cuts and resumed == fresh: {d} cuts, every logit and token\n",
                .{ids.len - 1},
            );
            const other = [_]u32{ 19, 1, 4, 17, 9, 6, 12, 24, 8, 3, 5, 11 };
            try right.state.reset();
            const other_baseline = try s.one(right, &other);
            try e.keep(right, other.len);
            try left.state.reset();
            try right.state.reset();
            for (0..ids.len) |r| {
                const shared = try s.run(&.{ .{ .state = &left.state, .tokens = ids[r..][0..1] }, .{ .state = &right.state, .tokens = other[r..][0..1] } });
                try equal("concurrent left", s.slice(baseline, r, r + 1), s.slice(shared, 0, 1));
                try equal("concurrent right", s.slice(other_baseline, r, r + 1), s.slice(shared, 1, 2));
                try e.keep(left, 1);
                try e.keep(right, 1);
            }
            try left.state.reset();
            try right.state.reset();
            const paired = try s.run(&.{ .{ .state = &left.state, .tokens = ids }, .{ .state = &right.state, .tokens = &other } });
            try equal("concurrent packed left", baseline, s.slice(paired, 0, ids.len));
            try equal("concurrent packed right", other_baseline, s.slice(paired, ids.len, ids.len + other.len));
            try e.keep(left, ids.len);
            try e.keep(right, other.len);
            if (fixture.say == .all) std.debug.print(
                "PASS qwen4 concurrent == solo: unequal histories, single rows and packed prompts\n",
                .{},
            );
            for (0..ids.len) |accepted| {
                try left.state.reset();
                _ = try s.one(left, ids);
                try e.keep(left, accepted);
                try equal("partial acceptance", s.slice(baseline, accepted, ids.len), try s.one(left, ids[accepted..]));
                try e.keep(left, ids.len - accepted);
            }
            try left.state.reset();
            _ = try s.one(left, ids[0..7]);
            try left.state.abort();
            try equal("abort retry", baseline, try s.one(left, ids));
            try e.keep(left, ids.len);
            try e.release(left);
            try e.release(right);
            const prefix_parity = if (paged) try s.runPrefixRoundTrip(mem) else null;
            defer if (prefix_parity) |proof| proof.trace.close() catch {};
            try @import("device_lanes.zig").run(E, D, L, a, io, e, d, ids);
            try b.drain();
            b.release(buffer);
            released = true;
            try e.close();
            closed = true;
            if (prefix_parity) |proof| try runResidentParity(a, io, b, loader, file.path, capacity, d, proof);
            if (fixture.say != .all) return;
            std.debug.print("N/A qwen4 learned MTP: no declared head; positive MTP configs refuse admission\n", .{});
            std.debug.print("PASS qwen4 device{s}: {s}tokens, repeats, cuts, resume, concurrency, rollback and lane checks\n", .{
                if (paged) " paged" else "",
                if (check_oracle) "binary64, " else "resident parity, ",
            });
        }

        const PrefixProof = struct {
            tokens: []const u32,
            logits: []const u16,
            picks: []const u32,
            state: []const u8,
            last: []const u8,
            restored_at: usize,
            trace: *TraceCapture,
        };

        /// Exercise the real radix store over CUDA page-backed KV, including a retained state part.
        fn runPrefixRoundTrip(s: *Self, a: std.mem.Allocator) !PrefixProof {
            const prefix_mod = @import("prefix_store.zig");
            const Prefix = prefix_mod.Prefix(E);
            const Request = struct {
                tokens: []const u32,
                prompt_len: usize,
                history_len: u32,
                cache_salt: ?u64 = 0x6453,
                key: []const u32 = &.{},
                chunks: []const u32 = &.{},
                message_starts: []const u32 = &.{},
                images: []const u8 = &.{},
                decode_spans: []const u32 = &.{},
                untaught: bool = false,
                memory_active: bool = false,
                prefix_policy: enum { disabled, enabled } = .enabled,
                shared_prefixes: []const u32 = &.{},
                reuse: struct { marks: []const u32 = &.{} } = .{},
                pub fn prompt(r: *const @This()) []const u32 {
                    return r.tokens;
                }
                pub fn promptOnly(_: *const @This()) bool {
                    return false;
                }
            };

            if (s.e.pages == null or s.e.plan.prefix_pages == 0 or s.e.plan.prefix_snaps == 0) return error.Qwen4PrefixStoreNotEnabled;
            const key = @as([32]u8, @splat(0x64));
            const prefix = (try Prefix.open(a, s.e, key)) orelse return error.Qwen4PrefixStoreNotEnabled;
            defer prefix.deinit();

            const page_tokens: usize = s.e.pages.?.layout.page_tokens;
            if (s.e.o.capacity < 2 * page_tokens) return error.Qwen4PrefixGateCapacity;
            const n = 2 * page_tokens;
            const trace = try a.create(TraceCapture);
            trace.* = .{
                .a = a,
                .backend = s.e.backend,
                .positions = try a.dupe(usize, &.{ page_tokens - 1, page_tokens, page_tokens + 1, n - 1 }),
            };
            errdefer trace.close() catch {};
            const chunk_rows = s.e.o.window;
            const tokens = try a.alloc(u32, n);
            for (tokens, 0..) |*token, i| token.* = @intCast((i * 7 + 5) % s.e.c.vocab);
            const request: Request = .{ .tokens = tokens, .prompt_len = n, .history_len = @intCast(n) };
            const vocab = s.e.c.vocab;
            const cold_logits = try a.alloc(u16, n * vocab);
            const cold_picks = try a.alloc(u32, n);
            const slot = try s.e.lease();
            var slot_released = false;
            defer if (!slot_released) s.e.release(slot) catch s.e.fail();

            const trace_sink = trace.sink();
            s.e.trace = trace_sink;
            s.e.gpu.trace = trace_sink;
            defer {
                s.e.trace = null;
                s.e.gpu.trace = null;
            }
            var at: usize = 0;
            while (at < n) {
                const end = @min(n, at + chunk_rows);
                const out = try s.one(slot, tokens[at..end]);
                @memcpy(cold_logits[at * vocab .. end * vocab], out.logits);
                @memcpy(cold_picks[at..end], out.picks);
                try s.e.keep(slot, end - at);
                try s.e.backend.drain();
                at = end;
                if (at == page_tokens) {
                    const lane = slot.state.paged.?.lane;
                    const retained_id = s.e.pages.?.ids(lane)[0];
                    const checkpoint = try prefix.keep(&request, slot, at);
                    if (checkpoint.status == .refused) return error.Qwen4PrefixCheckpointRefused;
                    if (at == page_tokens) {
                        if (!checkpoint.attempted or checkpoint.status != .retained) return error.Qwen4PrefixCheckpointOutcome;
                        const duplicate = try prefix.keep(&request, slot, at);
                        if (duplicate.attempted or duplicate.status != .already_retained) return error.Qwen4PrefixCheckpointOutcome;
                        const had_logits = slot.has_logits;
                        slot.has_logits = false;
                        defer slot.has_logits = had_logits;
                        const duplicate_without_logits = try prefix.keep(&request, slot, at);
                        if (duplicate_without_logits.attempted or duplicate_without_logits.status != .already_retained) return error.Qwen4PrefixCheckpointOutcome;
                        slot.has_logits = had_logits;
                        var ineligible = request;
                        ineligible.prefix_policy = .disabled;
                        const refused = try prefix.keep(&ineligible, slot, at);
                        if (refused.attempted or refused.status != .refused) return error.Qwen4PrefixCheckpointOutcome;
                    }
                    if (prefix.store.tree.snaps == 0 or prefix.store.tree.counts.kept == 0) return error.Qwen4PrefixCheckpointMissing;
                    if (s.e.pages.?.pool.holders(retained_id) < 2) return error.Qwen4PrefixPageNotRetained;
                }
            }
            const final_checkpoint = try prefix.keep(&request, slot, n);
            if (!final_checkpoint.attempted or final_checkpoint.status != .retained) return error.Qwen4PrefixCheckpointOutcome;
            const final_snaps = prefix.store.tree.snaps;
            const final_duplicate = try prefix.keep(&request, slot, n);
            if (final_duplicate.attempted or final_duplicate.status != .already_retained) return error.Qwen4PrefixCheckpointOutcome;
            if (prefix.store.tree.snaps != final_snaps) return error.Qwen4PrefixCheckpointOutcome;
            const had_logits = slot.has_logits;
            slot.has_logits = false;
            const final_duplicate_without_logits = try prefix.keep(&request, slot, n);
            slot.has_logits = had_logits;
            if (final_duplicate_without_logits.attempted or final_duplicate_without_logits.status != .already_retained)
                return error.Qwen4PrefixCheckpointOutcome;
            s.e.trace = null;
            s.e.gpu.trace = null;
            const cold_state = try currentStateBytes(a, s.e, slot);
            const cold_last = try a.alloc(u8, s.e.plan.last_logits);
            try read(s.e.backend, slot.last, cold_last);
            try s.e.release(slot);
            slot_released = true;

            const warm_slot = try s.e.lease();
            var warm_released = false;
            defer if (!warm_released) s.e.release(warm_slot) catch s.e.fail();
            // Keep the radix identity unchanged; vary only the forward chunk cuts below.
            const warm_cuts = [_]u32{ @intCast(page_tokens / 4), @intCast(page_tokens), @intCast(page_tokens + page_tokens / 2 - 7) };
            var plan = try prefix.begin(&request, warm_slot);
            defer plan.deinit(a);
            if (plan.from != page_tokens) return error.Qwen4PrefixRestoreMiss;
            if (prefix.store.tree.counts.hits == 0) return error.Qwen4PrefixHitNotCounted;
            const warm_logits = try a.alloc(u16, (n - plan.from) * vocab);
            const warm_picks = try a.alloc(u32, n - plan.from);
            at = plan.from;
            while (at < n) {
                var end = @min(n, at + chunk_rows);
                for (warm_cuts) |cut| if (cut > at) {
                    end = @min(end, cut);
                    break;
                };
                const out = try s.one(warm_slot, tokens[at..end]);
                @memcpy(warm_logits[(at - plan.from) * vocab .. (end - plan.from) * vocab], out.logits);
                @memcpy(warm_picks[at - plan.from .. end - plan.from], out.picks);
                try s.e.keep(warm_slot, end - at);
                try s.e.backend.drain();
                at = end;
            }
            try fixture.same(u16, "CUDA radix warm logits == cold suffix", cold_logits[plan.from * vocab ..], warm_logits);
            try fixture.same(u32, "CUDA radix warm picks == cold suffix", cold_picks[plan.from..], warm_picks);
            const warm_state = try currentStateBytes(a, s.e, warm_slot);
            try fixture.same(u8, "CUDA radix recurrent state == cold", cold_state, warm_state);
            const warm_last = try a.alloc(u8, s.e.plan.last_logits);
            try read(s.e.backend, warm_slot.last, warm_last);
            try fixture.same(u8, "CUDA radix final logits == cold", cold_last, warm_last);
            try s.e.release(warm_slot);
            warm_released = true;

            const salted_slot = try s.e.lease();
            var salted_request = request;
            salted_request.cache_salt = 0x6454;
            var salted_plan = try prefix.begin(&salted_request, salted_slot);
            defer salted_plan.deinit(a);
            if (salted_plan.from != 0) return error.Qwen4PrefixSaltIsolation;
            try s.e.release(salted_slot);

            const identity_slot = try s.e.lease();
            var identity_request = request;
            const changed_chunks = [_]u32{ @intCast(page_tokens / 4), @intCast(page_tokens), @intCast(page_tokens + page_tokens / 2 - 7) };
            const changed_messages = [_]u32{ @intCast(page_tokens / 2), @intCast(page_tokens + page_tokens / 2) };
            identity_request.chunks = &changed_chunks;
            identity_request.message_starts = &changed_messages;
            var identity_plan = try prefix.begin(&identity_request, identity_slot);
            defer identity_plan.deinit(a);
            if (identity_plan.from != page_tokens) {
                std.debug.print("FAIL QWEN4_PREFIX_SCHEDULE_REUSE expected={d} got={d}\n", .{ page_tokens, identity_plan.from });
                return error.Qwen4PrefixScheduleReuseMiss;
            }
            const identity_logits = try a.alloc(u16, (n - identity_plan.from) * vocab);
            const identity_picks = try a.alloc(u32, n - identity_plan.from);
            at = identity_plan.from;
            while (at < n) {
                var end = @min(n, at + chunk_rows);
                for (changed_chunks) |cut| if (cut > at) {
                    end = @min(end, cut);
                    break;
                };
                const out = try s.one(identity_slot, tokens[at..end]);
                @memcpy(identity_logits[(at - identity_plan.from) * vocab .. (end - identity_plan.from) * vocab], out.logits);
                @memcpy(identity_picks[at - identity_plan.from .. end - identity_plan.from], out.picks);
                try s.e.keep(identity_slot, end - at);
                try s.e.backend.drain();
                at = end;
            }
            try fixture.same(u16, "CUDA radix changed schedule logits == cold suffix", cold_logits[identity_plan.from * vocab ..], identity_logits);
            try fixture.same(u32, "CUDA radix changed schedule picks == cold suffix", cold_picks[identity_plan.from..], identity_picks);
            const identity_state = try currentStateBytes(a, s.e, identity_slot);
            try fixture.same(u8, "CUDA radix changed schedule state == cold", cold_state, identity_state);
            const identity_last = try a.alloc(u8, s.e.plan.last_logits);
            try read(s.e.backend, identity_slot.last, identity_last);
            try fixture.same(u8, "CUDA radix changed schedule final logits == cold", cold_last, identity_last);
            try s.e.release(identity_slot);

            const unscheduled_slot = try s.e.lease();
            var unscheduled_request = request;
            const unscheduled_chunks = [_]u32{ @intCast(page_tokens / 4), @intCast(page_tokens + page_tokens / 2 - 7) };
            unscheduled_request.chunks = &unscheduled_chunks;
            var unscheduled_plan = try prefix.begin(&unscheduled_request, unscheduled_slot);
            defer unscheduled_plan.deinit(a);
            if (unscheduled_plan.from != 0) {
                std.debug.print("FAIL QWEN4_PREFIX_UNSCHEDULED_REUSE expected=0 got={d}\n", .{unscheduled_plan.from});
                return error.Qwen4PrefixCutScheduleLeak;
            }
            try s.e.release(unscheduled_slot);

            const pages = &s.e.pages.?.pool;
            const kept_before = pages.census().kept;
            if (kept_before == 0) return error.Qwen4PrefixEvictionFixture;
            const want = pages.available() + 1;
            if (!pages.reclaim(want)) return error.Qwen4PrefixEvictionFailed;
            if (pages.census().kept >= kept_before) return error.Qwen4PrefixEvictionLeak;
            if (prefix.store.tree.counts.evicted == 0) return error.Qwen4PrefixEvictionNotCounted;
            // Two kept checkpoints now exist. One freed page can leave the other checkpoint resumable.
            const all_room = pages.available() + pages.reclaimable();
            if (!pages.reclaim(all_room) or pages.census().kept != 0 or prefix.store.tree.snaps != 0)
                return error.Qwen4PrefixEvictionLeak;
            const miss_slot = try s.e.lease();
            var miss_released = false;
            defer if (!miss_released) s.e.release(miss_slot) catch s.e.fail();
            var miss_plan = try prefix.begin(&request, miss_slot);
            defer miss_plan.deinit(a);
            if (miss_plan.from != 0) return error.Qwen4PrefixEvictionStillHits;
            try s.e.release(miss_slot);
            miss_released = true;
            return .{ .tokens = tokens, .logits = cold_logits, .picks = cold_picks, .state = cold_state, .last = cold_last, .restored_at = page_tokens, .trace = trace };
        }

        fn currentStateBytes(a: std.mem.Allocator, e: *E, slot: *E.Slot) ![]u8 {
            const bytes = try a.alloc(u8, slot.state.layout.state_bytes);
            const state_buffer = try e.backend.allocate(bytes.len);
            defer e.backend.release(state_buffer);
            try slot.state.copyCurrentState(state_buffer, 0, true);
            try e.backend.drain();
            try read(e.backend, state_buffer, bytes);
            return bytes;
        }

        fn runResidentParity(
            a: std.mem.Allocator,
            io: std.Io,
            b: *B,
            loader: anytype,
            path: []const u8,
            capacity: usize,
            d: *D,
            want: PrefixProof,
        ) !void {
            var problem: cfg.Problem = .{};
            const resident = try E.open(a, io, path, b, .{ .capacity = capacity, .window = 16, .streams = 2, .budget = std.math.maxInt(u64), .page_tokens = 0 }, &problem, loader);
            defer resident.close() catch {};
            var arena: std.heap.ArenaAllocator = .init(a);
            defer arena.deinit();
            const work = arena.allocator();
            const trace = try work.create(TraceCapture);
            trace.* = .{ .a = work, .backend = b, .positions = want.trace.positions };
            errdefer trace.close() catch {};
            const buffer = try b.allocate(32 * resident.c.vocab * 2);
            defer b.release(buffer);
            var drawer: Self = .{ .a = work, .e = resident, .d = d, .buffer = buffer };
            const slot = try resident.lease();
            defer resident.release(slot) catch {};
            const trace_sink = trace.sink();
            resident.trace = trace_sink;
            resident.gpu.trace = trace_sink;
            defer {
                resident.trace = null;
                resident.gpu.trace = null;
            }
            const chunk_rows = resident.o.window;
            const logits = try work.alloc(u16, want.logits.len);
            const picks = try work.alloc(u32, want.picks.len);
            var at: usize = 0;
            while (at < want.tokens.len) {
                const end = @min(want.tokens.len, at + chunk_rows);
                const out = try drawer.one(slot, want.tokens[at..end]);
                @memcpy(logits[at * resident.c.vocab .. end * resident.c.vocab], out.logits);
                @memcpy(picks[at..end], out.picks);
                try resident.keep(slot, end - at);
                try resident.backend.drain();
                at = end;
            }
            resident.trace = null;
            resident.gpu.trace = null;
            try fixture.same(u16, "resident == paged logits", want.logits, logits);
            try fixture.same(u32, "resident == paged picks", want.picks, picks);
            const state = try currentStateBytes(work, resident, slot);
            try fixture.same(u8, "resident == paged recurrent state", want.state, state);
            const last = try work.alloc(u8, resident.plan.last_logits);
            try read(resident.backend, slot.last, last);
            try fixture.same(u8, "resident == paged final logits", want.last, last);
            try TraceCapture.same(want.trace, trace);
            try trace.close();
            if (fixture.say == .all) std.debug.print("PASS qwen4 resident == paged: {d} rows, page crossing at {d}\n", .{ want.tokens.len, want.restored_at });
        }
    };
}
