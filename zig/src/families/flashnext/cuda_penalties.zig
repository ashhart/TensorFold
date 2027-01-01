const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Presence/frequency penalties on Flash Next CUDA lanes: core penalty_rows, sample.cu tf_penalize_rows.
        const std = @import("std");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const be = lanes.backend;
        const Entries = lanes.penalty_rows.Entries;

        /// TF_FLASHNEXT_PENALTIES=0: the engine offers no penalties (a nonzero presence or frequency is refused).
        pub fn on() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_PENALTIES", true) catch true;
        }

        /// Whether this engine offers penalties: the switch, and one GPU (the ranks' rounds draw without them).
        pub fn offered(ranked: bool) bool {
            return !ranked and on();
        }

        /// Whether any of `windows` (at `which`, or all) has penalties.
        pub fn anyActive(windows: []const be.Window, which: ?[]const usize) bool {
            if (which) |ix| {
                for (ix) |i| if (windows[i].stream.penalties.active()) return true;
            } else for (windows) |w| if (w.stream.penalties.active()) return true;
            return false;
        }

        /// One launch's entries: `n` of them at byte `at` of the upload, edited into the rows at `logits`.
        const Segment = struct { logits: u64, at: usize, n: usize };

        /// Round staging: entries per segment, persistent pinned upload, then tf_penalize_rows per segment.
        pub const Rows = struct {
            entries: Entries = .{},
            module: ?cuda.Module = null,
            draws: ?cuda.sample.Draws = null,
            stage: ?cuda.copy_source.Buffer = null,
            dev: ?cuda.DeviceBuffer = null,
            bytes: std.ArrayList(u8) = .empty,
            segments: std.ArrayList(Segment) = .empty,

            pub fn deinit(self: *Rows, gpa: std.mem.Allocator) void {
                self.entries.deinit(gpa);
                self.bytes.deinit(gpa);
                self.segments.deinit(gpa);
                if (self.stage) |*st| st.free();
                if (self.dev) |*b| b.free();
                if (self.module) |*m| m.unload();
                self.* = .{};
            }

            /// Drafted window rows from row `first` of scores: row r follows pending token and drafts to r.
            pub fn stageWindow(self: *Rows, gpa: std.mem.Allocator, w: be.Window, first: usize) !void {
                self.entries.stageWindow(gpa, w, w.tokens, first) catch |err| return mapped(err);
            }

            /// Close the entries staged since the last segment as one launch over `logits`; none staged: no launch.
            pub fn segment(self: *Rows, gpa: std.mem.Allocator, logits: u64) !void {
                defer self.entries.clear();
                const n = self.entries.len();
                if (n == 0) return;
                const total = std.math.mul(usize, n, 12) catch return error.OutOfMemory;
                try self.bytes.ensureUnusedCapacity(gpa, total);
                const at = self.bytes.items.len;
                self.bytes.appendSliceAssumeCapacity(std.mem.sliceAsBytes(self.entries.rows.items));
                self.bytes.appendSliceAssumeCapacity(std.mem.sliceAsBytes(self.entries.toks.items));
                self.bytes.appendSliceAssumeCapacity(std.mem.sliceAsBytes(self.entries.subs.items));
                try self.segments.append(gpa, .{ .logits = logits, .at = at, .n = n });
            }

            /// Every closed segment entries taken from its rows (`vocab` bf16 words) on `stream`, before draw.
            pub fn apply(self: *Rows, d: *const cuda.Driver, stream: cuda.Stream, vocab: usize) !void {
                defer {
                    self.bytes.clearRetainingCapacity();
                    self.segments.clearRetainingCapacity();
                }
                if (self.segments.items.len == 0) return;
                const draws = try self.kernels(d);
                const len = self.bytes.items.len;
                if (self.dev == null or self.dev.?.len < len) {
                    if (self.dev) |*b| {
                        const dr = cuda.keyed_graph.drain(stream);
                        if (dr.drained) {
                            b.free();
                            self.dev = null;
                        }
                        if (dr.err) |err| return err;
                    }
                    self.dev = try cuda.DeviceBuffer.alloc(d, @max(2 * len, 64 << 10));
                }
                if (self.stage == null or self.stage.?.bytes.len < len) {
                    if (self.stage) |*st| {
                        st.free();
                        self.stage = null;
                    }
                    self.stage = try cuda.copy_source.Buffer.alloc(d, @max(2 * len, 64 << 10));
                }
                const st = &self.stage.?;
                try st.wait();
                @memcpy(st.bytes[0..len], self.bytes.items);
                try st.copyTo(self.dev.?, 0, st.bytes[0..len], stream);
                for (self.segments.items) |s| try draws.penalize(stream, s.logits, vocab, self.dev.?.ptr + s.at, s.n);
            }

            /// sample.cu's module, loaded the first time a penalized row is drawn on the device.
            fn kernels(self: *Rows, d: *const cuda.Driver) !*const cuda.sample.Draws {
                if (self.draws == null) {
                    var m = try cuda.Module.load(d, cuda.kernels.sample);
                    errdefer m.unload();
                    const draws = try cuda.sample.Draws.resolve(m);
                    if (draws.penalize_fn == null) return error.PenaltiesUnsupported;
                    self.module = m;
                    self.draws = draws;
                }
                return &self.draws.?;
            }
        };

        /// A shared pass's rows copied back to a window's own scores after the edit.
        pub const Copy = struct { dst: u64, src: u64, bytes: usize };

        /// Verify group penalized windows staged on `own` scores, or `shared` rows then copied back.
        pub fn stageRound(p: *Rows, gpa: std.mem.Allocator, wins: []const be.Window, which: []const usize, own: []const u64, shared: ?u64, vocab: usize, copies: []Copy) !usize {
            if (which.len != own.len or which.len > copies.len) return error.PositionMismatch;
            var row0: usize = 0;
            var n: usize = 0;
            for (which, own) |wi, logits| {
                const w = wins[wi];
                defer row0 += w.rows();
                if (!w.stream.penalties.active()) continue;
                try p.stageWindow(gpa, w, if (shared != null) row0 else 0);
                if (shared) |base| {
                    if (logits == base + row0 * vocab * 2) continue; // a paged draft's scores are these rows: no copy
                    copies[n] = .{ .dst = logits, .src = base + row0 * vocab * 2, .bytes = w.rows() * vocab * 2 };
                    n += 1;
                } else try p.segment(gpa, logits);
            }
            if (shared) |base| try p.segment(gpa, base);
            return n;
        }

        /// A row drawn on the host by tokenAt: a plain round's window `w`, or a first token's (null).
        pub fn lowerHostRow(gpa: std.mem.Allocator, s: *const lanes.Stream, position: u64, w: ?be.Window, row: []u16) !void {
            if (w) |x| return lowerWindowRow(gpa, x, row);
            return lowerFirstRow(gpa, s, position, row);
        }

        /// Where a draft's draws read its window's scores: its own buffer, or on pieces the rows its verify wrote.
        pub fn ownScores(d: anytype) u64 {
            return if (d.logit_paged) d.window_scores else d.logits.ptr;
        }

        /// Verify group penalized windows lowered on `self` engine stream (Cuda.penalize), shared copied back.
        pub fn round(self: anytype, wins: []const be.Window, which: []const usize, ds: anytype, shared: bool) !void {
            const most = 32;
            var own: [most]u64 = undefined;
            var copies: [most]Copy = undefined;
            if (ds.len > most) return error.WindowTooWide;
            for (ds, own[0..ds.len]) |d, *o| o.* = ownScores(d);
            const vocab = @import("cuda_prompt_wt.zig").NS(S).vocab;
            const n = try stageRound(&self.pens, self.gpa, wins, which, own[0..ds.len], if (shared) self.logits.ptr else null, vocab, &copies);
            try self.pens.apply(self.engine.driver, self.stream, vocab);
            const st = self.stream;
            for (copies[0..n]) |c| try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(c.dst, c.src, c.bytes, st.handle), "cuMemcpyDtoDAsync");
        }

        /// A row drawn on the host (`row`: its bf16 words) lowered as the device lowers it. `w`: a one-row window.
        pub fn lowerWindowRow(gpa: std.mem.Allocator, w: be.Window, row: []u16) !void {
            var e: Entries = .{};
            defer e.deinit(gpa);
            e.stageWindow(gpa, w, &.{}, 0) catch |err| return mapped(err);
            e.applyRow(0, row);
        }

        /// First token row (`position` fed, no pending token): fresh reply first draw is unpenalized.
        pub fn lowerFirstRow(gpa: std.mem.Allocator, s: *const lanes.Stream, position: u64, row: []u16) !void {
            if (!s.penalties.active() or position <= s.prompt_len) return;
            if (position > s.context.items.len) return error.PositionMismatch;
            var e: Entries = .{};
            defer e.deinit(gpa);
            const p: usize = @intCast(position);
            e.stageOne(gpa, s, p - 1, s.context.items[p - 1], 0) catch |err| return mapped(err);
            e.applyRow(0, row);
        }

        fn mapped(err: anyerror) anyerror {
            return switch (err) {
                error.PenaltyPositionOutOfStep, error.PenaltyWindowOutOfStep => error.PositionMismatch,
                else => err,
            };
        }

        test {
            _ = @import("cuda_penalties_test.zig").NS(S);
        }

        fn stubApiFn(comptime FnPtr: type) FnPtr {
            const info = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
            const P = info.param_types;
            return switch (P.len) {
                0 => &struct {
                    fn f() callconv(.c) cuda.abi.Result {
                        return cuda.abi.error_not_found;
                    }
                }.f,
                1 => &struct {
                    fn f(_: P[0].?) callconv(.c) cuda.abi.Result {
                        return cuda.abi.error_not_found;
                    }
                }.f,
                2 => &struct {
                    fn f(_: P[0].?, _: P[1].?) callconv(.c) cuda.abi.Result {
                        return cuda.abi.error_not_found;
                    }
                }.f,
                3 => &struct {
                    fn f(_: P[0].?, _: P[1].?, _: P[2].?) callconv(.c) cuda.abi.Result {
                        return cuda.abi.error_not_found;
                    }
                }.f,
                4 => &struct {
                    fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?) callconv(.c) cuda.abi.Result {
                        return cuda.abi.error_not_found;
                    }
                }.f,
                5 => &struct {
                    fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?) callconv(.c) cuda.abi.Result {
                        return cuda.abi.error_not_found;
                    }
                }.f,
                11 => &struct {
                    fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?, _: P[5].?, _: P[6].?, _: P[7].?, _: P[8].?, _: P[9].?, _: P[10].?) callconv(.c) cuda.abi.Result {
                        return cuda.abi.error_not_found;
                    }
                }.f,
                else => @compileError("unsupported cuda.abi.Api arity"),
            };
        }

        pub fn stubDriver() cuda.Driver {
            var api: cuda.abi.Api = undefined;
            const info = @typeInfo(cuda.abi.Api).@"struct";
            inline for (info.field_names, info.field_types) |name, T| @field(api, name) = stubApiFn(T);
            return .{ .lib = undefined, .api = api, .func_name = null, .write_value32 = null };
        }

        test "flashnext cuda penalties: persistent pinned stage reuses one host alloc and pre-sizes segments" {
            const t = std.testing;
            const Fake = struct {
                var host_allocs: usize = 0;
                var host_live: usize = 0;
                var dev_live: usize = 0;
                var event_live: usize = 0;
                var h2d_calls: usize = 0;
                var event_syncs: usize = 0;
                var launches: usize = 0;
                var last_src: usize = 0;
                var first_src: usize = 0;
                var last_len: usize = 0;
                var copied: [256]u8 = @splat(0);
                var host_buf: ?[]align(16) u8 = null;

                fn reset() void {
                    host_allocs = 0;
                    host_live = 0;
                    dev_live = 0;
                    event_live = 0;
                    h2d_calls = 0;
                    event_syncs = 0;
                    launches = 0;
                    last_src = 0;
                    first_src = 0;
                    last_len = 0;
                    copied = @splat(0);
                    host_buf = null;
                }
                fn memAlloc(out: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
                    out.* = 0x2_0000;
                    dev_live += 1;
                    return cuda.abi.success;
                }
                fn memFree(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
                    dev_live -= 1;
                    return cuda.abi.success;
                }
                fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
                    const b = t.allocator.alignedAlloc(u8, .@"16", @max(len, 16)) catch return cuda.abi.error_not_ready;
                    host_buf = b;
                    host_allocs += 1;
                    host_live += 1;
                    out.* = b.ptr;
                    return cuda.abi.success;
                }
                fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
                    if (host_buf) |b| t.allocator.free(b);
                    host_buf = null;
                    host_live -= 1;
                    return cuda.abi.success;
                }
                fn eventCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
                    event_live += 1;
                    out.* = @ptrFromInt(0x8100);
                    return cuda.abi.success;
                }
                fn eventRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    return cuda.abi.success;
                }
                fn eventSync(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                    event_syncs += 1;
                    return cuda.abi.success;
                }
                fn eventDestroy(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                    event_live -= 1;
                    return cuda.abi.success;
                }
                fn h2dAsync(_: cuda.abi.DevicePtr, src: ?*const anyopaque, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    h2d_calls += 1;
                    last_src = @intFromPtr(src.?);
                    if (first_src == 0) first_src = last_src;
                    last_len = len;
                    const s: [*]const u8 = @ptrCast(src.?);
                    @memcpy(copied[0..@min(len, copied.len)], s[0..@min(len, copied.len)]);
                    return cuda.abi.success;
                }
                fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
                    launches += 1;
                    return cuda.abi.success;
                }
            };
            Fake.reset();
            var d = stubDriver();
            d.api.cuMemAlloc_v2 = Fake.memAlloc;
            d.api.cuMemFree_v2 = Fake.memFree;
            d.api.cuMemHostAlloc = Fake.hostAlloc;
            d.api.cuMemFreeHost = Fake.hostFree;
            d.api.cuEventCreate = Fake.eventCreate;
            d.api.cuEventRecord = Fake.eventRecord;
            d.api.cuEventSynchronize = Fake.eventSync;
            d.api.cuEventDestroy_v2 = Fake.eventDestroy;
            d.api.cuMemcpyHtoDAsync_v2 = Fake.h2dAsync;
            d.api.cuLaunchKernel = Fake.launch;

            const dummy_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x6100) };
            const stream = cuda.Stream.borrowed(&d, @ptrFromInt(0x10));
            var r: Rows = .{
                .draws = .{
                    .draw_fn = dummy_fn,
                    .draw_ids_fn = dummy_fn,
                    .logprob_rows_fn = dummy_fn,
                    .topk_slices_fn = dummy_fn,
                    .topk_merge_fn = dummy_fn,
                    .penalize_fn = dummy_fn,
                },
            };
            var tracked = t.FailingAllocator.init(t.allocator, .{});
            const a = tracked.allocator();
            defer r.deinit(a);

            // segment() packs rows, toks, and subs with one allocation for bytes and one for segments.
            try r.entries.rows.append(a, 0);
            try r.entries.toks.append(a, 7);
            try r.entries.subs.append(a, 1.5);
            const allocs_before = tracked.allocations;
            try r.segment(a, 0x4000);
            try t.expectEqual(@as(usize, 2), tracked.allocations - allocs_before);
            try t.expectEqual(@as(usize, 12), r.bytes.items.len);
            try r.apply(&d, stream, 64);
            try t.expectEqual(@as(usize, 1), Fake.host_allocs);
            try t.expectEqual(@as(usize, 1), Fake.h2d_calls);
            try t.expectEqual(@as(usize, 12), Fake.last_len);
            try t.expectEqual(@as(u32, 7), std.mem.readInt(u32, Fake.copied[4..8], .little));

            // Subsequent rounds reuse the same pinned copy_source.Buffer with zero new host allocations.
            for (0..2) |round_idx| {
                try r.entries.rows.append(a, @intCast(round_idx + 1));
                try r.entries.toks.append(a, @intCast(20 + round_idx));
                try r.entries.subs.append(a, 0.5);
                try r.segment(a, 0x4000);
                try r.apply(&d, stream, 64);
            }
            try t.expectEqual(@as(usize, 1), Fake.host_allocs);
            try t.expectEqual(@as(usize, 3), Fake.h2d_calls);
            try t.expectEqual(@as(usize, 2), Fake.event_syncs);
            try t.expectEqual(@as(usize, 3), Fake.launches);
            try t.expectEqual(Fake.first_src, Fake.last_src);
            try t.expectEqual(@as(u32, 21), std.mem.readInt(u32, Fake.copied[4..8], .little));

            r.deinit(a);
            try t.expectEqual(@as(usize, 0), Fake.host_live);
            try t.expectEqual(@as(usize, 0), Fake.dev_live);
            try t.expectEqual(@as(usize, 0), Fake.event_live);
        }
    };
}
