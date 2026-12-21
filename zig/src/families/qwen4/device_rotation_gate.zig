//! Native split-frame qualification against independent resident streams.
const std = @import("std");
const fixture = @import("device_fixture.zig");
const cfg = @import("config.zig");
pub fn Gate(comptime Self: type, comptime E: type, comptime B: type, comptime D: type, comptime L: type) type {
    return struct {
        fn compareView(left_gate: *Self, name: []const u8, left: E.State.View, right_gate: *Self, right: E.State.View, bytes: usize) !void {
            if (bytes > left.len or bytes > right.len) return error.Qwen4DeviceStateRange;
            const left_bytes = try left_gate.a.alloc(u8, bytes);
            defer left_gate.a.free(left_bytes);
            const right_bytes = try left_gate.a.alloc(u8, bytes);
            defer left_gate.a.free(right_bytes);
            try left_gate.e.backend.read(left.buffer, left.offset, left_bytes);
            try right_gate.e.backend.read(right.buffer, right.offset, right_bytes);
            try fixture.same(u8, name, left_bytes, right_bytes);
        }
        fn recurrentView(state: *E.State, range: @import("state_layout.zig").Range) !E.State.View {
            return if (state.hasFrameRotation()) state.recurrentCurrent(range) else state.current(range);
        }
        fn sameLogicalState(left_gate: *Self, right_gate: *Self, name: []const u8, left: *E.Slot, right: *E.Slot) !void {
            const l = &left.state;
            const r = &right.state;
            if (l.pos != r.pos or l.layout.count != r.layout.count) return error.Qwen4DeviceStatePosition;
            try fixture.same(u32, name, l.history(), r.history());
            for (l.layout.layers[0..l.layout.count], r.layout.layers[0..r.layout.count]) |ll, rl| {
                try compareView(left_gate, name, try l.current(ll.conv), right_gate, try r.current(rl.conv), ll.conv.bytes);
                try compareView(left_gate, name, try recurrentView(l, ll.recurrent), right_gate, try recurrentView(r, rl.recurrent), ll.recurrent.bytes);
                try compareView(left_gate, name, try l.current(ll.ple), right_gate, try r.current(rl.ple), ll.ple.bytes);
                if (ll.key.bytes == 0 or rl.key.bytes == 0) {
                    if (ll.key.bytes != rl.key.bytes) return error.Qwen4DeviceStateLayout;
                    continue;
                }
                const key_value_bytes = l.pos * l.c.kv_heads * l.c.head_dim * @sizeOf(u16);
                const index_bytes = l.pos * l.c.index_dim * @sizeOf(u16);
                const pooled_bytes = (l.pos / l.c.index_ratio) * l.c.index_dim * @sizeOf(u16);
                try compareView(left_gate, name, try l.kv(.{ .offset = ll.key.offset, .bytes = key_value_bytes }), right_gate, try r.kv(.{ .offset = rl.key.offset, .bytes = key_value_bytes }), key_value_bytes);
                try compareView(left_gate, name, try l.kv(.{ .offset = ll.value.offset, .bytes = key_value_bytes }), right_gate, try r.kv(.{ .offset = rl.value.offset, .bytes = key_value_bytes }), key_value_bytes);
                try compareView(left_gate, name, try l.kv(.{ .offset = ll.index.offset, .bytes = index_bytes }), right_gate, try r.kv(.{ .offset = rl.index.offset, .bytes = index_bytes }), index_bytes);
                try compareView(left_gate, name, try l.kv(.{ .offset = ll.pooled.offset, .bytes = pooled_bytes }), right_gate, try r.kv(.{ .offset = rl.pooled.offset, .bytes = pooled_bytes }), pooled_bytes);
            }
        }
        fn seedNonzeroRecurrent(s: *Self, slot: *E.Slot, seed: usize) !void {
            try slot.state.reset();
            for (slot.state.layout.layers[0..slot.state.layout.count], 0..) |layer, layer_index| {
                if (layer.recurrent.bytes == 0) continue;
                const values = try s.a.alignedAlloc(f32, .@"16", layer.recurrent.bytes / @sizeOf(f32));
                defer s.a.free(values);
                for (values, 0..) |*value, index| value.* = @as(f32, @floatFromInt((index + 17 * layer_index + seed) % 31 + 1)) / 64;
                const view = try recurrentView(&slot.state, layer.recurrent);
                try slot.state.backend.write(view.buffer, view.offset, std.mem.sliceAsBytes(values));
            }
        }
        fn traceConcurrentStage(name: []const u8) void {
            if (fixture.say != .nothing) std.debug.print("TRACE qwen4 concurrent stage={s}\n", .{name});
        }
        fn frameRotationStateGate(resident_gate: *Self, resident: *E.Slot, split_gate: *Self, replay: *E.Slot, prefix: *E.Slot, ids: []const u32) !void {
            if (!replay.state.hasFrameRotation() or !prefix.state.hasFrameRotation() or resident.state.hasFrameRotation() or ids.len != 16) return error.Qwen4DeviceRotationShape;
            try seedNonzeroRecurrent(resident_gate, resident, 11);
            try seedNonzeroRecurrent(split_gate, replay, 11);
            try seedNonzeroRecurrent(split_gate, prefix, 11);

            const Snapshot = @import("snapshot.zig").Snapshot(B);
            var resident_seed = try Snapshot.open(resident_gate.a, &resident.state, @splat(0x56), std.math.maxInt(u64));
            defer resident_seed.close() catch {};
            var replay_seed = try Snapshot.open(split_gate.a, &replay.state, @splat(0x56), std.math.maxInt(u64));
            defer replay_seed.close() catch {};
            var prefix_seed = try Snapshot.open(split_gate.a, &prefix.state, @splat(0x56), std.math.maxInt(u64));
            defer prefix_seed.close() catch {};
            try resident_seed.capture(&resident.state, @splat(0x56));
            try replay_seed.capture(&replay.state, @splat(0x56));
            try prefix_seed.capture(&prefix.state, @splat(0x56));

            const widths = [_]usize{ 1, 2, 4, 8, 16 };
            var covered_widths: usize = 0;
            var covered_prefixes: usize = 0;
            for (widths) |width| {
                covered_widths += 1;
                if (fixture.say != .nothing) std.debug.print("TRACE qwen4 state width={d} stage=begin\n", .{width});
                for (0..width + 1) |accepted| {
                    try resident_seed.restore(&resident.state, @splat(0x56));
                    try replay_seed.restore(&replay.state, @splat(0x56));
                    try prefix_seed.restore(&prefix.state, @splat(0x56));

                    const resident_verification = try resident_gate.one(resident, ids[0..width]);
                    const split_verification = try split_gate.one(replay, ids[0..width]);
                    try Self.equal("resident versus split verification logits and picks", resident_verification, split_verification);
                    if (fixture.say != .nothing) std.debug.print("TRACE qwen4 state width={d} accepted={d} stage=verify-exact\n", .{ width, accepted });
                    if (accepted != 0) {
                        const prefix_verification = try split_gate.one(prefix, ids[0..accepted]);
                        try Self.equal("resident accepted verification prefix", try resident_gate.slice(resident_verification, 0, accepted), prefix_verification);
                        try Self.equal("split accepted verification prefix", try split_gate.slice(split_verification, 0, accepted), prefix_verification);
                    }
                    try resident_gate.e.keep(resident, accepted);
                    try split_gate.e.keep(replay, accepted);
                    if (accepted != 0) {
                        try split_gate.e.keep(prefix, accepted);
                    }

                    try split_gate.sameCommittedState("split replay and accepted-prefix payload", replay, prefix);
                    try sameLogicalState(resident_gate, split_gate, "resident versus split logical state", resident, replay);
                    try sameLogicalState(resident_gate, split_gate, "resident versus split accepted-prefix state", resident, prefix);
                    if (fixture.say != .nothing) std.debug.print("TRACE qwen4 state width={d} accepted={d} stage=state-exact\n", .{ width, accepted });

                    const decode_index = if (accepted < ids.len) accepted else 0;
                    const decode_id = ids[decode_index..][0..1];
                    const next_resident = try resident_gate.one(resident, decode_id);
                    const next_replay = try split_gate.one(replay, decode_id);
                    const next_prefix = try split_gate.one(prefix, decode_id);
                    try Self.equal("resident/split subsequent decode", next_resident, next_replay);
                    try Self.equal("resident/prefix subsequent decode", next_resident, next_prefix);
                    try resident_gate.e.keep(resident, 1);
                    try split_gate.e.keep(replay, 1);
                    try split_gate.e.keep(prefix, 1);
                    covered_prefixes += 1;
                }
            }
            if (fixture.say == .all) std.debug.print(
                "PASS qwen4 GDN direct parity: resident == split replay == split accepted-prefix at {d} widths and {d} accepted prefixes; exact logical state, next logits and token picks\n",
                .{ covered_widths, covered_prefixes },
            );
        }
        fn concurrentRotationLifetime(resident_gate: *Self, resident_left: *E.Slot, resident_right: *E.Slot, split_gate: *Self, split_left: *E.Slot, split_right: *E.Slot, left_ids: []const u32, right_ids: []const u32) !void {
            const left_width: usize = 6;
            const right_width: usize = 5;
            const packed_width: usize = 11;
            if (left_ids.len < left_width or right_ids.len < right_width) return error.Qwen4DeviceRotationShape;
            traceConcurrentStage("begin");
            try seedNonzeroRecurrent(resident_gate, resident_left, 3);
            try seedNonzeroRecurrent(resident_gate, resident_right, 19);
            try seedNonzeroRecurrent(split_gate, split_left, 3);
            try seedNonzeroRecurrent(split_gate, split_right, 19);
            const Snapshot = @import("snapshot.zig").Snapshot(B);
            const split_verification = try split_gate.run(&.{
                .{ .state = &split_left.state, .tokens = left_ids[0..left_width] },
                .{ .state = &split_right.state, .tokens = right_ids[0..right_width] },
            });
            const resident_left_verification = try resident_gate.one(resident_left, left_ids[0..left_width]);
            const resident_right_verification = try resident_gate.one(resident_right, right_ids[0..right_width]);
            try Self.equal("concurrent left stream resident-reference verification", resident_left_verification, try split_gate.slice(split_verification, 0, left_width));
            try Self.equal("concurrent right stream resident-reference verification", resident_right_verification, try split_gate.slice(split_verification, left_width, packed_width));
            traceConcurrentStage("verification-exact");

            const left_accepted = left_width;
            const right_accepted: usize = 2;
            try resident_gate.e.keep(resident_left, left_accepted);
            try resident_gate.e.keep(resident_right, right_accepted);
            try split_gate.e.keep(split_left, left_accepted);
            try split_gate.e.keep(split_right, right_accepted);
            try sameLogicalState(resident_gate, split_gate, "concurrent left mixed-accept state", resident_left, split_left);
            try sameLogicalState(resident_gate, split_gate, "concurrent right mixed-accept state", resident_right, split_right);
            traceConcurrentStage("mixed-accept-exact");
            var snapshots: [4]Snapshot = undefined;
            snapshots[0] = try Snapshot.open(resident_gate.a, &resident_left.state, @splat(0x92), std.math.maxInt(u64));
            snapshots[1] = try Snapshot.open(resident_gate.a, &resident_right.state, @splat(0x93), std.math.maxInt(u64));
            snapshots[2] = try Snapshot.open(split_gate.a, &split_left.state, @splat(0x92), std.math.maxInt(u64));
            snapshots[3] = try Snapshot.open(split_gate.a, &split_right.state, @splat(0x93), std.math.maxInt(u64));
            defer for (&snapshots) |*snapshot| snapshot.close() catch {};
            try snapshots[0].capture(&resident_left.state, @splat(0x92));
            try snapshots[1].capture(&resident_right.state, @splat(0x93));
            try snapshots[2].capture(&split_left.state, @splat(0x92));
            try snapshots[3].capture(&split_right.state, @splat(0x93));
            traceConcurrentStage("snapshots-captured");

            const left_decode_id = left_ids[left_accepted..][0..1];
            const right_decode_id = right_ids[right_accepted..][0..1];
            const split_decode = try split_gate.run(&.{
                .{ .state = &split_left.state, .tokens = left_decode_id },
                .{ .state = &split_right.state, .tokens = right_decode_id },
            });
            try Self.equal("concurrent left subsequent decode", try resident_gate.one(resident_left, left_decode_id), try split_gate.slice(split_decode, 0, 1));
            try Self.equal("concurrent right subsequent decode", try resident_gate.one(resident_right, right_decode_id), try split_gate.slice(split_decode, 1, 2));
            try resident_gate.e.keep(resident_left, 1);
            try resident_gate.e.keep(resident_right, 1);
            try split_gate.e.keep(split_left, 1);
            try split_gate.e.keep(split_right, 1);
            traceConcurrentStage("decode-committed");

            try snapshots[0].restore(&resident_left.state, @splat(0x92));
            try snapshots[1].restore(&resident_right.state, @splat(0x93));
            try snapshots[2].restore(&split_left.state, @splat(0x92));
            try snapshots[3].restore(&split_right.state, @splat(0x93));
            try sameLogicalState(resident_gate, split_gate, "concurrent left restored state", resident_left, split_left);
            try sameLogicalState(resident_gate, split_gate, "concurrent right restored state", resident_right, split_right);
            traceConcurrentStage("restore-logical-exact");
            try resident_gate.sameSnapshotPayload("concurrent left resident snapshot restore", resident_left, &snapshots[0], @splat(0x92));
            try resident_gate.sameSnapshotPayload("concurrent right resident snapshot restore", resident_right, &snapshots[1], @splat(0x93));
            try split_gate.sameSnapshotPayload("concurrent left split snapshot restore", split_left, &snapshots[2], @splat(0x92));
            try split_gate.sameSnapshotPayload("concurrent right split snapshot restore", split_right, &snapshots[3], @splat(0x93));
            traceConcurrentStage("restore-payload-exact");

            const left_cancel_ids = left_ids[left_accepted..][0..2];
            const right_cancel_ids = right_ids[right_accepted..][0..2];
            const split_cancel = try split_gate.run(&.{
                .{ .state = &split_left.state, .tokens = left_cancel_ids },
                .{ .state = &split_right.state, .tokens = right_cancel_ids },
            });
            try Self.equal("concurrent left cancelled verification", try resident_gate.one(resident_left, left_cancel_ids), try split_gate.slice(split_cancel, 0, 2));
            try Self.equal("concurrent right cancelled verification", try resident_gate.one(resident_right, right_cancel_ids), try split_gate.slice(split_cancel, 2, 4));
            traceConcurrentStage("cancellation-verification-exact");
            try resident_left.state.abort();
            try resident_right.state.abort();
            try split_left.state.abort();
            try split_right.state.abort();
            try sameLogicalState(resident_gate, split_gate, "concurrent left cancelled state", resident_left, split_left);
            try sameLogicalState(resident_gate, split_gate, "concurrent right cancelled state", resident_right, split_right);
            traceConcurrentStage("cancellation-state-exact");
            try resident_gate.sameSnapshotPayload("concurrent left resident cancelled state", resident_left, &snapshots[0], @splat(0x92));
            try resident_gate.sameSnapshotPayload("concurrent right resident cancelled state", resident_right, &snapshots[1], @splat(0x93));
            try split_gate.sameSnapshotPayload("concurrent left split cancelled state", split_left, &snapshots[2], @splat(0x92));
            try split_gate.sameSnapshotPayload("concurrent right split cancelled state", split_right, &snapshots[3], @splat(0x93));
            traceConcurrentStage("cancellation-payload-exact");

            try resident_gate.e.release(resident_left);
            try resident_gate.e.release(resident_right);
            try split_gate.e.release(split_left);
            try split_gate.e.release(split_right);
            const reused_resident_left = try resident_gate.e.lease();
            const reused_resident_right = try resident_gate.e.lease();
            const reused_split_left = try split_gate.e.lease();
            const reused_split_right = try split_gate.e.lease();
            try seedNonzeroRecurrent(resident_gate, reused_resident_left, 5);
            try seedNonzeroRecurrent(resident_gate, reused_resident_right, 23);
            try seedNonzeroRecurrent(split_gate, reused_split_left, 5);
            try seedNonzeroRecurrent(split_gate, reused_split_right, 23);
            const reuse_left_width: usize = 3;
            const reuse_right_width: usize = 4;
            const reuse_packed_width: usize = 7;
            const split_reuse = try split_gate.run(&.{
                .{ .state = &reused_split_left.state, .tokens = left_ids[0..reuse_left_width] },
                .{ .state = &reused_split_right.state, .tokens = right_ids[0..reuse_right_width] },
            });
            try Self.equal("reused left stream verification", try resident_gate.one(reused_resident_left, left_ids[0..reuse_left_width]), try split_gate.slice(split_reuse, 0, reuse_left_width));
            try Self.equal("reused right stream verification", try resident_gate.one(reused_resident_right, right_ids[0..reuse_right_width]), try split_gate.slice(split_reuse, reuse_left_width, reuse_packed_width));
            try resident_gate.e.keep(reused_resident_left, reuse_left_width);
            try resident_gate.e.keep(reused_resident_right, 1);
            try split_gate.e.keep(reused_split_left, reuse_left_width);
            try split_gate.e.keep(reused_split_right, 1);
            try sameLogicalState(resident_gate, split_gate, "reused left stream state", reused_resident_left, reused_split_left);
            try sameLogicalState(resident_gate, split_gate, "reused right stream state", reused_resident_right, reused_split_right);
            traceConcurrentStage("release-reuse-exact");
            if (fixture.say == .all) std.debug.print(
                "PASS qwen4 split concurrent resident-reference parity: distinct prompts and nonzero states, mixed acceptance, exact verification/decode outputs, snapshot restoration, cancellation and release/reuse\n",
                .{},
            );
        }
        fn splitPrefillCancellation(resident_gate: *Self, split_gate: *Self, ids: []const u32, other_ids: []const u32) !void {
            const Lanes = @import("lanes_adapter.zig").Adapter(E, D, L);
            const chunks = [_]u32{4};
            if (ids.len < 8 or other_ids.len < 8) return error.Qwen4DeviceRotationShape;
            var adapter = try Lanes.init(split_gate.a, split_gate.e, split_gate.d);
            defer adapter.deinitDrained();
            const backend = adapter.backend();
            traceConcurrentStage("prefill-adapter-ready");

            const ref_slot = try resident_gate.e.lease();
            defer resident_gate.e.release(ref_slot) catch {};
            try seedNonzeroRecurrent(resident_gate, ref_slot, 29);
            var split_stream = try L.Stream.init(split_gate.a, .{ .id = "rotation-prefill", .prompt = ids[0..8], .max_new = 1, .chunks = &chunks, .drafts = false });
            defer split_stream.deinit(split_gate.a);
            const split_prefill_slot = (try adapter.acquire(&split_stream)).slot.?;
            try seedNonzeroRecurrent(split_gate, split_prefill_slot, 29);
            if (split_prefill_slot.state.frameRotation().?.rollback_projections != null) return error.Qwen4PrefillAllocatedRollback;
            const split_allocated = split_prefill_slot.state.frameRotation().?.allocated_device_bytes;
            if (try backend.vtable.prefill_step.?(backend.ptr, &split_stream, 0)) return error.Qwen4PrefillEndedEarly;
            traceConcurrentStage("prefill-first-chunk-produced");
            var p: cfg.Problem = .{};
            try resident_gate.e.forwardRowsPrefill(&.{.{ .state = &ref_slot.state, .tokens = ids[0..4], .commit_mode = .full_or_zero }}, .all, true, false, E.NoDraw{}, &p);
            try resident_gate.e.keep(ref_slot, 4);
            try sameLogicalState(resident_gate, split_gate, "split prefill first full-or-zero chunk", ref_slot, split_prefill_slot);
            if (split_prefill_slot.state.frameRotation().?.rollback_projections != null or split_prefill_slot.state.frameRotation().?.allocated_device_bytes != split_allocated) return error.Qwen4PrefillAllocatedRollback;
            traceConcurrentStage("prefill-first-chunk-exact");
            if (!try backend.vtable.prefill_step.?(backend.ptr, &split_stream, 0)) return error.Qwen4PrefillDidNotFinish;
            traceConcurrentStage("prefill-second-chunk-produced");
            try resident_gate.e.forwardRowsPrefill(&.{.{ .state = &ref_slot.state, .tokens = ids[4..8], .commit_mode = .full_or_zero }}, .all, true, false, E.NoDraw{}, &p);
            try resident_gate.e.keep(ref_slot, 4);
            try sameLogicalState(resident_gate, split_gate, "split prefill second full-or-zero chunk", ref_slot, split_prefill_slot);
            if (split_prefill_slot.state.frameRotation().?.rollback_projections != null or split_prefill_slot.state.frameRotation().?.allocated_device_bytes != split_allocated) return error.Qwen4PrefillAllocatedRollback;
            traceConcurrentStage("prefill-second-chunk-exact");
            backend.vtable.release(backend.ptr, &split_stream);
            traceConcurrentStage("prefill-stream-released");

            const cancel_slot = try resident_gate.e.lease();
            defer resident_gate.e.release(cancel_slot) catch {};
            try seedNonzeroRecurrent(resident_gate, cancel_slot, 7);
            var cancel = struct {
                checks: usize = 0,
                fn check(ptr: *anyopaque) bool {
                    const self: *@This() = @ptrCast(@alignCast(ptr));
                    self.checks += 1;
                    return self.checks > 1;
                }
            }{};
            var cancelled_stream = try L.Stream.init(split_gate.a, .{ .id = "rotation-prefill-cancel", .prompt = other_ids[0..8], .max_new = 1, .chunks = &chunks, .drafts = false, .cancel_check = .{ .ptr = &cancel, .check = @TypeOf(cancel).check } });
            defer cancelled_stream.deinit(split_gate.a);
            const split_cancel_slot = (try adapter.acquire(&cancelled_stream)).slot.?;
            try seedNonzeroRecurrent(split_gate, split_cancel_slot, 7);
            if (split_cancel_slot.state.frameRotation().?.rollback_projections != null) return error.Qwen4PrefillAllocatedRollback;
            const cancel_allocated = split_cancel_slot.state.frameRotation().?.allocated_device_bytes;
            if (try backend.vtable.prefill_step.?(backend.ptr, &cancelled_stream, 0)) return error.Qwen4PrefillEndedEarly;
            traceConcurrentStage("cancel-prefill-first-chunk-produced");
            try resident_gate.e.forwardRowsPrefill(&.{.{ .state = &cancel_slot.state, .tokens = other_ids[0..4], .commit_mode = .full_or_zero }}, .all, true, false, E.NoDraw{}, &p);
            try resident_gate.e.keep(cancel_slot, 4);
            try sameLogicalState(resident_gate, split_gate, "split prefill cancellation committed prefix", cancel_slot, split_cancel_slot);
            if (split_cancel_slot.state.frameRotation().?.rollback_projections != null or split_cancel_slot.state.frameRotation().?.allocated_device_bytes != cancel_allocated) return error.Qwen4PrefillAllocatedRollback;
            traceConcurrentStage("cancel-prefill-prefix-exact");
            const cancel_result = backend.vtable.prefill_step.?(backend.ptr, &cancelled_stream, 0);
            if (cancel_result) |_| return error.Qwen4PrefillCancellationIgnored else |err| if (err != error.Cancelled) return err;
            traceConcurrentStage("cancel-prefill-cancelled");
            try sameLogicalState(resident_gate, split_gate, "split prefill cancellation retained exact prefix", cancel_slot, split_cancel_slot);
            if (!split_gate.e.healthy() or cancelled_stream.fill_at.load(.acquire) != 4 or split_cancel_slot.state.frameRotation().?.rollback_projections != null)
                return error.Qwen4PrefillCancellationState;
            traceConcurrentStage("cancel-prefill-state-exact");
            backend.vtable.release(backend.ptr, &cancelled_stream);
            if (fixture.say == .all) std.debug.print("PASS qwen4 CUDA split prefill: production adapter commits exact full-or-zero chunk states and cancellation prefix without rollback projections\n", .{});
        }
        fn discardTrace(_: *anyopaque, _: []const u8, _: B.Buffer, _: usize, _: usize, _: usize, _: @import("node_trace.zig").Kind, _: usize) anyerror!void {}
        pub fn runFrameRotation(a: std.mem.Allocator, io: std.Io, b: *B, loader: anytype, d: *D) !void {
            var arena: std.heap.ArenaAllocator = .init(a);
            defer arena.deinit();
            const mem = arena.allocator();
            const file = try fixture.Fixture.open(a, io);
            defer file.close();

            var resident_problem: cfg.Problem = .{};
            const resident = try E.open(a, io, file.path, b, .{ .capacity = 32, .window = 16, .streams = 2, .budget = std.math.maxInt(u64), .frame_rotation = .disabled, .frame_rotation_metrics = true }, &resident_problem, loader);
            var resident_closed = false;
            defer if (!resident_closed) resident.close() catch {};

            var split_problem: cfg.Problem = .{};
            const split = try E.open(a, io, file.path, b, .{ .capacity = 32, .window = 16, .streams = 2, .budget = std.math.maxInt(u64), .frame_rotation = .enabled, .frame_rotation_metrics = true }, &split_problem, loader);
            var split_closed = false;
            defer if (!split_closed) split.close() catch {};

            var trace_problem: cfg.Problem = .{};
            const trace_engine = try E.open(a, io, file.path, b, .{ .capacity = 32, .window = 16, .streams = 1, .budget = std.math.maxInt(u64), .frame_rotation = .enabled, .frame_rotation_metrics = true }, &trace_problem, loader);
            var trace_closed = false;
            defer if (!trace_closed) trace_engine.close() catch {};
            traceConcurrentStage("engines-opened");

            const buffer_bytes = 32 * resident.c.vocab * @sizeOf(u16);
            const resident_buffer = try b.allocate(buffer_bytes);
            var resident_buffer_released = false;
            defer if (!resident_buffer_released) {
                if (b.drain()) |_| b.release(resident_buffer) else |_| {}
            };
            const split_buffer = try b.allocate(buffer_bytes);
            var split_buffer_released = false;
            defer if (!split_buffer_released) {
                if (b.drain()) |_| b.release(split_buffer) else |_| {}
            };

            var resident_gate: Self = .{ .a = mem, .e = resident, .d = d, .buffer = resident_buffer };
            var split_gate: Self = .{ .a = mem, .e = split, .d = d, .buffer = split_buffer };
            traceConcurrentStage("buffers-ready");
            const doc = try std.json.parseFromSlice(fixture.Oracle, mem, fixture.cuda_rotation_reference, .{});
            const ids = doc.value.tokens;
            if (ids.len != 16) return error.Qwen4DeviceRotationShape;
            const other = [_]u32{ 19, 1, 4, 17, 9, 6, 12, 24, 8, 3, 5, 11, 20, 23, 25, 26 };

            var trace_marker: u8 = 0;
            const sink: @import("node_trace.zig").Sink(B) = .{ .ctx = &trace_marker, .emit = discardTrace };
            const trace_slot = try trace_engine.lease();
            const trace_allocation_before = trace_slot.state.frameRotation().?.allocated_device_bytes;
            trace_engine.trace = sink;
            trace_engine.gpu.trace = null;
            var trace_p: cfg.Problem = .{};
            const trace_result = trace_engine.forward(&.{.{ .state = &trace_slot.state, .tokens = ids[0..2] }}, E.NoDraw{}, &trace_p);
            trace_engine.trace = null;
            if (trace_result) |_| {
                return error.Qwen4FrameRotationTraceWasAccepted;
            } else |err| {
                if (err != error.Qwen4FrameRotationTraceUnsupported) return err;
            }
            if (!trace_engine.healthy() or trace_slot.state.pos != 0 or trace_slot.state.base_flags.valid or trace_slot.state.frameRotation().?.rollback_projections != null or trace_slot.state.frameRotation().?.allocated_device_bytes != trace_allocation_before)
                return error.Qwen4FrameRotationTraceMutatedState;

            // Backend-only trace sinks must be rejected by the engine before batch preparation too.
            trace_engine.gpu.trace = sink;
            const backend_trace_result = trace_engine.forward(&.{.{ .state = &trace_slot.state, .tokens = ids[0..2] }}, E.NoDraw{}, &trace_p);
            if (backend_trace_result) |_| {
                return error.Qwen4FrameRotationBackendTraceWasAccepted;
            } else |err| {
                if (err != error.Qwen4FrameRotationTraceUnsupported) return err;
            }
            if (!trace_engine.healthy() or trace_slot.state.pos != 0 or trace_slot.state.base_flags.valid or trace_slot.state.frameRotation().?.rollback_projections != null or trace_slot.state.frameRotation().?.allocated_device_bytes != trace_allocation_before)
                return error.Qwen4FrameRotationBackendTraceMutatedState;

            const greedy_trace_output = try b.allocate(4);
            var greedy_trace_released = false;
            defer if (!greedy_trace_released) {
                if (b.drain()) |_| b.release(greedy_trace_output) else |_| {}
            };
            const greedy_trace_result = trace_engine.forwardGreedy(&.{.{ .state = &trace_slot.state, .tokens = ids[0..2] }}, greedy_trace_output, 0, &trace_p);
            if (greedy_trace_result) |_| {
                return error.Qwen4FrameRotationGreedyTraceWasAccepted;
            } else |err| {
                if (err != error.Qwen4FrameRotationTraceUnsupported) return err;
            }
            if (!trace_engine.healthy() or trace_slot.state.pos != 0 or trace_slot.state.base_flags.valid or trace_slot.state.frameRotation().?.rollback_projections != null or trace_slot.state.frameRotation().?.allocated_device_bytes != trace_allocation_before)
                return error.Qwen4FrameRotationGreedyTraceMutatedState;
            try b.drain();
            b.release(greedy_trace_output);
            greedy_trace_released = true;
            trace_engine.gpu.trace = null;

            traceConcurrentStage("trace-refusal-exact");
            try trace_engine.forward(&.{.{ .state = &trace_slot.state, .tokens = ids[0..2] }}, E.NoDraw{}, &trace_p);
            try trace_engine.keep(trace_slot, 2);
            if (!trace_engine.healthy()) return error.Qwen4FrameRotationTracePoisonedEngine;
            if (fixture.say == .all) std.debug.print("PASS qwen4 split-trace refusal: explicit split policy rejects trace before rotation qualification\n", .{});

            // Use fresh split slots before arbitrary-prefix verification retains projection storage for reuse.
            splitPrefillCancellation(&resident_gate, &split_gate, ids, &other) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 prefill gate error={t}\n", .{err});
                return err;
            };
            traceConcurrentStage("prefill-gate-complete");
            const resident_slot = try resident.lease();
            const resident_other_slot = try resident.lease();
            const replay_slot = try split.lease();
            const prefix_slot = try split.lease();
            const resident_oracle = try resident_gate.one(resident_slot, ids);
            const split_oracle = try split_gate.one(replay_slot, ids);
            try fixture.oracle(doc.value, resident_oracle.logits, resident_oracle.picks);
            try fixture.oracle(doc.value, split_oracle.logits, split_oracle.picks);
            try Self.equal("resident and split full-accept verification before commit", resident_oracle, split_oracle);
            traceConcurrentStage("full-accept-verification-exact");
            try resident.keep(resident_slot, ids.len);
            try split.keep(replay_slot, ids.len);
            if (fixture.say == .all) std.debug.print("PASS qwen4 CUDA 16-row binary64 oracle: resident and split full-accept logits and token picks\n", .{});
            frameRotationStateGate(&resident_gate, resident_slot, &split_gate, replay_slot, prefix_slot, ids) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 state gate error={t}\n", .{err});
                return err;
            };
            traceConcurrentStage("state-gate-complete");
            concurrentRotationLifetime(&resident_gate, resident_slot, resident_other_slot, &split_gate, replay_slot, prefix_slot, ids, &other) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 concurrent gate error={t}\n", .{err});
                return err;
            };
            traceConcurrentStage("concurrent-gate-complete");
            resident.release(resident_slot) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 release resident left error={t}\n", .{err});
                return err;
            };
            resident.release(resident_other_slot) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 release resident right error={t}\n", .{err});
                return err;
            };
            split.release(replay_slot) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 release split left error={t}\n", .{err});
                return err;
            };
            split.release(prefix_slot) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 release split right error={t}\n", .{err});
                return err;
            };
            traceConcurrentStage("frame-rotation-slots-released");
            try b.drain();
            b.release(split_buffer);
            split_buffer_released = true;
            b.release(resident_buffer);
            resident_buffer_released = true;
            try trace_engine.close();
            trace_closed = true;
            try split.close();
            split_closed = true;
            try resident.close();
            resident_closed = true;
        }
    };
}
