//! A readout's end on the device: the span means, steps 3 to 7 of the head, and the BF16 logits to the host.
const std = @import("std");
const cuda = @import("cuda");
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const Head = @import("head.zig").Head;
const State = @import("state.zig").State;
const attn = @import("attention.zig");

/// Async D2H into a persistent pinned stage drained via Grace WFE Waiter; quarantines stage on wait failure.
fn downloadLogits(d: *const cuda.Driver, stage_slot: *?cuda.HostBuffer, out: u64, logits: []u16, s: Stream) !void {
    const nbytes = logits.len * 2;
    var waiter: cuda.host_wait.Waiter = .{};
    defer waiter.deinit();
    if (nbytes == 0) {
        try waiter.synchronize(s);
        return;
    }
    if (stage_slot.*) |*existing| {
        if (existing.bytes.len < nbytes) {
            existing.free();
            stage_slot.* = null;
        }
    }
    if (stage_slot.* == null) stage_slot.* = try cuda.HostBuffer.alloc(d, nbytes);
    const stage = &stage_slot.*.?;
    const dev: DeviceBuffer = .{ .d = d, .ptr = out, .len = nbytes, .borrowed = true };
    try dev.downloadAsync(0, stage.bytes[0..nbytes], s.handle);
    waiter.synchronize(s) catch |err| {
        const quarantined = stage_slot.*.?;
        stage_slot.* = null;
        cuda.copy_source.retainPinned(d, quarantined, s);
        return err;
    };
    @memcpy(std.mem.sliceAsBytes(logits), stage.bytes[0..nbytes]);
}

/// One logit per option (BF16 bits, option order) once every prompt row is consumed.
pub fn finish(h: *Head, st: *State, logits: []u16, s: Stream) !void {
    if (st.consumed != st.rows) return error.ReadoutUnfinished;
    if (logits.len != st.options) return error.InvalidReadoutLogits;
    const c = h.cfg;
    const H: usize = c.hidden_size;
    const W: usize = c.width;
    const Q = st.questions;
    const T = st.options;
    const L = h.layout;
    const w = &h.w.w;
    const f = h.fns;
    const qv = h.at(L.qv);
    const cv = h.at(L.cv);
    const ev = h.at(L.ev);
    const lex = h.at(L.lex);
    const routed = h.at(L.routed);
    const tmp = h.at(L.tmp);
    const opt_spans = st.spans(h) + Q * 8;
    // step 2: the span means, and each option's mean of the lm_head rows of its tokens (read from the packed head)
    try f.spanMeans(s, st.sums(h), st.spans(h), Q, H, qv);
    try f.spanMeans(s, st.sums(h) + Q * H * 4, opt_spans, T, H, cv);
    const zero: DeviceBuffer = .{ .d = h.d, .ptr = lex, .len = T * H * 4, .borrowed = true };
    try zero.fill8(0, s.handle);
    try f.lexSums(s, h.table, st.ids(h), H, opt_spans, T, lex, h.row_major);
    try f.spanMeans(s, lex, opt_spans, T, H, ev);
    // step 3: (W_ctx c + W_lex e) + W_oq q, each product and sum rounded
    try h.linear(s, cv, T, w.option_context, null, routed, W, H);
    try h.linear(s, ev, T, w.option_lexical, null, tmp, W, H);
    try h.add(s, routed, tmp, routed, T * W);
    const oq = h.at(L.fields);
    try h.linear(s, qv, Q, w.option_question, null, oq, W, H);
    for (0..Q) |k| try h.broadcast(s, oq + k * W * 2, tmp + st.first[k] * W * 2, st.first[k + 1] - st.first[k], W);
    try h.add(s, routed, tmp, routed, T * W);
    // step 4: the options route over the memory
    for (w.evidence) |e| try attn.evidence(h, s, e, routed, T, st.memory(h), st.rows);
    // step 5: each field from its projection, its options' weighted summary, the last row and its type
    const fields = h.at(L.fields);
    const summary = h.at(L.summary);
    try h.linear(s, qv, Q, w.question, null, fields, W, H);
    try f.optionSummary(s, routed, fields, st.firsts(h), Q, W, h.at(L.weights), summary);
    try h.norm(s, summary, w.option_summary_norm, tmp, Q, W);
    try h.add(s, fields, tmp, fields, Q * W);
    const gp = h.at(L.gp);
    try h.linear(s, st.g(h), 1, w.global, null, gp, W, H);
    try h.broadcast(s, gp, tmp, Q, W);
    try h.add(s, fields, tmp, fields, Q * W);
    for (st.types, 0..) |t, k| try h.broadcast(s, w.type_embedding + @as(usize, t) * W * 2, tmp + k * W * 2, 1, W);
    try h.add(s, fields, tmp, fields, Q * W);
    // step 6: the decoder layers over the fields and the unnormed memory, then the field norm
    for (w.layers) |d| try attn.decoder(h, s, d, fields, Q, st.memory(h), st.rows);
    try h.norm(s, fields, w.field_norm, summary, Q, W);
    // step 7: the prior and cosine, the scorer over [f, o, f o, |f - o|], then the gate
    const opts = h.at(L.opts);
    const feat = h.at(L.feat);
    const hid = h.at(L.hid);
    const res = h.at(L.res);
    const pc = h.at(L.pc);
    const out = h.at(L.logits);
    try h.norm(s, routed, w.option_norm, opts, T, W);
    try f.logits(s, .{ .fields = summary, .opts = opts, .qv = qv, .g = st.g(h), .lex = ev, .owner = st.owner(h), .width = W, .hidden = H, .prior_scale = h.w.s.prior_scale, .prior = pc, .cosine = pc + T * 4, .feat = feat }, T);
    try h.linear(s, feat, T, w.scorer_up.weight, w.scorer_up.bias, hid, W, 4 * W);
    try f.gelu(s, hid, T * W);
    try h.linear(s, hid, T, w.scorer_down.weight, w.scorer_down.bias, res, 1, W);
    try f.combine(s, pc, pc + T * 4, res, T, h.w.s.joint_scale, h.w.s.gate, out);
    try downloadLogits(h.d, &h.logits_stage, out, logits, s);
}

fn stubApiFn(comptime FnPtr: type) FnPtr {
    const info = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
    const P = info.param_types;
    const R = info.return_type.?;
    const ret: R = if (R == cuda.abi.Result) cuda.abi.error_not_found else @compileError("unexpected abi return type");
    return switch (P.len) {
        0 => &struct {
            fn f() callconv(.c) R {
                return ret;
            }
        }.f,
        1 => &struct {
            fn f(_: P[0].?) callconv(.c) R {
                return ret;
            }
        }.f,
        2 => &struct {
            fn f(_: P[0].?, _: P[1].?) callconv(.c) R {
                return ret;
            }
        }.f,
        3 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?) callconv(.c) R {
                return ret;
            }
        }.f,
        4 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?) callconv(.c) R {
                return ret;
            }
        }.f,
        5 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?) callconv(.c) R {
                return ret;
            }
        }.f,
        6 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?, _: P[5].?) callconv(.c) R {
                return ret;
            }
        }.f,
        11 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?, _: P[5].?, _: P[6].?, _: P[7].?, _: P[8].?, _: P[9].?, _: P[10].?) callconv(.c) R {
                return ret;
            }
        }.f,
        else => @compileError("unhandled abi.Api arity"),
    };
}

fn stubErrorText(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
    out.* = "STUB";
    return cuda.abi.success;
}

fn makeStubDriver() cuda.Driver {
    var api: cuda.abi.Api = undefined;
    const info = @typeInfo(cuda.abi.Api).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(api, name) = stubApiFn(T);
    }
    api.cuGetErrorName = stubErrorText;
    api.cuGetErrorString = stubErrorText;
    return .{ .lib = undefined, .api = api, .func_name = null, .write_value32 = null };
}

test "joint schema finish: downloadLogits stages async D2H in pinned memory and quarantines on wait failure" {
    const t = std.testing;
    const Fake = struct {
        var pinned_mem: [64]u8 align(16) = @splat(0);
        var host_allocs: usize = 0;
        var host_frees: usize = 0;
        var d2h_async_calls: usize = 0;
        var d2h_sync_calls: usize = 0;
        var sync_calls: usize = 0;
        var copy_after_sync: usize = 0;
        var last_dst: usize = 0;
        var last_src: cuda.abi.DevicePtr = 0;
        var last_stream: cuda.abi.Stream = null;
        var fail_sync: bool = false;
        var payload: [4]u16 = .{ 0x3c00, 0x4000, 0xc000, 0x3f80 };

        fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            host_allocs += 1;
            out.* = &pinned_mem;
            return cuda.abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
            host_frees += 1;
            return cuda.abi.success;
        }
        fn d2hAsync(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize, stream: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            if (sync_calls > 0 and d2h_async_calls == 0) copy_after_sync += 1;
            d2h_async_calls += 1;
            last_dst = @intFromPtr(dst.?);
            last_src = src;
            last_stream = stream;
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], std.mem.sliceAsBytes(&payload)[0..n]);
            return cuda.abi.success;
        }
        fn d2hSync(_: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
            d2h_sync_calls += 1;
            return cuda.abi.success;
        }
        fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            sync_calls += 1;
            return if (fail_sync) cuda.abi.error_not_ready else cuda.abi.success;
        }
    };
    Fake.host_allocs = 0;
    Fake.host_frees = 0;
    Fake.d2h_async_calls = 0;
    Fake.d2h_sync_calls = 0;
    Fake.sync_calls = 0;
    Fake.copy_after_sync = 0;
    Fake.last_dst = 0;
    Fake.fail_sync = false;

    var d = makeStubDriver();
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuMemcpyDtoHAsync_v2 = Fake.d2hAsync;
    d.api.cuMemcpyDtoH_v2 = Fake.d2hSync;
    d.api.cuStreamSynchronize = Fake.streamSync;
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(0x77) };

    var stage: ?cuda.HostBuffer = null;
    defer if (stage) |*b| b.free();
    const kept_before = cuda.copy_source.retained();

    // First call allocates pinned stage, queues D2H into pinned memory (not caller's pageable slice), and drains.
    var logits: [4]u16 = @splat(0);
    try downloadLogits(&d, &stage, 0x4000, &logits, s);
    try t.expect(stage != null);
    try t.expectEqual(@as(usize, 1), Fake.host_allocs);
    try t.expectEqual(@as(usize, 0), Fake.host_frees);
    try t.expectEqual(@as(usize, 1), Fake.d2h_async_calls);
    try t.expectEqual(@as(usize, 0), Fake.d2h_sync_calls);
    try t.expectEqual(@as(usize, 1), Fake.sync_calls);
    try t.expectEqual(@as(usize, 0), Fake.copy_after_sync);
    try t.expectEqual(@intFromPtr(&Fake.pinned_mem), Fake.last_dst);
    try t.expect(Fake.last_dst != @intFromPtr(&logits));
    try t.expectEqual(@as(cuda.abi.DevicePtr, 0x4000), Fake.last_src);
    try t.expectEqual(s.handle, Fake.last_stream);
    try t.expectEqualSlices(u16, &Fake.payload, &logits);

    // Second call reuses the persistent pinned stage with zero extra cuMemHostAlloc calls.
    var logits2: [4]u16 = @splat(0);
    try downloadLogits(&d, &stage, 0x4000, &logits2, s);
    try t.expectEqual(@as(usize, 1), Fake.host_allocs);
    try t.expectEqual(@as(usize, 0), Fake.host_frees);
    try t.expectEqual(@as(usize, 2), Fake.d2h_async_calls);
    try t.expectEqualSlices(u16, &Fake.payload, &logits2);

    // Empty logits slice skips the D2H transfer while still synchronizing the stream once.
    try downloadLogits(&d, &stage, 0x4000, &.{}, s);
    try t.expectEqual(@as(usize, 2), Fake.d2h_async_calls);
    try t.expectEqual(@as(usize, 3), Fake.sync_calls);

    // Failed wait detaches and quarantines the pinned stage without freeing it or writing caller's logits.
    Fake.fail_sync = true;
    var untouched: [4]u16 = @splat(0x1111);
    try t.expectError(error.NotReady, downloadLogits(&d, &stage, 0x4000, &untouched, s));
    try t.expect(stage == null);
    try t.expectEqual(@as(usize, 0), Fake.host_frees);
    try t.expectEqual(@as(usize, 0), Fake.d2h_sync_calls);
    try t.expectEqual(kept_before + 1, cuda.copy_source.retained());
    try t.expect(std.mem.allEqual(u16, &untouched, 0x1111));

    // Subsequent successful stream sync reclaims and frees the quarantined pinned stage.
    Fake.fail_sync = false;
    try cuda.copy_source.synchronizeStream(&d, s.handle);
    try t.expectEqual(kept_before, cuda.copy_source.retained());
    try t.expectEqual(@as(usize, 1), Fake.host_frees);
}

test "joint schema finish: waiter teardown retires pending marker strictly before stream destroy" {
    const t = std.testing;
    const Order = struct {
        var mem: [64]u8 align(16) = @splat(0);
        var destroyed: bool = false;
        var sync_after_destroy: usize = 0;
        var syncs: usize = 0;
        var syncs_before_free: usize = 0;
        var freed_before_destroy: bool = false;
        var freed: usize = 0;
        fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            out.* = &mem;
            return cuda.abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
            syncs_before_free = syncs;
            freed += 1;
            return cuda.abi.success;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            if (destroyed) sync_after_destroy += 1;
            syncs += 1;
            return cuda.abi.success;
        }
        fn destroy(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            freed_before_destroy = freed == 1;
            destroyed = true;
            return cuda.abi.success;
        }
    };
    Order.destroyed = false;
    Order.sync_after_destroy = 0;
    Order.syncs = 0;
    Order.syncs_before_free = 0;
    Order.freed_before_destroy = false;
    Order.freed = 0;

    var d = makeStubDriver();
    d.api.cuMemHostAlloc = Order.hostAlloc;
    d.api.cuMemFreeHost = Order.hostFree;
    d.api.cuStreamSynchronize = Order.sync;
    d.api.cuStreamDestroy_v2 = Order.destroy;
    {
        var s: Stream = .{ .d = &d, .handle = @ptrFromInt(0x88) };
        defer s.deinit();
        var waiter: cuda.host_wait.Waiter = .{};
        defer waiter.deinit();
        waiter.buf = try cuda.HostBuffer.alloc(&d, 64);
        waiter.pending = s;
    }
    try t.expect(Order.destroyed);
    try t.expectEqual(@as(usize, 0), Order.sync_after_destroy);
    try t.expectEqual(@as(usize, 1), Order.syncs_before_free);
    try t.expect(Order.freed_before_destroy);
    try t.expectEqual(@as(usize, 2), Order.syncs);
    try t.expectEqual(@as(usize, 1), Order.freed);
}
