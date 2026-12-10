//! `--drafter` serving: the platform's draft kernels, the draft ops on the engine, the drafter on the lanes.
const std = @import("std");
const dw = @import("qwen27_dflash").weights;
const ops_ = @import("dflash2_ops.zig");

/// Platform `P` declares `DraftKernels` and `draftKernels`; without them the startup refusal stays.
pub fn Serve(comptime P: type, comptime E: type, comptime A: type, comptime L: type) type {
    const K = P.DraftKernels;
    const O = ops_.Ops(E, K);
    const Src = ops_.Bound(O, A, L);
    const Drafter = @import("dflash2_drafter.zig").Drafter(L);
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        k: *K,
        o: *O,
        source: Src,
        drafter: Drafter,
        mtp_bridge: ?*anyopaque = null,
        mtp_bridge_free: ?*const fn (std.mem.Allocator, *anyopaque) void = null,
        /// Device bytes the drafter takes beside the engine: tensors, caches, scratch, kernel buffers and tap rings.
        pub fn deviceBytes(g: *const dw.Graph, streams: usize) usize {
            const rings = streams * E.ringRows(@import("native_admission.zig").serving_window, 0) * E.tapRowBytes(g.config.tapIds().len, g.config.hidden);
            return ops_.deviceBytes(g, streams) + (if (@hasDecl(P, "draftKernelBytes")) P.draftKernelBytes() else 0) + rings;
        }
        pub fn open(a: std.mem.Allocator, platform: *P, e: *E, adapter: *A, g: *const dw.Graph, depth: u32, step_ms: f64) !*Self {
            const s = try a.create(Self);
            errdefer a.destroy(s);
            const k = try platform.draftKernels(a);
            errdefer k.deinit();
            const o = try O.init(a, e, k, g, e.slots.len);
            errdefer o.deinit();
            s.* = .{ .a = a, .k = k, .o = o, .source = .{ .ops = o, .adapter = adapter }, .drafter = undefined };
            s.drafter = try Drafter.init(a, o.ops(), g, s.source.source(), depth, step_ms, e.slots.len);
            return s;
        }
        /// Attaches Qwen4 native Layer-39 MTP head sharing DFlash2's Q4 draft head and command buffer.
        pub fn attachMtp(s: *Self, comptime Mtp: type, mtp: *Mtp) !void {
            const Bridge = struct {
                mtp: *Mtp,
                ops: *O,
                fn headEnc(ctx: *anyopaque, mixed: E.Tensor, kk: u32) anyerror!void {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    return b.ops.encodeDraftHeadTopk(mixed, kk);
                }
                fn headRead(ctx: *anyopaque, n_rows: usize, kk: u32, ids: []u32, vals: []f32) anyerror!void {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    return b.ops.readDraftHeadTopk(n_rows, kk, ids, vals);
                }
                fn openFn(ctx: *anyopaque, st: *L.Stream) anyerror!void {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    return b.mtp.hybridOpen(st);
                }
                fn releaseFn(ctx: *anyopaque, st: *L.Stream) void {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    b.mtp.hybridRelease(st);
                }
                fn absorbFn(ctx: *anyopaque, item: L.drafter.Absorb) anyerror!void {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    return b.mtp.hybridAbsorb(item);
                }
                fn inFrameEnc(ctx: *anyopaque, dst_buf: E.Storage.Buffer, dst_off: usize) anyerror!void {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    return b.mtp.hybridEncodeStep1InFrame(dst_buf, dst_off);
                }
                fn inFrameCommit(ctx: *anyopaque) anyerror!void {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    return b.mtp.hybridCommitStep1InFrame();
                }
                fn inFrameAbort(ctx: *anyopaque) void {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    b.mtp.hybridAbortStep1InFrame();
                }
                fn armStep1Fn(ctx: *anyopaque, st: *L.Stream, logical_start: u64, ring_base: u64, rows_opt: ?[]const u32, follow: []const u32, ids: []u32, vals: []f32, succeeded: *bool) anyerror!bool {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    succeeded.* = false;
                    const ok = try b.mtp.hybridArmStep1(st, logical_start, ring_base, rows_opt, follow);
                    if (!ok) return false;
                    b.ops.pending_mtp = .{
                        .ctx = ctx,
                        .encode = inFrameEnc,
                        .commit = inFrameCommit,
                        .abort = inFrameAbort,
                        .out_ids = ids,
                        .out_vals = vals,
                        .succeeded = succeeded,
                    };
                    return true;
                }
                fn clearStep1Fn(ctx: *anyopaque) void {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    b.ops.pending_mtp = null;
                    b.mtp.hybridAbortStep1InFrame();
                }
                fn step1Fn(ctx: *anyopaque, st: *L.Stream, logical_start: u64, ring_base: u64, rows_opt: ?[]const u32, follow: []const u32, kk: u32, ids: []u32, vals: []f32) anyerror!bool {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    return b.mtp.hybridStep1Topk(st, logical_start, ring_base, rows_opt, follow, headEnc, headRead, ctx, kk, ids, vals);
                }
                fn readoutFn(ctx: *anyopaque, st: *L.Stream, kk: u32, ids: []u32, vals: []f32) anyerror!bool {
                    const b: *@This() = @ptrCast(@alignCast(ctx));
                    return b.mtp.hybridReadoutTopk(st, headEnc, headRead, ctx, kk, ids, vals);
                }
            };
            const br = try s.a.create(Bridge);
            br.* = .{ .mtp = mtp, .ops = s.o };
            s.mtp_bridge = br;
            s.mtp_bridge_free = struct {
                fn free(a: std.mem.Allocator, ptr: *anyopaque) void {
                    a.destroy(@as(*Bridge, @ptrCast(@alignCast(ptr))));
                }
            }.free;
            s.drafter.mtp_assist = .{
                .ptr = br,
                .open = Bridge.openFn,
                .release = Bridge.releaseFn,
                .absorb = Bridge.absorbFn,
                .arm_step1 = Bridge.armStep1Fn,
                .clear_step1 = Bridge.clearStep1Fn,
                .step1_topk = Bridge.step1Fn,
                .readout_topk = Bridge.readoutFn,
            };
        }
        /// After the lane core and the drafted wrapper are gone, and the stream drained.
        pub fn deinit(s: *Self) void {
            if (s.mtp_bridge) |p| if (s.mtp_bridge_free) |f| f(s.a, p);
            s.drafter.deinit();
            s.o.deinit();
            s.k.deinit();
            s.a.destroy(s);
        }
    };
}
