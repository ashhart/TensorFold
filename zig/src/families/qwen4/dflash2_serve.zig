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
        /// Device bytes the drafter takes beside the engine: tensors, caches, scratch, kernel buffers and tap rings.
        pub fn deviceBytes(g: *const dw.Graph, streams: usize) usize {
            return deviceBytesFor(g, streams, 0);
        }
        /// Device bytes including tap rings sized for a wider prompt window `prefill_window` (0: serving window).
        pub fn deviceBytesFor(g: *const dw.Graph, streams: usize, prefill_window: usize) usize {
            return deviceBytesForHead(g, streams, prefill_window, true);
        }
        /// Device bytes with the optional pruned-head charge aligned to the target head's BF16 eligibility.
        pub fn deviceBytesForHead(g: *const dw.Graph, streams: usize, prefill_window: usize, head_bf16: bool) usize {
            const win = @max(@import("native_admission.zig").serving_window, prefill_window);
            const rings = streams * E.ringRows(win, 0) * E.tapRowBytes(g.config.tapIds().len, g.config.hidden);
            return ops_.deviceBytesHead(g, streams, head_bf16) + (if (@hasDecl(P, "draftKernelBytes")) P.draftKernelBytes() else 0) + rings;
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
            s.drafter.batched = true;
            if (@hasField(A, "tap_reach")) adapter.tap_reach = g.config.span() - 1;
            return s;
        }
        /// After the lane core and the drafted wrapper are gone, and the stream drained.
        pub fn deinit(s: *Self) void {
            if (@hasField(A, "tap_reach")) s.source.adapter.tap_reach = 0;
            s.drafter.deinit();
            s.o.deinit();
            s.k.deinit();
            s.a.destroy(s);
        }
    };
}
