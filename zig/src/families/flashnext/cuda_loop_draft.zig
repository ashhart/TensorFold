const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! --loop-adapter with MTP drafts: the extra passes' DeltaNet slots' rollback and pending-row logs (Draft.loop).
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const Loop = @import("cuda_loop_state.zig").Loop;

        /// A sequence's DeltaNet slot past linear_n: the extra pass (1 ..) and the base layer it runs.
        pub const Slot = @import("loop_adapter.zig").LinearSlot;

        /// Each extra slot's saved conv window and projection rows (one block), its own spare end state, and their keeps.
        pub const Extra = struct {
            block: cuda.DeviceBuffer,
            /// Slot j's window end state; swapped with the sequence's state linear_n + j when a window is kept whole.
            spare: []cuda.DeviceBuffer,
            /// Slot j is the sequence's state linear_n + j: pass-major, core DeltaNet layers in order (Loop.linearOffset).
            slots: []Slot,
            /// [passes - 1]: each extra pass's Keep with only its core DeltaNet layers set; the draft's Keep.loop is this.
            keeps: []parts.Keep,
            /// Slot j's pending-row log at j * logBytes() (the draft's control word shared: every slot keeps the same rows).
            log: ?cuda.DeviceBuffer = null,

            fn slotBytes(layout: anytype) usize {
                const a = std.mem.alignForward;
                return a(usize, layout.conv, 256) + a(usize, layout.rows * layout.proj, 256);
            }

            /// One slot's pending-row log: the model's per-layer log size, on a 256-byte boundary.
            pub fn logBytes() usize {
                return std.mem.alignForward(usize, parts.late_rows * parts.late_row_bytes, 256);
            }

            /// Device bytes `init` takes for `lp` at a draft's layout (0 without an adapter); `late` adds the slots' logs.
            pub fn bytes(lp: ?*const Loop, layout: anytype, late: bool) usize {
                const l = lp orelse return 0;
                return l.slots.linear * (slotBytes(layout) + layout.state + if (late) logBytes() else 0);
            }

            /// `ctl`: the draft's pending-row control word (its log's first bytes) when it keeps rows late; 0: no logs.
            pub fn init(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, lp: *const Loop, layout: anytype, ctl: u64) !Extra {
                const n = lp.slots.linear;
                const slots = try gpa.alloc(Slot, n);
                errdefer gpa.free(slots);
                if (try @import("loop_adapter.zig").extraLinear(slots, lp.cfg, .{}, lp.passes) != n) return error.LoopAdapterSlots;
                // slot j must be what the pass's view reads (Loop.linearOffset): pass p's core DeltaNet index li
                for (slots, 0..) |sl, j| {
                    if (!wt.linearLayer(sl.layer)) return error.LoopAdapterSlots;
                    const li = wt.linearIndex(sl.layer);
                    if (li < lp.li0 or j != (sl.pass - 1) * lp.lin_n + (li - lp.li0)) return error.LoopAdapterSlots;
                }
                const keeps = try gpa.alloc(parts.Keep, lp.passes - 1);
                errdefer gpa.free(keeps);
                @memset(keeps, .{});
                var block = try cuda.DeviceBuffer.alloc(driver, @max(1, n * slotBytes(layout)));
                errdefer block.free();
                const spare = try gpa.alloc(cuda.DeviceBuffer, n);
                errdefer gpa.free(spare);
                var made: usize = 0;
                errdefer for (spare[0..made]) |*b| b.free();
                while (made < n) : (made += 1) spare[made] = try cuda.DeviceBuffer.alloc(driver, layout.state);
                try block.fill8(0, stream.handle);
                var log: ?cuda.DeviceBuffer = if (ctl != 0) try cuda.DeviceBuffer.alloc(driver, @max(1, n * logBytes())) else null;
                errdefer if (log) |*b| b.free();
                for (slots, 0..) |sl, i| {
                    const lk = &keeps[sl.pass - 1].layers[sl.layer];
                    lk.hist = block.ptr + i * slotBytes(layout);
                    lk.proj = lk.hist + std.mem.alignForward(usize, layout.conv, 256);
                    if (log) |b| {
                        lk.log = b.ptr + i * logBytes();
                        lk.log_ctl = ctl;
                    }
                }
                var x: Extra = .{ .block = block, .spare = spare, .slots = slots, .keeps = keeps, .log = log };
                x.aim();
                return x;
            }

            /// Each slot's window end state into its spare.
            fn aim(x: *Extra) void {
                for (x.slots, x.spare) |sl, b| x.keeps[sl.pass - 1].layers[sl.layer].state_out = b.ptr;
            }

            /// A window kept whole: the slots' end states become the sequence's (Draft.settle's swap for linear_n on).
            pub fn settle(x: *Extra, seq: anytype) void {
                for (seq.state[wt.linear_n..][0..x.spare.len], x.spare) |*a, *b| std.mem.swap(cuda.DeviceBuffer, a, b);
                x.aim();
            }

            /// Slot j's layer keep (its pass's Keep, at its base layer).
            pub fn keepOf(x: *const Extra, j: usize) parts.LayerKeep {
                const sl = x.slots[j];
                return x.keeps[sl.pass - 1].layers[sl.layer];
            }

            pub fn deinit(x: *Extra, gpa: std.mem.Allocator) void {
                if (x.log) |*b| b.free();
                for (x.spare) |*b| b.free();
                x.block.free();
                gpa.free(x.spare);
                gpa.free(x.keeps);
                gpa.free(x.slots);
            }
        };

        /// The Keep a pass of the looped order reads: pass 0 the window's own, an extra pass its slots' (Keep.loop).
        pub fn passKeep(kp: *const parts.Keep, pass: usize) !*const parts.Keep {
            if (pass == 0) return kp;
            if (kp.loop.len < pass) return error.LoopAdapterDraftWithoutSlots;
            return &kp.loop[pass - 1];
        }
    };
}
