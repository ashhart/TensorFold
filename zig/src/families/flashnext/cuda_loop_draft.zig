const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! --loop-adapter with MTP drafts: extra passes DeltaNet rollback and pending-row logs (Draft.loop).
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const Loop = @import("cuda_loop_state.zig").Loop;

        /// A sequence's DeltaNet slot past linear_n: the extra pass (1 ..) and the base layer it runs.
        pub const Slot = @import("loop_adapter.zig").LinearSlot;

        /// Each extra slot saved conv window and projection rows (one block), spare end state, and keeps.
        pub const Extra = struct {
            block: cuda.DeviceBuffer,
            /// Slot j's window end state when the pending-row log is off; swapped with seq.state on whole accept.
            spare: ?[]cuda.DeviceBuffer = null,
            /// Slot j is sequence state linear_n + j: pass-major, core DeltaNet layers (Loop.linearOffset).
            slots: []Slot,
            /// [passes - 1]: each extra pass Keep with core DeltaNet layers set; draft Keep.loop is this.
            keeps: []parts.Keep,
            /// Slot j pending-row log at j * logBytes() (draft control word shared across every slot).
            log: ?cuda.DeviceBuffer = null,

            fn slotBytes(layout: anytype) usize {
                const a = std.mem.alignForward;
                return a(usize, layout.conv, 256) + a(usize, layout.rows * layout.proj, 256);
            }

            /// One slot's pending-row log: the model's per-layer log size, on a 256-byte boundary.
            pub fn logBytes() usize {
                return std.mem.alignForward(usize, parts.late_rows * parts.late_row_bytes, 256);
            }

            /// Device bytes `init` takes for `lp` at draft layout (0 without adapter); `late` swaps spares for logs.
            pub fn bytes(lp: ?*const Loop, layout: anytype, late: bool) usize {
                const l = lp orelse return 0;
                return l.slots.linear * (slotBytes(layout) + if (late) logBytes() else layout.state);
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
                var spare: ?[]cuda.DeviceBuffer = null;
                if (ctl == 0) {
                    const sp = try gpa.alloc(cuda.DeviceBuffer, n);
                    errdefer gpa.free(sp);
                    var made: usize = 0;
                    errdefer for (sp[0..made]) |*b| b.free();
                    while (made < n) : (made += 1) sp[made] = try cuda.DeviceBuffer.alloc(driver, layout.state);
                    spare = sp;
                }
                errdefer if (spare) |sp| {
                    for (sp) |*b| b.free();
                    gpa.free(sp);
                };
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

            /// Each slot's window end state: 0 with a log (ReplaySSM), else its spare.
            fn aim(x: *Extra) void {
                for (x.slots, 0..) |sl, i| {
                    x.keeps[sl.pass - 1].layers[sl.layer].state_out = if (x.log != null) 0 else x.spare.?[i].ptr;
                }
            }

            /// A window kept whole: logged slots stay pending (ReplaySSM); else swap spares.
            pub fn settle(x: *Extra, seq: anytype) void {
                if (x.log != null) return;
                const sp = x.spare orelse return;
                for (seq.state[wt.linear_n..][0..sp.len], sp) |*a, *b| std.mem.swap(cuda.DeviceBuffer, a, b);
                x.aim();
            }

            /// Slot j's layer keep (its pass's Keep, at its base layer).
            pub fn keepOf(x: *const Extra, j: usize) parts.LayerKeep {
                const sl = x.slots[j];
                return x.keeps[sl.pass - 1].layers[sl.layer];
            }

            pub fn deinit(x: *Extra, gpa: std.mem.Allocator) void {
                if (x.log) |*b| b.free();
                if (x.spare) |sp| {
                    for (sp) |*b| b.free();
                    gpa.free(sp);
                }
                x.block.free();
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
