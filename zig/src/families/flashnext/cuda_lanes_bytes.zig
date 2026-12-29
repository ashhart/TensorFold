const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The Flash Next CUDA engine's device bytes: the checkpoint's weights, a placement's, the vision tower's.
        const std = @import("std");
        const core = @import("core");
        const weights = @import("cuda_prompt_wt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const config = @import("cuda_config.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);

        pub fn drafterWeightBytes(_: std.mem.Allocator, _: std.Io, o: anytype) !u64 {
            return if (o.drafts and o.drafter != null) dflash2.fixedBytes() else 0;
        }

        /// Device bytes of the checkpoint: the n-gram tables stay mapped, the MTP head counts; 0 if unread.
        pub fn deviceWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) u64 {
            if (@import("cuda_tfq3.zig").NS(S).isTfq3(gpa, io, dir)) return @import("cuda_tfq3.zig").NS(S).deviceWeightBytes(gpa, io, dir, true) catch 0;
            if (@import("cuda_exl3.zig").NS(S).isExl3(gpa, io, dir)) return @import("cuda_exl3.zig").NS(S).deviceWeightBytes(gpa, io, dir, true) catch 0;
            const main = weights.deviceBytes(gpa, io, dir) catch return 0;
            return main + mtp.headBytes(headFormat(gpa, io, dir) catch return 0, headShared(gpa, io, dir) catch mtp.Shared{ .width = weights.moe_w });
        }

        pub fn placementWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize, drafts: bool) !u64 {
            if (!@import("cuda_tp_plan.zig").NS(S).isSupportedWorld(world) or rank >= world) return error.BadRank;
            const mode = try config.mode(gpa, io, dir);
            if (mode == .tfq3) {
                return @import("cuda_tfq3.zig").NS(S).deviceWeightBytesRank(gpa, io, dir, world, rank, drafts);
            }
            if (mode == .exl3) {
                return @import("cuda_exl3.zig").NS(S).deviceWeightBytesRank(gpa, io, dir, world, rank, drafts);
            }
            if (mode == .modelopt) {
                const main = try @import("cuda_rank_memory.zig").NS(S).estimate(gpa, io, dir, world, rank);
                // Dense draft projections and vocabulary rows exceed the affine head's estimate.
                return main + if (drafts and rank == 0) mtp.headBytes(try headFormat(gpa, io, dir), try headShared(gpa, io, dir)) + (1 << 30) else @as(u64, 0);
            }
            if (world != 1) return error.UnsupportedQuantization;
            const main = try weights.deviceBytes(gpa, io, dir);
            return main + if (drafts) mtp.headBytes(try headFormat(gpa, io, dir), try headShared(gpa, io, dir)) else @as(u64, 0);
        }

        const routed = "language_model.mtp.layers.0.mlp.experts";

        /// The MTP head's routed expert format from its fused tensor or first expert's gate.
        pub fn headFormat(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !mtp.Routed {
            var store = try weights.Store.open(gpa, io, dir);
            defer store.deinit();
            // the store's aliases take the checkpoint's mtp.layers.0... as well as language_model.mtp.layers.0...
            if (store.has(routed ++ ".gate_up_proj")) return .bf16;
            const name = routed ++ ".0.gate_proj.weight";
            return if (store.has(name) and (try store.tensor(name)).dtype == .f8_e4m3) .fp8 else .nvfp4;
        }

        /// The head's shared expert on the device: gate_proj's rows and stored forms.
        pub fn headShared(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !mtp.Shared {
            var store = try weights.Store.open(gpa, io, dir);
            defer store.deinit();
            const root = "language_model.mtp.layers.0.mlp.shared_expert";
            if (!store.has(root ++ ".gate_proj.weight")) return .{ .width = weights.moe_w };
            // whole routed experts beside it are the modelopt load, which holds every row; the legacy path keeps moe_w
            if (!store.has(routed ++ ".0.gate_proj.weight") and !store.has(routed ++ ".gate_up_proj")) return .{ .width = weights.moe_w };
            const gate = try store.tensor(root ++ ".gate_proj.weight");
            const up = try store.tensor(root ++ ".up_proj.weight");
            const down = try store.tensor(root ++ ".down_proj.weight");
            return .{ .width = gate.dim(0), .gate = form(gate), .up = form(up), .down = form(down) };
        }

        /// One shared projection's stored form, from the checkpoint's tensor.
        fn form(t: core.safetensors.Tensor) mtp.Format {
            return switch (t.dtype) {
                .bf16 => .bf16,
                .f8_e4m3 => .mxfp8,
                else => .affine,
            };
        }

        /// The worlds Flash Next serves on CUDA; `native/cuda_refusal.place` refuses others by name before admission.
        pub const worlds = struct {
            pub const ids = [_]u32{ 1, 2, 4 };
            pub const refusal = "Flash Next on CUDA runs on 1, 2 or 4 GPUs (--tp 1, --tp 2 or --tp 4): serve with --tp 1, --tp 2 or --tp 4";
        };

        /// Whether a lane loads the MTP head: one GPU, or rank zero of a multi-rank world.
        pub fn ownsHead(drafts: bool, world: usize, rank: usize) bool {
            return drafts and (world == 1 or rank == 0);
        }

        /// Stream bytes a lane holds for drafts: its own head's chain, or one verification window on every follower.
        pub fn draftStreamBytes(drafts: bool, world: usize, head_n: ?usize, cap: usize, rows: usize, h: @import("cuda_heads.zig").NS(S).Heads) usize {
            if (head_n) |n| return mtp.Draft.bytes(cap, n, rows, h);
            return if (drafts and world > 1) mtp.Draft.bytes(cap, 1, rows, h) else 0;
        }

        /// The tower's weights and one call's scratch, which rank zero holds beside the text weights with --vision.
        pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32, _: u32) !u64 {
            if (rank != 0) return 0;
            const v = @import("qwen_vision");
            const c = ((try v.Settings.readWithVideo(a, io, dir, flashnext_geom.isQwen4Moe(S))) orelse return 0).tower; // no tower: open refuses --vision by name
            return v.Tower.weightBytes(c) + v.Tower.scratchBytes(c, v.max_patches);
        }
    };
}
