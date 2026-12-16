//! Metal indexed NVFP4 routed experts over a strided pool, each output bit-equal to the weight-only projection's.
const std = @import("std");

/// qwen4_nvfp4_experts' constants (moe_nvfp4.metal's Qwen4Nvfp4Experts).
pub const Args = extern struct {
    slots: i32,
    n: i32,
    k: i32,
    group: i32,
    /// Slot s reads x row s / repeat.
    repeat: i32,
    use_map: i32,
    use_gs_buf: i32,
    pad: i32 = 0,
    w_stride_bytes: u64,
    s_stride_bytes: u64,
    global_scale: f32 = 1.0,
};

/// A pool slot no expert maps to: its slots' outputs are zero.
pub const unmapped_slot: u32 = 0xffff_ffff;
/// The grouping kernel sorts at most this many slots in threadgroup memory.
pub const max_group_slots: i32 = 512;

/// `reference` runs every shape; `fast` and `grouped` need group 64 and K % 64 == 0.
pub const Form = enum { reference, fast, grouped };

/// The form `encode` takes: grouped from 11 slots, where tasks of four slots share an expert's reads.
pub fn form(args: Args) Form {
    if (args.group != 64 or @rem(args.k, 64) != 0) return .reference;
    return if (args.slots > 10 and args.slots <= max_group_slots) .grouped else .fast;
}

/// moe_nvfp4.metal before its header is in place.
pub const template_text = @embedFile("../../../kernels/metal/qwen4/moe_nvfp4.metal");

pub fn source(a: std.mem.Allocator) ![]u8 {
    return sourceOf(a, template_text);
}

/// `template` with the weight-only header in place of its marker.
pub fn sourceOf(a: std.mem.Allocator, template: []const u8) ![]u8 {
    const marker = "// TF_WEIGHT_ONLY_HEADER";
    if (std.mem.count(u8, template, marker) != 1) return error.Qwen4MoeSourceMarker;
    return std.mem.replaceOwned(u8, a, template, marker, @embedFile("../../../kernels/metal/core/weight_only.h"));
}

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const Buf = struct { buffer: metal.Buffer, offset: usize = 0 };

        const group_header_bytes: usize = 16;
        const group_task_bytes: usize = 32;
        const group_buf_bytes: usize = group_header_bytes + @as(usize, @intCast(max_group_slots)) * group_task_bytes;

        reference: metal.Pipeline,
        fast: metal.Pipeline,
        group_slots: metal.Pipeline,
        grouped: metal.Pipeline,
        /// The grouping's task list; one grouped projection at a time in queue order.
        group_buf: metal.Buffer,

        pub fn load(a: std.mem.Allocator, device: metal.Device) !Self {
            const text = try source(a);
            defer a.free(text);
            return loadText(device, text);
        }

        /// The kernels compiled from `text` (a test's planted control compiles an edited source).
        pub fn loadText(device: metal.Device, text: []const u8) !Self {
            const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const reference = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts", false);
            errdefer reference.deinit();
            const fast = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_fast", false);
            errdefer fast.deinit();
            const group_slots = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_group_slots", false);
            errdefer group_slots.deinit();
            const grouped = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_grouped", false);
            errdefer grouped.deinit();
            if (reference.maxThreads() < 128 or reference.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (fast.maxThreads() < 128 or fast.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (group_slots.maxThreads() < 256 or grouped.maxThreads() < 128 or grouped.simdWidth() != 32) return error.Qwen4MoeThreads;
            const group_buf = try device.buffer(group_buf_bytes, metal.ResourceOptions.private);
            return .{ .reference = reference, .fast = fast, .group_slots = group_slots, .grouped = grouped, .group_buf = group_buf };
        }

        pub fn deinit(self: *Self) void {
            self.group_buf.deinit();
            self.grouped.deinit();
            self.group_slots.deinit();
            self.fast.deinit();
            self.reference.deinit();
            self.* = undefined;
        }

        /// The indexed experts by `form(args)`.
        pub fn encode(self: *const Self, e: metal.ComputeEncoder, x: Buf, w: Buf, s: Buf, global_scales: Buf, ids: Buf, slot_map: Buf, out: Buf, args: Args) !void {
            return self.encodeForm(e, form(args), x, w, s, global_scales, ids, slot_map, out, args);
        }

        /// The indexed experts by the kernel `which` names; a form refuses arguments it cannot take.
        pub fn encodeForm(self: *const Self, e: metal.ComputeEncoder, which: Form, x: Buf, w: Buf, s: Buf, global_scales: Buf, ids: Buf, slot_map: Buf, out: Buf, args: Args) !void {
            if (args.slots <= 0 or args.n <= 0 or args.k <= 0 or args.group <= 0 or args.repeat <= 0) return error.InvalidQwen4MoeArgs;
            if (@rem(args.k, 16) != 0) return error.InvalidQwen4MoeArgs;
            if (which != .reference and (args.group != 64 or @rem(args.k, 64) != 0)) return error.InvalidQwen4MoeArgs;
            if (which == .grouped and args.slots > max_group_slots) return error.InvalidQwen4MoeArgs;
            if (which == .grouped) {
                e.setPipeline(self.group_slots);
                e.setBuffer(ids.buffer, ids.offset, 0);
                e.setBuffer(slot_map.buffer, slot_map.offset, 1);
                e.setBuffer(self.group_buf, 0, 2);
                e.setBuffer(self.group_buf, group_header_bytes, 3);
                e.setBytes(std.mem.asBytes(&args), 4);
                e.dispatchGroups(metal.Size.of(1, 1, 1), metal.Size.of(256, 1, 1));
                e.barrier();
            }
            e.setPipeline(switch (which) {
                .reference => self.reference,
                .fast => self.fast,
                .grouped => self.grouped,
            });
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w.buffer, w.offset, 1);
            e.setBuffer(s.buffer, s.offset, 2);
            e.setBuffer(global_scales.buffer, global_scales.offset, 3);
            if (which == .grouped) {
                e.setBuffer(self.group_buf, 0, 4);
                e.setBuffer(self.group_buf, group_header_bytes, 5);
            } else {
                e.setBuffer(ids.buffer, ids.offset, 4);
                e.setBuffer(slot_map.buffer, slot_map.offset, 5);
            }
            e.setBuffer(out.buffer, out.offset, 6);
            e.setBytes(std.mem.asBytes(&args), 7);
            const per: i32 = if (which == .reference) 4 else 16;
            const groups: usize = @intCast(@divTrunc(args.n + per - 1, per));
            e.dispatchGroups(metal.Size.of(groups, @intCast(args.slots), 1), metal.Size.of(128, 1, 1));
        }
    };
}

test "Qwen4 NVFP4 experts: the constants' layout is the Metal struct's" {
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(Args));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(Args, "w_stride_bytes"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(Args, "s_stride_bytes"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(Args, "global_scale"));
}

test "Qwen4 NVFP4 experts: the form follows the group, K and the slot count" {
    const base: Args = .{ .slots = 8, .n = 512, .k = 2048, .group = 64, .repeat = 8, .use_map = 1, .use_gs_buf = 1, .w_stride_bytes = 0, .s_stride_bytes = 0 };
    try std.testing.expectEqual(Form.fast, form(base));
    var a = base;
    a.slots = 11;
    try std.testing.expectEqual(Form.grouped, form(a));
    a.slots = max_group_slots + 1;
    try std.testing.expectEqual(Form.fast, form(a));
    a = base;
    a.k = 2064;
    try std.testing.expectEqual(Form.reference, form(a));
    a = base;
    a.group = 32;
    try std.testing.expectEqual(Form.reference, form(a));
}
