//! Metal indexed NVFP4 expert kernel (with optional FSR pool-slot indirection) + CUDA-exact Qwen4 route/combine.
const std = @import("std");
const sys = @import("sys");

pub const ExpertsArgs = extern struct {
    slots: i32,
    n: i32,
    k: i32,
    group: i32,
    repeat: i32,
    use_map: i32,
    use_gs_buf: i32,
    /// An unmapped slot's output is left as it is instead of zeroed (not for the grouped kernel).
    keep: i32 = 0,
    w_stride_bytes: u64,
    s_stride_bytes: u64,
    global_scale: f32 = 1.0,
    /// qwen4_nvfp4_experts_serial: threads a column (set by the encoder).
    parts: i32 = 0,
};

/// Which kernel computes the indexed experts; `serial`: its threads a column (1, 2 or 4).
pub const Form = union(enum) { reference, fast, serial: i32, fast32, serial32 };

/// The form for a projection of `n` columns of `k`, `fast` saying whether the fast kernels take it.
pub fn form(n: i32, k: i32, fast: bool) Form {
    if (!fast) return .reference;
    const narrow = @import("metal_tg32.zig").bits() & 2 != 0;
    const parts = serialParts(n, k);
    if (parts == 1 and narrow) return .serial32;
    if (parts != 0) return .{ .serial = parts };
    return if (narrow and @rem(n, 4) == 0) .fast32 else .fast;
}

/// TF_QWEN4_MOE_SERIAL bits (default 0): 1 the down (n >= 1024), 2 gate and up: qwen4_nvfp4_experts_serial.
pub fn serialParts(n: i32, k: i32) i32 {
    if (k > 2048 or @rem(k, 64) != 0) return 0;
    const bits = (sys.environment.read(u32, "TF_QWEN4_MOE_SERIAL", 0) catch 0);
    if (n >= 1024) return @intFromBool(bits & 1 != 0);
    if (bits & 2 == 0) return 0;
    const t = (sys.environment.read(i32, "TF_QWEN4_MOE_SERIAL_T", 4) catch 4);
    return if (t == 1 or t == 2) t else 4;
}

pub const RouteArgs = extern struct {
    experts: i32,
    topk: i32,
    ld: i32,
    has_shared_gate: i32,
};

pub const CombineArgs = extern struct {
    hidden: i32,
    topk: i32,
    shared_in_out: i32,
    pad: i32 = 0,
};

pub const CombineWbArgs = extern struct {
    hidden: i32,
    topk: i32,
    streams: i32,
    round_mid: i32,
};

pub const ExpertTile = extern struct {
    eid: u32,
    count: u32,
    row: [32]u32,
    out_idx: [32]u32,
};



pub const unmapped_slot: u32 = 0xffff_ffff;

pub fn source(a: std.mem.Allocator) ![]u8 {
    return sourceOf(a, false);
}

/// `q2`: the text with TF_QWEN4_Q2 defined.
pub fn sourceOf(a: std.mem.Allocator, q2: bool) ![]u8 {
    const header = @embedFile("../../../kernels/metal/core/weight_only.h");
    const template = @embedFile("../../../kernels/metal/qwen4/moe_nvfp4.metal");
    const marker = "// TF_WEIGHT_ONLY_HEADER";
    if (std.mem.count(u8, template, marker) != 1) return error.Qwen4MoeSourceMarker;
    const body = try std.mem.replaceOwned(u8, a, template, marker, header);
    defer a.free(body);
    return std.mem.concat(a, u8, &.{ if (q2) "#define TF_QWEN4_Q2 1\n" else "", body, @embedFile("../../../kernels/metal/qwen4/moe_nvfp4_tg32.metal"), @embedFile("../../../kernels/metal/qwen4/moe_q2_wide.metal") });
}

/// TF_QWEN4_Q2_WIDE (default 0; bits).
pub fn q2Wide() u32 {
    const S = struct {
        var v: ?u32 = null;
    };
    if (S.v == null) S.v = (sys.environment.read(u32, "TF_QWEN4_Q2_WIDE", 0) catch 0);
    return S.v.?;
}

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const Buf = struct { buffer: metal.Buffer, offset: usize = 0 };

        const max_group_slots: i32 = 512;
        const group_header_bytes: usize = 16;
        const group_task_bytes: usize = 32;
        const group_buf_bytes: usize = group_header_bytes + @as(usize, @intCast(max_group_slots)) * group_task_bytes;

        device: metal.Device,
        experts: metal.Pipeline,
        experts_fast: metal.Pipeline,
        experts_serial: metal.Pipeline,
        experts_tg32: metal.Pipeline,
        experts_serial_tg32: metal.Pipeline,
        group_slots: metal.Pipeline,
        experts_grouped: metal.Pipeline,
        group_buf: metal.Buffer,
        route: metal.Pipeline,
        combine: metal.Pipeline,
        /// TF_QWEN4_EXPERT_Q2: the fast forms over 2-bit codes (`loadQ2`); the reference form has none.
        q2: ?Q2 = null,

        pub const Q2 = struct {
            fast: metal.Pipeline,
            serial: metal.Pipeline,
            tg32: metal.Pipeline,
            serial_tg32: metal.Pipeline,
            grouped: metal.Pipeline,
            wide: metal.Pipeline,

            fn deinit(q: *Q2) void {
                q.wide.deinit();
                q.grouped.deinit();
                q.serial_tg32.deinit();
                q.tg32.deinit();
                q.serial.deinit();
                q.fast.deinit();
            }
        };

        pub fn load(a: std.mem.Allocator, device: metal.Device) !Self {
            const text = try source(a);
            defer a.free(text);
            const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const experts = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts", false);
            errdefer experts.deinit();
            const experts_fast = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_fast", false);
            errdefer experts_fast.deinit();
            const experts_serial = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_serial", false);
            errdefer experts_serial.deinit();
            const experts_tg32 = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_tg32", false);
            errdefer experts_tg32.deinit();
            const experts_serial_tg32 = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_serial_tg32", false);
            errdefer experts_serial_tg32.deinit();
            const group_slots = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_group_slots", false);
            errdefer group_slots.deinit();
            const experts_grouped = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_grouped", false);
            errdefer experts_grouped.deinit();
            const group_buf = try device.buffer(group_buf_bytes, metal.ResourceOptions.private);
            errdefer group_buf.deinit();
            const route = try metal.Pipeline.init(device, lib, "qwen4_route", false);
            errdefer route.deinit();
            const combine = try metal.Pipeline.init(device, lib, "qwen4_combine", false);
            errdefer combine.deinit();
            if (experts.maxThreads() < 128 or experts.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (experts_fast.maxThreads() < 128 or experts_fast.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (experts_serial.maxThreads() < 128) return error.Qwen4MoeThreads;
            if (experts_tg32.maxThreads() < 32 or experts_tg32.simdWidth() != 32 or experts_serial_tg32.maxThreads() < 32) return error.Qwen4MoeThreads;
            if (group_slots.maxThreads() < 256 or experts_grouped.maxThreads() < 128 or experts_grouped.simdWidth() != 32) return error.Qwen4MoeThreads;
            return .{
                .device = device,
                .experts = experts,
                .experts_fast = experts_fast,
                .experts_serial = experts_serial,
                .experts_tg32 = experts_tg32,
                .experts_serial_tg32 = experts_serial_tg32,
                .group_slots = group_slots,
                .experts_grouped = experts_grouped,
                .group_buf = group_buf,
                .route = route,
                .combine = combine,
            };
        }

        /// The 2-bit forms (TF_QWEN4_EXPERT_Q2), compiled from `sourceOf(q2)`.
        pub fn loadQ2(self: *Self, a: std.mem.Allocator) !void {
            if (self.q2 != null) return;
            const text = try sourceOf(a, true);
            defer a.free(text);
            const lib = try metal.Library.fromSource(self.device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const fast = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_fast", false);
            errdefer fast.deinit();
            const serial = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_serial", false);
            errdefer serial.deinit();
            const tg32 = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_tg32", false);
            errdefer tg32.deinit();
            const serial_tg32 = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_serial_tg32", false);
            errdefer serial_tg32.deinit();
            const grouped = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_grouped", false);
            errdefer grouped.deinit();
            const wide = try metal.Pipeline.init(self.device, lib, "qwen4_q2_experts_wide", false);
            errdefer wide.deinit();
            if (fast.maxThreads() < 128 or fast.simdWidth() != 32 or serial.maxThreads() < 128) return error.Qwen4MoeThreads;
            if (tg32.maxThreads() < 32 or tg32.simdWidth() != 32 or serial_tg32.maxThreads() < 32) return error.Qwen4MoeThreads;
            if (grouped.maxThreads() < 128 or grouped.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (wide.maxThreads() < 128 or wide.simdWidth() != 32) return error.Qwen4MoeThreads;
            self.q2 = .{ .fast = fast, .serial = serial, .tg32 = tg32, .serial_tg32 = serial_tg32, .grouped = grouped, .wide = wide };
        }

        pub fn deinit(self: *Self) void {
            if (self.q2) |*q| q.deinit();
            self.combine.deinit();
            self.route.deinit();
            self.group_buf.deinit();
            self.experts_grouped.deinit();
            self.group_slots.deinit();
            self.experts_fast.deinit();
            self.experts_serial_tg32.deinit();
            self.experts_tg32.deinit();
            self.experts_serial.deinit();
            self.experts.deinit();
            self.* = undefined;
        }




        /// Indexed NVFP4 expert projection.
        pub fn encodeExperts(self: *const Self, e: metal.ComputeEncoder, x: Buf, w: Buf, s: Buf, global_scales: Buf, ids: Buf, slot_map: Buf, out: Buf, args: ExpertsArgs) !void {
            return self.encodeExpertsOf(e, x, w, s, global_scales, ids, slot_map, out, args, true, false);
        }
        /// The same; `may_group` false keeps over 10 slots off the grouped kernel; `q2` (2-bit codes) needs fast forms.
        pub fn encodeExpertsOf(
            self: *const Self,
            e: metal.ComputeEncoder,
            x: Buf,
            w: Buf,
            s: Buf,
            global_scales: Buf,
            ids: Buf,
            slot_map: Buf,
            out: Buf,
            args: ExpertsArgs,
            may_group: bool,
            q2: bool,
        ) !void {
            if (args.slots <= 0 or args.n <= 0 or args.k <= 0 or args.group <= 0 or args.repeat <= 0) return error.InvalidQwen4MoeArgs;
            if (@rem(args.k, 16) != 0) return error.InvalidQwen4MoeArgs;
            const use_fast = args.group == 64 and @rem(args.k, 64) == 0 and (sys.environment.read(bool, "TF_QWEN4_MOE_FAST", true) catch true);
            const use_grouped = may_group and use_fast and args.keep == 0 and args.slots > 10 and args.slots <= max_group_slots and (sys.environment.read(bool, "TF_QWEN4_MOE_GROUPED", true) catch true);
            const two: ?*const Q2 = if (!q2) null else if (self.q2) |*k| k else return error.Qwen4ExpertQ2Kernels;
            if (two != null and !use_fast) return error.Qwen4ExpertQ2NeedsFastForms;
            if (use_grouped) {
                e.setPipeline(self.group_slots);
                e.setBuffer(ids.buffer, ids.offset, 0);
                e.setBuffer(slot_map.buffer, slot_map.offset, 1);
                e.setBuffer(self.group_buf, 0, 2);
                e.setBuffer(self.group_buf, group_header_bytes, 3);
                e.setBytes(std.mem.asBytes(&args), 4);
                e.dispatchGroups(metal.Size.of(1, 1, 1), metal.Size.of(256, 1, 1));
                e.barrier();

                e.setPipeline(if (two) |k| k.grouped else self.experts_grouped);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(w.buffer, w.offset, 1);
                e.setBuffer(s.buffer, s.offset, 2);
                e.setBuffer(global_scales.buffer, global_scales.offset, 3);
                e.setBuffer(self.group_buf, 0, 4);
                e.setBuffer(self.group_buf, group_header_bytes, 5);
                e.setBuffer(out.buffer, out.offset, 6);
                e.setBytes(std.mem.asBytes(&args), 7);
                const gx: usize = @intCast(@divTrunc(args.n + 15, 16));
                const gy: usize = @intCast(args.slots);
                e.dispatchGroups(metal.Size.of(gx, gy, 1), metal.Size.of(128, 1, 1));
                return;
            }
            if (two != null and q2Wide() & 1 != 0 and wideFits(args, x, w, s)) return self.encodeWide(e, x, .{ .w = w, .s = s, .gs = global_scales, .out = out }, null, ids, slot_map, args);
            self.encodeFormOf(e, form(args.n, args.k, use_fast), x, w, s, global_scales, ids, slot_map, out, args, two);
        }

        /// One projection's buffers for `encodeWide`.
        pub const Projection = struct { w: Buf, s: Buf, gs: Buf, out: Buf };
        /// Whether qwen4_q2_experts_wide takes these arguments.
        pub fn wideFits(args: ExpertsArgs, x: Buf, w: Buf, s: Buf) bool {
            if (@rem(args.n, 16) != 0 or @rem(args.k, 512) != 0 or args.k > 2048 or args.group != 64) return false;
            return w.offset % 16 == 0 and args.w_stride_bytes % 16 == 0 and s.offset % 4 == 0 and args.s_stride_bytes % 4 == 0 and x.offset % 2 == 0;
        }
        /// qwen4_q2_experts_wide (TF_QWEN4_Q2_WIDE).
        pub fn encodeWide(self: *const Self, e: metal.ComputeEncoder, x: Buf, a: Projection, b: ?Projection, ids: Buf, slot_map: Buf, args: ExpertsArgs) void {
            const second = b orelse a;
            e.setPipeline(self.q2.?.wide);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(a.w.buffer, a.w.offset, 1);
            e.setBuffer(a.s.buffer, a.s.offset, 2);
            e.setBuffer(a.gs.buffer, a.gs.offset, 3);
            e.setBuffer(ids.buffer, ids.offset, 4);
            e.setBuffer(slot_map.buffer, slot_map.offset, 5);
            e.setBuffer(a.out.buffer, a.out.offset, 6);
            e.setBytes(std.mem.asBytes(&args), 7);
            e.setBuffer(second.w.buffer, second.w.offset, 8);
            e.setBuffer(second.s.buffer, second.s.offset, 9);
            e.setBuffer(second.gs.buffer, second.gs.offset, 10);
            e.setBuffer(second.out.buffer, second.out.offset, 11);
            e.dispatchGroups(metal.Size.of(@intCast(@divTrunc(args.n, 16)), @intCast(args.slots), if (b != null) 2 else 1), metal.Size.of(128, 1, 1));
        }

        /// One dispatch of the indexed experts by the kernel `which` names (the caller has checked the arguments).
        pub fn encodeForm(self: *const Self, e: metal.ComputeEncoder, which: Form, x: Buf, w: Buf, s: Buf, global_scales: Buf, ids: Buf, slot_map: Buf, out: Buf, base: ExpertsArgs) void {
            self.encodeFormOf(e, which, x, w, s, global_scales, ids, slot_map, out, base, null);
        }

        /// The same by the 2-bit kernels `two` when given (`which` not the reference form).
        pub fn encodeFormOf(self: *const Self, e: metal.ComputeEncoder, which: Form, x: Buf, w: Buf, s: Buf, global_scales: Buf, ids: Buf, slot_map: Buf, out: Buf, base: ExpertsArgs, two: ?*const Q2) void {
            var args = base;
            if (which == .serial) args.parts = which.serial;
            e.setPipeline(if (two) |k| switch (which) {
                .reference => unreachable,
                .fast => k.fast,
                .serial => k.serial,
                .fast32 => k.tg32,
                .serial32 => k.serial_tg32,
            } else switch (which) {
                .reference => self.experts,
                .fast => self.experts_fast,
                .serial => self.experts_serial,
                .fast32 => self.experts_tg32,
                .serial32 => self.experts_serial_tg32,
            });
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w.buffer, w.offset, 1);
            e.setBuffer(s.buffer, s.offset, 2);
            e.setBuffer(global_scales.buffer, global_scales.offset, 3);
            e.setBuffer(ids.buffer, ids.offset, 4);
            e.setBuffer(slot_map.buffer, slot_map.offset, 5);
            e.setBuffer(out.buffer, out.offset, 6);
            e.setBytes(std.mem.asBytes(&args), 7);
            const per: i32 = switch (which) {
                .reference, .fast32 => 4,
                .fast => 16,
                .serial, .serial32 => 32,
            };
            const threads: usize = switch (which) {
                .reference, .fast => 128,
                .serial => |parts| @intCast(32 * parts),
                .fast32, .serial32 => 32,
            };
            e.dispatchGroups(metal.Size.of(@intCast(@divTrunc(args.n + per - 1, per)), @intCast(args.slots), 1), metal.Size.of(threads, 1, 1));
        }

        /// CUDA route_rows.cu exact parity: fp32 logits [rows, ld], top-k softmax only, single bf16 round.
        pub fn encodeRoute(
            self: *const Self,
            e: metal.ComputeEncoder,
            logits: Buf,
            pick: Buf,
            weight: Buf,
            rows: usize,
            args: RouteArgs,
        ) !void {
            if (rows == 0 or args.experts <= 0 or args.experts > 1024 or args.topk <= 0 or args.topk > 16) return error.InvalidQwen4MoeArgs;
            e.setPipeline(self.route);
            e.setBuffer(logits.buffer, logits.offset, 0);
            e.setBuffer(pick.buffer, pick.offset, 1);
            e.setBuffer(weight.buffer, weight.offset, 2);
            e.setBytes(std.mem.asBytes(&args), 3);
            const tg: usize = @max(@as(usize, 32), (@as(usize, @intCast(args.experts)) + 31) / 32 * 32);
            e.dispatchGroups(metal.Size.of(rows, 1, 1), metal.Size.of(tg, 1, 1));
        }

        /// CUDA flashnext_hc.cu exact parity: fp32 FMA chain 0..topk ascending, shared last, single bf16 round.
        pub fn encodeCombine(
            self: *const Self,
            e: metal.ComputeEncoder,
            y: Buf,
            weight: Buf,
            out: Buf,
            rows: usize,
            args: CombineArgs,
        ) !void {
            if (rows == 0 or args.hidden <= 0 or args.topk <= 0) return error.InvalidQwen4MoeArgs;
            e.setPipeline(self.combine);
            e.setBuffer(y.buffer, y.offset, 0);
            e.setBuffer(weight.buffer, weight.offset, 1);
            e.setBuffer(out.buffer, out.offset, 2);
            e.setBytes(std.mem.asBytes(&args), 3);
            const hidden: usize = @intCast(args.hidden);
            e.dispatchThreads(metal.Size.of(hidden, rows, 1), metal.Size.of(@min(hidden, 256), 1, 1));
        }

    };
}
