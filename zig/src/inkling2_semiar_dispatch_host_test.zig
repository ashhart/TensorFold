//! Recording proof of the Semi-AR launch bindings: the buffers, arguments and grids each shader's parameters call for.
const std = @import("std");
const mtl = @import("metal");
const t = std.testing;
const c = @import("families/inkling2/semiar_config.zig");
const abi = @import("families/inkling2/metal/semiar_abi.zig");
const k = @import("families/inkling2/metal/semiar_kernels.zig");
const sources = @import("inkling2_metal");

const Ref = k.Ref;

/// One launch as the encoder was told: each slot's kind, buffer and offset, and the dispatch that ended it.
const State = struct {
    const Kind = enum { empty, buffer, argument };
    const unset = std.math.maxInt(usize);

    slots: [16]Kind = @splat(.empty),
    buffers: [16]usize = @splat(unset),
    offsets: [16]usize = @splat(unset),
    arguments: [16][96]u8 = @splat(@splat(0)),
    lengths: [16]usize = @splat(0),
    pipeline: usize = 0,
    grid: mtl.Size = mtl.Size.of(0, 0, 0),
    threads: mtl.Size = mtl.Size.of(0, 0, 0),

    /// The slots the launch bound: every one from zero up to the last, and none left empty among them.
    fn used(s: *const State) usize {
        var last: usize = 0;
        for (s.slots, 0..) |kind, i| {
            if (kind != .empty) last = i + 1;
        }
        for (s.slots[0..last]) |kind| std.debug.assert(kind != .empty);
        return last;
    }

    fn expectBuffer(s: *const State, index: usize, expected: Ref) !void {
        try t.expectEqual(Kind.buffer, s.slots[index]);
        try t.expectEqual(@intFromPtr(expected.buf.id), s.buffers[index]);
        try t.expectEqual(expected.off, s.offsets[index]);
    }

    /// Field by field: the padding an extern struct carries is undefined on either side.
    fn expectArgument(s: *const State, index: usize, expected: anytype) !void {
        const T = @TypeOf(expected);
        try t.expectEqual(Kind.argument, s.slots[index]);
        try t.expectEqual(@sizeOf(T), s.lengths[index]);
        var got: T = undefined;
        @memcpy(std.mem.asBytes(&got), s.arguments[index][0..@sizeOf(T)]);
        inline for (@typeInfo(T).@"struct".field_names) |name| try t.expectEqual(@field(expected, name), @field(got, name));
    }
};

/// The encoder the bindings write to; a barrier keeps the state before it for the top-16 step's merge.
const Recorder = struct {
    now: State = .{},
    before: State = .{},
    barriers: usize = 0,

    pub fn setPipeline(r: *Recorder, pipeline: mtl.Pipeline) void {
        r.now.pipeline = @intFromPtr(pipeline.id);
    }
    pub fn setBuffer(r: *Recorder, buffer: mtl.Buffer, offset: usize, index: usize) void {
        r.now.slots[index] = .buffer;
        r.now.buffers[index] = @intFromPtr(buffer.id);
        r.now.offsets[index] = offset;
    }
    pub fn setValue(r: *Recorder, value: anytype, index: usize) void {
        const bytes = std.mem.asBytes(&value);
        @memcpy(r.now.arguments[index][0..bytes.len], bytes);
        r.now.lengths[index] = bytes.len;
        r.now.slots[index] = .argument;
    }
    pub fn dispatchGroups(r: *Recorder, grid: mtl.Size, threads: mtl.Size) void {
        r.now.grid = grid;
        r.now.threads = threads;
    }
    pub fn reset(r: *Recorder) void {
        r.* = .{};
    }
    pub fn barrier(r: *Recorder) void {
        r.before = r.now;
        r.barriers += 1;
    }
};

/// The buffers one kernel declares: their count, after checking their indices are every one from zero in order.
fn declared(text: []const u8, symbol: []const u8) !usize {
    const head = try std.fmt.allocPrint(t.allocator, " void {s}(", .{symbol});
    defer t.allocator.free(head);
    const open = (std.mem.indexOf(u8, text, head) orelse return error.DeclarationMissing) + head.len;
    const close = std.mem.indexOfPos(u8, text, open, ") {") orelse return error.DeclarationMissing;
    var rest = text[open..close];
    var count: usize = 0;
    while (std.mem.indexOf(u8, rest, "[[buffer(")) |at| {
        rest = rest[at + "[[buffer(".len ..];
        const end = std.mem.indexOfScalar(u8, rest, ')') orelse return error.DeclarationMissing;
        const index = try std.fmt.parseInt(usize, rest[0..end], 10);
        if (index != count) return error.SparseIndices;
        count += 1;
    }
    return count;
}

fn handle(id: usize, off: usize) Ref {
    return .{ .buf = .{ .id = @ptrFromInt(id) }, .off = off };
}

fn expectLaunch(s: *const State, pipeline: usize, text: []const u8, symbol: []const u8, threads: u32, w: usize, h: usize, d: usize) !void {
    try t.expectEqual(pipeline, s.pipeline);
    try t.expectEqual(try declared(text, symbol), s.used());
    try t.expectEqual(mtl.Size.of(w, h, d), s.grid);
    try t.expectEqual(mtl.Size.of(threads, 1, 1), s.threads);
}

const r0 = handle(0x1000, 0);
const r1 = handle(0x2000, 8);
const r2 = handle(0x3000, 16);
const r3 = handle(0x4000, 24);
const r4 = handle(0x5000, 32);
const r5 = handle(0x6000, 40);
const r6 = handle(0x7000, 48);
const r7 = handle(0x8000, 56);
const r8 = handle(0x9000, 64);

fn pipelineOf(op: k.Op) usize {
    return 0x10000 * (@as(usize, @backingInt(op)) + 1);
}

test "Semi-AR walk bindings bind what their shaders declare and reserve each kernel's threads" {
    const shader = sources.inkling2_semiar;
    var pipes: k.Pipelines = undefined;
    for (&pipes.array, 0..) |*pipeline, i| pipeline.* = .{ .id = @ptrFromInt(0x10000 * (i + 1)) };
    var rec: Recorder = .{};

    rec.reset();
    k.tokInject(*Recorder, &pipes, &rec, 3, r0, r1, r2, r3, r4, r5, true);
    try expectLaunch(&rec.now, pipelineOf(.tok_inject), shader, "tf_ink2_semiar_tok_inject", 256, 48, 1, 1);
    try rec.now.expectBuffer(0, r0);
    try rec.now.expectBuffer(5, r5);
    try rec.now.expectArgument(6, abi.Args{ .skip_slot0 = 1 });

    rec.reset();
    k.convCarry(*Recorder, &pipes, &rec, 2, r0, r1, r2, r3, r4, abi.carryArgs(3, 1, 2, c.max_blocks, 256_000));
    try expectLaunch(&rec.now, pipelineOf(.conv_carry), shader, "tf_ink2_semiar_conv_carry", 256, 32, 1, 1);
    try rec.now.expectBuffer(4, r4);
    try rec.now.expectArgument(5, abi.carryArgs(3, 1, 2, c.max_blocks, 256_000));

    rec.reset();
    k.normSlice(*Recorder, &pipes, &rec, 2, r0, r1, r2, 16, 8, 8);
    try expectLaunch(&rec.now, pipelineOf(.norm_slice), shader, "tf_ink2_semiar_norm_slice", 256, 16, 1, 1);
    try rec.now.expectBuffer(2, r2);
    try rec.now.expectArgument(3, abi.Args{ .src_stride = 16, .src_off = 8, .dst_rows = 8 });

    rec.reset();
    k.select(*Recorder, &pipes, &rec, 2, r0, r1, r2, r3, r4, r5, r6, abi.selectorArgs(1, true, false));
    try expectLaunch(&rec.now, pipelineOf(.select), shader, "tf_ink2_semiar_select", 256, 2, 1, 1);
    try rec.now.expectBuffer(6, r6);
    try rec.now.expectArgument(7, abi.selectorArgs(1, true, false));

    rec.reset();
    k.land(*Recorder, &pipes, &rec, 2, r0, r1, r2, true);
    try expectLaunch(&rec.now, pipelineOf(.land), shader, "tf_ink2_semiar_land", 32, 2, 1, 1);
    try rec.now.expectBuffer(2, r2);
    try rec.now.expectArgument(3, abi.Args{ .add = 1 });
}

test "Semi-AR dense bindings bind what their shaders declare and pick the sixteen-row projection" {
    const shader = sources.inkling2_semiar;
    var pipes: k.Pipelines = undefined;
    for (&pipes.array, 0..) |*pipeline, i| pipeline.* = .{ .id = @ptrFromInt(0x10000 * (i + 1)) };
    var rec: Recorder = .{};

    rec.reset();
    k.embed(*Recorder, &pipes, &rec, 8, r0, r1, r2, r3, 1e-5);
    try expectLaunch(&rec.now, pipelineOf(.embed), shader, "tf_ink2_semiar_embed", 256, 8, 1, 1);
    try rec.now.expectBuffer(3, r3);
    try rec.now.expectArgument(4, k.NormArgs{ .width = c.hidden, .eps = 1e-5 });

    rec.reset();
    k.norm(*Recorder, &pipes, &rec, 16, r0, r1, r2);
    try expectLaunch(&rec.now, pipelineOf(.norm), shader, "tf_ink2_semiar_norm", 256, 16, 1, 1);
    try rec.now.expectArgument(3, k.NormArgs{ .width = c.hidden, .eps = @floatCast(c.eps) });

    rec.reset();
    k.conv(*Recorder, &pipes, &rec, 16, r0, r1, r2, r3, 1, true);
    try expectLaunch(&rec.now, pipelineOf(.conv), shader, "tf_ink2_semiar_conv", 256, 16, 1, 1);
    try rec.now.expectBuffer(3, r3);
    try rec.now.expectArgument(4, abi.Args{ .which = 1, .add = 1 });

    rec.reset();
    k.gemm(*Recorder, &pipes, &rec, 64, 2304, 9216, r0, r1, r2);
    try expectLaunch(&rec.now, pipelineOf(.gemm), shader, "tf_ink2_semiar_gemm", 256, 288, 8, 1);
    try rec.now.expectBuffer(1, r1);
    try rec.now.expectArgument(3, k.GemmArgs{ .rows = 64, .cols = 2304, .depth = 9216 });

    rec.reset();
    k.gemm(*Recorder, &pipes, &rec, 16, 4096, 2304, r0, r1, r2);
    try expectLaunch(&rec.now, pipelineOf(.gemm_m16), shader, "tf_ink2_semiar_gemm_m16", 256, 512, 1, 1);
    try rec.now.expectArgument(3, k.GemmArgs{ .rows = 16, .cols = 4096, .depth = 2304 });

    rec.reset();
    k.gemmF32(*Recorder, &pipes, &rec, 8, 256, 2304, r0, r1, r2);
    try expectLaunch(&rec.now, pipelineOf(.gemm_f32), shader, "tf_ink2_semiar_gemm_f32", 256, 32, 1, 1);

    rec.reset();
    k.swiglu(*Recorder, &pipes, &rec, 16, 6912, r0, r1, r2);
    try expectLaunch(&rec.now, pipelineOf(.swiglu), shader, "tf_ink2_semiar_swiglu", 256, 16, 7, 1);
    try rec.now.expectArgument(3, k.ActArgs{ .cols = 6912 });
}

test "Semi-AR attention bindings bind what their shaders declare, with the carry only for the later passes" {
    const shader = sources.inkling2_semiar;
    var pipes: k.Pipelines = undefined;
    for (&pipes.array, 0..) |*pipeline, i| pipeline.* = .{ .id = @ptrFromInt(0x10000 * (i + 1)) };
    var rec: Recorder = .{};

    rec.reset();
    k.blockQkv(*Recorder, &pipes, &rec, 16, r0, r1, r2, r3, r4, r5, r6, r7, r8);
    try expectLaunch(&rec.now, pipelineOf(.block_qkv), shader, "tf_ink2_semiar_block_qkv", 64, 16, 40, 1);
    try rec.now.expectBuffer(8, r8);
    try rec.now.expectArgument(9, k.RopeArgs{ .eps = @floatCast(c.eps), .log_theta = k.log_theta() });

    rec.reset();
    k.ctxKv(*Recorder, &pipes, &rec, 256, 4096, 2, r0, r1, r2, r3);
    try expectLaunch(&rec.now, pipelineOf(.ctx_kv), shader, "tf_ink2_semiar_ctx_kv", 64, 256, 8, 1);
    try rec.now.expectBuffer(3, r3);
    try rec.now.expectArgument(4, k.CtxArgs{ .eps = @floatCast(c.eps), .log_theta = k.log_theta(), .first = 4096, .layer = 2 });

    const first = k.AttnArgs.forPass(0, 4096, 100, 4, false);
    rec.reset();
    k.attnPart(*Recorder, &pipes, &rec, r0, r1, r2, r3, r4, r5, r6, first);
    try expectLaunch(&rec.now, pipelineOf(.attn_part), shader, "tf_ink2_semiar_attn_part", 256, 1, 8, 16);
    try rec.now.expectBuffer(3, r3);
    try rec.now.expectBuffer(6, r6);
    try rec.now.expectArgument(7, first);

    const third = k.AttnArgs.forPass(2, 4096, 100, 4, false);
    rec.reset();
    k.attnBlock(*Recorder, &pipes, &rec, r0, r1, r2, r3, r4, r5, r6, r7, third);
    try expectLaunch(&rec.now, pipelineOf(.attn_block), shader, "tf_ink2_semiar_attn_block", 512, 1, 8, 16);
    try rec.now.expectBuffer(4, r4);
    try rec.now.expectBuffer(7, r7);
    try rec.now.expectArgument(8, third);

    rec.reset();
    k.attnMerge(*Recorder, &pipes, &rec, 16, r0, r1, r2, r3);
    try expectLaunch(&rec.now, pipelineOf(.attn_merge), shader, "tf_ink2_semiar_attn_merge", 128, 16, 32, 1);
    try rec.now.expectBuffer(3, r3);

    rec.reset();
    k.top16(*Recorder, &pipes, &rec, 8, 65_536, r0, r1, r2, r3, true, r4);
    try t.expectEqual(@as(usize, 1), rec.barriers);
    try expectLaunch(&rec.before, pipelineOf(.top16_part), shader, "tf_ink2_semiar_top16_part", 256, 8, 32, 1);
    try rec.before.expectBuffer(0, r0);
    try rec.before.expectArgument(3, k.TopArgs{ .cols = 65_536 });
    try expectLaunch(&rec.now, pipelineOf(.top16_merge), shader, "tf_ink2_semiar_top16_merge", 256, 8, 1, 1);
    try rec.now.expectBuffer(2, r3);
    try rec.now.expectBuffer(3, r4);
    try rec.now.expectArgument(4, k.MergeArgs{ .chunks = 32, .hot = 1 });
}
