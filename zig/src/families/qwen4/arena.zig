//! Inference scratch stays stable during work; only the drained idle owner may release its allocation.
const std = @import("std");
/// Head rows are selected before allocating logits; all keeps verification and prompt-logprob callers unchanged.
pub const HeadRows = union(enum) {
    all,
    last,
    none,
    window: Range,
    pub const Range = struct { start: usize, count: usize };
    pub fn range(selection: HeadRows, rows: usize) !Range {
        if (rows == 0) return error.Qwen4HeadRows;
        if (selection == .none) return .{ .start = 0, .count = 0 };
        const r: Range = switch (selection) {
            .all => .{ .start = 0, .count = rows },
            .last => .{ .start = rows - 1, .count = 1 },
            .none => unreachable,
            .window => |r| r,
        };
        if (r.count == 0 or r.start > rows or r.count > rows - r.start) return error.Qwen4HeadRows;
        return r;
    }
};
pub const Kind = enum {
    bf16,
    f32,
    i32,
    pub fn bytes(k: Kind) usize {
        return if (k == .bf16) 2 else 4;
    }
};
pub fn Arena(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const Tensor = struct {
            buffer: B.Buffer,
            offset: usize,
            rows: usize,
            width: usize,
            kind: Kind,
            // Independent byte extent of an arena allocation, including narrowed row views.
            allocation_bytes: usize = 0,
            pub fn bytes(t: Tensor) !usize {
                return std.math.mul(usize, try std.math.mul(usize, t.rows, t.width), t.kind.bytes());
            }
            pub fn allocatedElements(t: Tensor, buffer_bytes: usize) !u32 {
                // Tensors built by engine views may leave allocation_bytes unset (0); their logical
                // extent is then rows * width * kind.bytes(). Sliced/taken tensors carry the exact
                // byte extent and are checked against it.
                const extent = if (t.allocation_bytes == 0) try t.bytes() else t.allocation_bytes;
                if (t.offset > buffer_bytes or extent > buffer_bytes - t.offset or try t.bytes() != extent) return error.Qwen4RouterExtent;
                return std.math.cast(u32, @divExact(extent, t.kind.bytes())) orelse error.Qwen4RouterExtent;
            }
            pub fn row(t: Tensor, index: usize) !Tensor {
                return t.subRows(index, 1);
            }
            pub fn subRows(t: Tensor, start: usize, count: usize) !Tensor {
                if (count == 0 or start > t.rows or count > t.rows - start) return error.Qwen4TensorRow;
                const stride = try std.math.mul(usize, t.width, t.kind.bytes());
                const skip = try std.math.mul(usize, start, stride);
                const len = try std.math.mul(usize, count, stride);
                if (t.allocation_bytes != 0 and (skip > t.allocation_bytes or len > t.allocation_bytes - skip)) return error.Qwen4RouterExtent;
                var out = t;
                out.offset = try std.math.add(usize, t.offset, skip);
                out.rows = count;
                if (t.allocation_bytes != 0) out.allocation_bytes = len;
                return out;
            }
        };
        backend: *B,
        buffer: B.Buffer,
        capacity: usize,
        alignment: usize = 16,
        used: usize = 0,
        peak: usize = 0,
        pub fn open(b: *B, bytes: usize, budget: u64) !Self {
            if (bytes == 0) return error.Qwen4ScratchEmpty;
            if (try B.allocationBytes(bytes) > budget) return error.Qwen4ScratchBudget;
            const alignment = if (@hasDecl(B, "scratchAlignment")) try b.scratchAlignment() else 16;
            if (!std.math.isPowerOfTwo(alignment) or alignment < 16) return error.Qwen4ScratchAlignment;
            return .{ .backend = b, .buffer = try b.allocate(bytes), .capacity = bytes, .alignment = alignment };
        }
        pub fn close(a: *Self) !void {
            try a.backend.drain();
            a.releaseDrained();
            a.* = undefined;
        }
        pub fn releaseDrained(a: *Self) void {
            if (a.used == std.math.maxInt(usize)) return;
            a.backend.release(a.buffer);
            a.buffer = undefined;
            a.used = std.math.maxInt(usize); // impossible live offset: preserves the constructor shape
        }
        pub fn restore(a: *Self) !void {
            if (a.used != std.math.maxInt(usize)) return;
            a.buffer = try a.backend.allocate(a.capacity);
            a.used = 0;
        }
        pub fn take(a: *Self, rows: usize, width: usize, kind: Kind) !Tensor {
            if (@hasDecl(B, "checkHealthy")) try a.backend.checkHealthy();
            if (rows == 0 or width == 0) return error.Qwen4TensorShape;
            const n = try std.math.mul(usize, try std.math.mul(usize, rows, width), kind.bytes());
            const mask = a.alignment - 1;
            const start = (try std.math.add(usize, a.used, mask)) & ~mask;
            if (start > a.capacity or n > a.capacity - start) return error.Qwen4ScratchFull;
            a.used = start + n;
            a.peak = @max(a.peak, a.used);
            return .{ .buffer = a.buffer, .offset = start, .rows = rows, .width = width, .kind = kind, .allocation_bytes = n };
        }
        /// All earlier users must already be encoded on this owner's queue before their ranges are reused.
        pub fn rewind(a: *Self, mark: usize) !void {
            if (@hasDecl(B, "checkHealthy")) try a.backend.checkHealthy();
            if (mark > a.used or a.used == std.math.maxInt(usize)) return error.Qwen4ScratchMark;
            a.used = mark;
        }
    };
}

test "router bindings check logical slices separately from the Metal allocation" {
    const Tensor = Arena(struct {
        pub const Buffer = u8;
    }).Tensor;
    const valid: Tensor = .{ .buffer = 0, .offset = 32, .rows = 2, .width = 256, .kind = .bf16, .allocation_bytes = 1024 };
    try std.testing.expectEqual(@as(u32, 512), try valid.allocatedElements(1056));
    try std.testing.expectError(error.Qwen4RouterExtent, valid.allocatedElements(1055));
    var short = valid;
    short.allocation_bytes -= 2;
    try std.testing.expectError(error.Qwen4RouterExtent, short.allocatedElements(4096));
    try std.testing.expectError(error.Qwen4RouterExtent, short.subRows(1, 1));
    const last = try valid.row(1);
    try std.testing.expectEqual(@as(u32, 256), try last.allocatedElements(1056));
    try std.testing.expectEqual(@as(usize, 512), last.allocation_bytes);
}

test "routed element counts use the tensor dtype and reject partial elements" {
    const Tensor = Arena(struct {
        pub const Buffer = u8;
    }).Tensor;
    var pick: Tensor = .{ .buffer = 0, .offset = 16, .rows = 3, .width = 8, .kind = .i32, .allocation_bytes = 96 };
    try std.testing.expectEqual(@as(u32, 24), try pick.allocatedElements(112));
    pick.allocation_bytes -= 1;
    try std.testing.expectError(error.Qwen4RouterExtent, pick.allocatedElements(112));
}

test "engine-created views with unset allocation extent use their logical extent" {
    const Tensor = Arena(struct {
        pub const Buffer = u8;
    }).Tensor;
    const view: Tensor = .{ .buffer = 0, .offset = 16, .rows = 2, .width = 8, .kind = .bf16 };
    try std.testing.expectEqual(@as(u32, 16), try view.allocatedElements(48));
    try std.testing.expectError(error.Qwen4RouterExtent, view.allocatedElements(47));
    const tail = try view.subRows(1, 1);
    try std.testing.expectEqual(@as(u32, 8), try tail.allocatedElements(48));
}

test "scratch ranges respect an explicit backend descriptor alignment when allocation rewinds" {
    const B = struct {
        const Buffer = usize;

        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }

        pub fn allocate(_: *@This(), n: usize) !Buffer {
            return n;
        }

        pub fn scratchAlignment(_: *const @This()) !usize {
            return 256;
        }
    };
    var backend: B = .{};
    var a = try Arena(B).open(&backend, 512, 512);
    try std.testing.expectEqual(@as(usize, 0), (try a.take(1, 4, .bf16)).offset);
    const mark = a.used;
    try std.testing.expectEqual(@as(usize, 256), (try a.take(1, 2, .f32)).offset);
    try std.testing.expectError(error.Qwen4ScratchFull, a.take(1, 1, .f32));
    try a.rewind(mark);
    try std.testing.expectEqual(@as(usize, 256), (try a.take(1, 1, .bf16)).offset);
}
