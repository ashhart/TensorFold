//! ByteHinge's Qwen embedding codec compared with the original BF16 CUDA gather.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const spec = core.contract.spec;
const gates = core.contract.gates;
const width = 5120;
const raw_rows = 13;
// At 796 and 636 exceptions respectively, each encoded row is one 16-byte unit smaller than raw.
const exception_counts = [_]u32{ 0, 1, 10, 796, 0, 1, 636, 10 };
const vocab = raw_rows + exception_counts.len;
const Descriptor = extern struct { offset16: u32, info: u32 };

fn depth(_: spec.Shape) usize {
    return 0;
}

pub const Case = struct {
    rig: Rig,
    embed: *const cuda.embed_rows.EmbedRows,
    control: bool,
    arena: ?std.heap.ArenaAllocator = null,
    table: []u16 = &.{},
    ids: []i32 = &.{},
    raw: u64 = 0,
    heap: u64 = 0,
    directory: u64 = 0,
    tokens: u64 = 0,
    out: u64 = 0,
    baseline: u64 = 0,

    pub fn deinit(self: *Case) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    const vt = gates.hooks(Case);

    pub fn kernel(self: *Case) gates.Kernel {
        return .{ .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null, .spec = .{
            .name = if (self.control) "control: ByteHinge embedding with one packed mantissa bit flipped" else "cuda embed_rows ByteHinge Qwen BF16 round trip and lookup",
            .accum = .none,
            .depth = depth,
            .out = .bf16,
            .replaces = "tf_embed_rows_bf16",
            .nan = .{ .stated = "preserves every BF16 bit, including NaN payloads" },
            .tiles = .{ .{ .size = 16 }, .{}, .{} },
            .served = &.{ .{ .rows = 9, .n = width, .k = 1 }, .{ .rows = 1, .n = width, .k = 1 }, .{ .rows = 2048, .n = width, .k = 1 } },
        } };
    }

    // Raw rows cover all BF16 encodings; packed rows exercise exception boundaries in the five short-lookup blocks.
    fn fixture(self: *Case, desc: *[vocab]Descriptor, seed: u64) usize {
        const columns = [_]usize{ 0, 1023, 1024, 2047, 2048, 3071, 3072, 4095, 4096, width - 1 };
        const unusual = [_]u16{ 0, 0x8000, 1, 0x807f, 0x0080, 0x7f80, 0xff80, 0xffff, 0x7f81, 0x7f7f };
        var offset: usize = 0;
        for (desc, 0..) |*d, row| {
            const values = self.table[row * width ..][0..width];
            const tag: u32 = if (row < raw_rows) 0 else if (row < raw_rows + 4) 1 else 2;
            const bits: u32 = if (tag == 1) 3 else 4;
            const base: u32 = if (tag == 1) 115 else 108;
            const patches: u32 = if (tag == 0) 0 else exception_counts[row - raw_rows];
            for (values, 0..) |*v, i| {
                const exponent: u16 = @intCast(base + (i % (@as(u32, 1) << @intCast(bits))));
                v.* = if (tag == 0) @truncate(row * width + i) else (@as(u16, @intCast(i % 2)) << 15) | (exponent << 7) | @as(u16, @truncate((i +% seed) % 128));
            }
            var used: usize = @min(patches, columns.len);
            for (columns[0..used], unusual[0..used]) |col, word| values[col] = word;
            // 257 and 5120 are coprime; this walks all columns once and spreads extra patches across tiles.
            var step: usize = 0;
            while (used < patches) : (step += 1) {
                const col = (step * 257 + 17) % width;
                if (std.mem.indexOfScalar(usize, &columns, col) != null) continue;
                values[col] = unusual[used % unusual.len];
                used += 1;
            }
            d.* = .{ .offset16 = @intCast(offset / 16), .info = (tag << 30) | patches };
            const bytes = if (tag == 0) width * 2 else width + width / 8 * bits + 4 * patches;
            offset += std.mem.alignForward(usize, bytes, 16);
        }
        return offset;
    }

    fn descendingColumn(_: void, lhs: [4]u8, rhs: [4]u8) bool {
        return std.mem.readInt(u16, lhs[2..4], .little) > std.mem.readInt(u16, rhs[2..4], .little);
    }

    // Alternating served shapes exercise both lookup kernels with strictly descending and shuffled exception lists.
    fn reorder(bytes: []u8, desc: []const Descriptor, shuffle: bool, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        for (desc) |d| {
            const tag = d.info >> 30;
            if (tag == 0) continue;
            const patches = d.info & 0x3fffffff;
            const start = @as(usize, d.offset16) * 16 + width + width / 8 * (tag + 2);
            const entries = std.mem.bytesAsSlice([4]u8, bytes[start..][0 .. patches * 4]);
            std.mem.sort([4]u8, entries, {}, descendingColumn);
            if (shuffle) prng.random().shuffle([4]u8, entries);
        }
    }

    fn launch(self: *Case, symbol: [:0]const u8, rows: u32, tiles: u32, threads: u32, values: anytype) !void {
        var args: cuda.Args = .{};
        inline for (values) |value| args.add(value);
        try cuda.launch.launch(try self.embed.mod.function(symbol), .{ .grid = .{ .x = rows, .y = tiles }, .block = .{ .x = threads } }, self.rig.s, &args);
    }

    fn equal(self: *Case, restored: u64, errors: u64) !u32 {
        const vectors: u32 = vocab * width / 8;
        try self.launch("bh_embed_equal", (vectors + 255) / 256, 1, 256, .{ self.raw, restored, vectors, errors });
        return std.mem.readInt(u32, (try self.rig.bytes(errors, 4))[0..4], .little);
    }

    pub fn prepare(self: *Case, shape: spec.Shape, _: gates.Fill, seed: u64) !bool {
        if (shape.n != width or shape.rows == 0) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.table = try a.alloc(u16, vocab * width);
        self.ids = try a.alloc(i32, shape.rows);
        for (self.ids, 0..) |*id, i| id.* = @intCast(switch (i) {
            0, 2 => vocab - 1, // repeated packed row, including all five tiles
            1 => raw_rows + 3, // dense three-bit exception list
            3 => raw_rows + 6, // dense four-bit exception list
            else => (i * 5 + seed % vocab) % vocab,
        });
        var desc: [vocab]Descriptor = undefined;
        const heap_size = self.fixture(&desc, seed);
        self.raw = try self.rig.input(std.mem.sliceAsBytes(self.table));
        self.directory = try self.rig.input(std.mem.sliceAsBytes(&desc));
        self.tokens = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        const encoded = try self.rig.scratch(heap_size);
        const restored = try self.rig.scratch(vocab * width * 2);
        const errors = try self.rig.scratch(4);
        var first: u32 = 0;
        while (first < vocab) : (first += 7) {
            const n = @min(7, vocab - first);
            const offset = first * width * 2;
            try self.launch("bh_embed_pack", n, 1, 256, .{ self.raw + offset, encoded, self.directory, first, errors });
            try self.launch("bh_embed_restore", n, 5, 128, .{ encoded, self.directory, first, restored + offset });
        }
        if (try self.equal(restored, errors) != 0 or
            !std.mem.eql(u8, std.mem.sliceAsBytes(self.table), try self.rig.bytes(restored, vocab * width * 2))) return error.EmbeddingRoundTripMismatch;
        const bytes = try a.dupe(u8, try self.rig.bytes(encoded, heap_size));
        reorder(bytes, &desc, shape.rows % 2 == 1, seed);
        if (self.control) bytes[desc[vocab - 1].offset16 * 16 + 1] ^= 1; // column 1 is not an exception
        self.heap = try self.rig.input(bytes);
        if (!self.control) {
            try self.launch("bh_embed_restore", vocab, 5, 128, .{ self.heap, self.directory, @as(u32, 0), restored });
            if (try self.equal(restored, errors) != 0 or
                !std.mem.eql(u8, std.mem.sliceAsBytes(self.table), try self.rig.bytes(restored, vocab * width * 2))) return error.UnorderedEmbeddingMismatch;
        }
        // A descriptor one entry too short must trip the error counter without writing past its last exception.
        if (!self.control and shape.rows == 9) {
            const row = raw_rows + 3;
            const shortened = Descriptor{ .offset16 = 0, .info = desc[row].info - 1 };
            const directory = try self.rig.input(std.mem.asBytes(&shortened));
            const exact_bytes = width + width / 8 * 3 + (exception_counts[row - raw_rows] - 1) * 4;
            const bounded = try self.rig.scratch(exact_bytes);
            try self.launch("bh_embed_pack", 1, 1, 256, .{ self.raw + row * width * 2, bounded, directory, @as(u32, 0), errors });
            if (std.mem.readInt(u32, (try self.rig.bytes(errors, 4))[0..4], .little) != 1 or !try self.rig.intact()) return error.BadDescriptorNotBounded;
            try self.rig.zero(errors, 4);
        }
        const flip = self.table[0] ^ 1;
        const restored_word: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = restored, .len = 2 };
        try restored_word.upload(0, std.mem.asBytes(&flip));
        if (try self.equal(restored, errors) != 1) return error.OneBitDifferenceMissed;
        self.out = try self.rig.output(self.count() * 2);
        self.baseline = try self.rig.scratch(self.count() * 2);
        return true;
    }

    pub fn run(self: *Case) !void {
        const rows: u32 = @intCast(self.ids.len);
        const args = .{ self.heap, self.directory, self.tokens, self.out };
        if (rows <= 16) {
            try self.launch("bh_embed_lookup_short", rows, 5, 128, args);
        } else try self.launch("bh_embed_lookup", rows, 1, 256, args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.ids.len * width;
    }

    pub fn reference(self: *Case, out: []f64, mag: []f64) !void {
        for (self.ids, 0..) |id, i| for (self.table[@as(usize, @intCast(id)) * width ..][0..width], out[i * width ..][0..width]) |bits, *v| {
            v.* = spec.fromBf16(bits);
        };
        @memset(mag, 0);
    }

    pub fn replaced(self: *Case) ![]const u8 {
        try self.embed.bf16(self.rig.s, self.tokens, self.raw, self.baseline, self.ids.len, width);
        return self.rig.bytes(self.baseline, self.count() * 2);
    }

    pub fn check(self: *Case, _: gates.Gate) !?[]const u8 {
        const result = try self.rig.bytes(self.out, self.count() * 2);
        for (self.ids, 0..) |id, i| {
            const values = self.table[@as(usize, @intCast(id)) * width ..][0..width];
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(values), result[i * width * 2 ..][0 .. width * 2])) return "gather changed original BF16 bits";
        }
        return null;
    }
};
