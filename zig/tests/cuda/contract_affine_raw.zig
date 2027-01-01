//! Raw row-major affine head decode under the CUDA kernel contract; each width replaces resident AffineN decode.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const mapped_embed = @import("contract_affine_embed.zig");
const PatternOutputs = @import("contract_pattern_outputs.zig").PatternOutputs;

const c = core.contract.spec;
const g = core.contract.gates;
const Affine = core.contract.affine.Affine;
const qlinear = cuda.qlinear;
const mapping_guard = 256;
const mapping_pattern = 0xa5;

pub const Entry = struct { bits: u8, control: bool = false, production: bool = false };
pub const entries = [_]Entry{
    .{ .bits = 6 },
    .{ .bits = 8 },
    .{ .bits = 6, .control = true },
    .{ .bits = 8, .control = true },
};

const served = [_]c.Shape{
    .{ .rows = 1, .n = 7, .k = 64 },
    .{ .rows = 3, .n = 65, .k = 128 },
    .{ .rows = 16, .n = 320, .k = 576 },
    .{ .rows = 1, .n = 129, .k = 2048 },
};
pub const production_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 128000, .k = 2048 },
    .{ .rows = 2, .n = 128000, .k = 2048 },
    .{ .rows = 3, .n = 128000, .k = 2048 },
    .{ .rows = 4, .n = 128000, .k = 2048 },
    .{ .rows = 8, .n = 128000, .k = 2048 },
    .{ .rows = 9, .n = 128000, .k = 2048 },
    .{ .rows = 16, .n = 128000, .k = 2048 },
};
const production_contract_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 16, .k = 2048 },
    production_shapes[0],
    production_shapes[1],
    production_shapes[2],
    production_shapes[3],
    production_shapes[4],
    production_shapes[5],
    production_shapes[6],
};
const tiles = [3]c.Tile{
    .{ .size = 16, .step = 1, .min = 1 },
    .{ .size = 64, .step = 1, .min = 1 },
    .{ .size = 64, .step = 64, .min = 64 },
};

fn depth(shape: c.Shape) usize {
    return 64 + 64 + 2 * (shape.k / 64) + 8;
}

pub fn spec(entry: Entry) c.Spec {
    return .{
        .name = if (entry.production)
            (if (entry.bits == 6) "lfm2 production mapped affine 6-bit output head" else "lfm2 production mapped affine 8-bit output head")
        else if (entry.control)
            (if (entry.bits == 6) "control: raw affine 6-bit weight pointer shifted" else "control: raw affine 8-bit weight pointer shifted")
        else if (entry.bits == 6) "cuda affine8 raw 6-bit head decode" else "cuda affine8 raw 8-bit head decode",
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        .replaces = "resident AffineN tiled decode",
        .tiles = tiles,
        .served = if (entry.production) production_contract_shapes[0..] else served[0..],
    };
}

pub const Raw = struct {
    rig: rig_.Rig,
    kernels: *const qlinear.AffineNKernels,
    entry: Entry,
    fixture: ?Affine = null,
    mapped: ?cuda.HostBuffer = null,
    mapped_snapshot: ?[]u8 = null,
    mapped_payload: usize = 0,
    input_snapshot: std.ArrayList(u8) = .empty,
    q: qlinear.AffineNRaw = undefined,
    tiled: qlinear.AffineN = undefined,
    x: u64 = 0,
    xs: u64 = 0,
    base: u64 = 0,
    out: u64 = 0,

    const base_vt = g.hooks(Raw);
    const vt: g.VTable = .{
        .prepare = base_vt.prepare,
        .run = base_vt.run,
        .output = base_vt.output,
        .inputs = inputs,
        .intact = intact,
        .overlap = overlap,
        .count = base_vt.count,
        .reference = base_vt.reference,
        .simulate = base_vt.simulate,
        .replaced = base_vt.replaced,
        .release = release,
    };

    pub fn kernel(self: *Raw) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.control) .shapes else null };
    }

    pub fn deinit(self: *Raw) void {
        self.drop();
        self.input_snapshot.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    fn drop(self: *Raw) void {
        cuda.completion.drain(self.rig.gpu.d, self.rig.s, "raw affine mapped contract did not drain");
        self.rig.reset();
        if (self.mapped) |*b| b.free();
        self.mapped = null;
        if (self.mapped_snapshot) |snapshot| self.rig.gpu.gpa.free(snapshot);
        self.mapped_snapshot = null;
        self.mapped_payload = 0;
        if (self.fixture) |f| f.deinit();
        self.fixture = null;
        self.input_snapshot.clearRetainingCapacity();
    }

    fn release(ctx: *anyopaque) void {
        const self: *Raw = @ptrCast(@alignCast(ctx));
        self.drop();
        self.rig.finishGates();
    }

    fn inputs(ctx: *anyopaque) anyerror![]const u8 {
        const self: *Raw = @ptrCast(@alignCast(ctx));
        const a = self.rig.gpu.gpa;
        self.input_snapshot.clearRetainingCapacity();
        try self.input_snapshot.appendSlice(a, try self.rig.inputBytes());
        if (self.mapped) |b| try self.input_snapshot.appendSlice(a, b.bytes[mapping_guard .. mapping_guard + self.mapped_payload]);
        return self.input_snapshot.items;
    }

    fn intact(ctx: *anyopaque) anyerror!bool {
        const self: *Raw = @ptrCast(@alignCast(ctx));
        return checkIntegrity(self);
    }

    fn checkIntegrity(self: *Raw) anyerror!bool {
        if (!try self.rig.intact()) return false;
        const b = self.mapped orelse return false;
        for (b.bytes[0..mapping_guard]) |v| if (v != mapping_pattern) return false;
        for (b.bytes[mapping_guard + self.mapped_payload ..]) |v| if (v != mapping_pattern) return false;
        const snapshot = self.mapped_snapshot orelse return false;
        if (!std.mem.eql(u8, snapshot, b.bytes[mapping_guard .. mapping_guard + self.mapped_payload])) return false;
        return true;
    }

    fn overlap(ctx: *anyopaque) bool {
        const self: *Raw = @ptrCast(@alignCast(ctx));
        if (self.rig.overlap()) return true;
        const b = self.mapped orelse return false;
        const start = b.device() catch return true;
        const a = start + mapping_guard;
        const z = a + @as(u64, @intCast(self.mapped_payload));
        const out_end = self.out + @as(u64, @intCast(self.count() * 2));
        return a < out_end and self.out < z;
    }

    pub fn prepare(self: *Raw, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.drop();
        errdefer self.drop();
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 64 != 0 or shape.rows > 33) return false;
        const a = self.rig.gpu.gpa;
        const f = try Affine.init(a, shape, self.entry.bits, 64);
        errdefer f.deinit();
        try f.fill(fill, seed);

        const kg = shape.k / 64;
        const words = try a.alloc(u32, shape.n * shape.k * self.entry.bits / 32);
        defer a.free(words);
        f.words(words);
        const x = try self.rig.input(std.mem.sliceAsBytes(f.x));
        const word_bytes = std.mem.sliceAsBytes(words);
        const scale_bytes = std.mem.sliceAsBytes(f.scales);
        const bias_bytes = std.mem.sliceAsBytes(f.biases);
        const reference_w = try self.rig.input(word_bytes);
        const reference_s = try self.rig.input(scale_bytes);
        const reference_b = try self.rig.input(bias_bytes);
        const scale_offset = std.mem.alignForward(usize, word_bytes.len, 16);
        const bias_offset = std.mem.alignForward(usize, scale_offset + scale_bytes.len, 16);
        self.mapped_payload = bias_offset + bias_bytes.len;
        self.mapped = try cuda.HostBuffer.allocMapped(self.rig.gpu.d, self.mapped_payload + 2 * mapping_guard);
        @memset(self.mapped.?.bytes, mapping_pattern);
        @memset(self.mapped.?.bytes[mapping_guard .. mapping_guard + self.mapped_payload], 0);
        @memcpy(self.mapped.?.bytes[mapping_guard..][0..word_bytes.len], word_bytes);
        @memcpy(self.mapped.?.bytes[mapping_guard + scale_offset ..][0..scale_bytes.len], scale_bytes);
        @memcpy(self.mapped.?.bytes[mapping_guard + bias_offset ..][0..bias_bytes.len], bias_bytes);
        self.mapped_snapshot = try a.dupe(u8, self.mapped.?.bytes[mapping_guard .. mapping_guard + self.mapped_payload]);
        const mapped = (try self.mapped.?.device()) + @as(u64, mapping_guard);
        const raw_w = mapped;
        const raw_s = mapped + @as(u64, @intCast(scale_offset));
        const raw_b = mapped + @as(u64, @intCast(bias_offset));
        const sums = try a.alloc(f32, shape.rows * kg);
        defer a.free(sums);
        for (0..shape.rows) |r| for (0..kg) |group| {
            var sum: f32 = 0;
            for (f.x[r * shape.k + group * 64 ..][0..64]) |v| sum += c.fromBf16(v);
            sums[r * kg + group] = sum;
        };
        const xs = try self.rig.input(std.mem.sliceAsBytes(sums));
        const adjusted_w = raw_w + if (self.entry.control) @as(u64, 4) else 0;
        self.q = .{ .w = adjusted_w, .s = raw_s, .b = raw_b, .n = shape.n, .k = shape.k, .bits = self.entry.bits };
        self.x = x;
        self.xs = xs;

        const layout = qlinear.AffineN.layout(shape.n, shape.k, self.entry.bits);
        const tiled_w = try self.rig.scratch(layout.words);
        const tiled_s = try self.rig.scratch(layout.scales);
        const tiled_b = try self.rig.scratch(layout.scales);
        try self.kernels.packWords(self.rig.s, reference_w, self.entry.bits, shape.n, shape.k, tiled_w);
        try self.kernels.packTable(self.rig.s, reference_s, shape.n, shape.k, layout.npad, tiled_s);
        try self.kernels.packTable(self.rig.s, reference_b, shape.n, shape.k, layout.npad, tiled_b);
        self.tiled = .{ .w = tiled_w, .s = tiled_s, .b = tiled_b, .n = shape.n, .k = shape.k, .npad = layout.npad, .bits = self.entry.bits };
        self.base = try self.rig.scratch(shape.rows * shape.n * 2);
        self.out = try self.rig.output(shape.rows * shape.n * 2);
        self.fixture = f;
        return true;
    }

    pub fn run(self: *Raw) !void {
        const f = self.fixture.?;
        try self.kernels.decodeRaw(self.rig.s, self.x, self.xs, self.q, self.out, f.shape.rows);
        try self.rig.s.synchronize();
        if (!try checkIntegrity(self)) return error.RawAffineMappedInputOrOutputGuardCorrupt;
    }

    pub fn replaced(self: *Raw) ![]const u8 {
        const f = self.fixture.?;
        try self.kernels.decode(self.rig.s, self.x, self.xs, self.tiled, self.base, f.shape.rows);
        const output = try self.rig.bytes(self.base, self.count() * 2);
        if (!try checkIntegrity(self)) return error.RawAffineReferenceInputOrOutputGuardCorrupt;
        return output;
    }

    pub fn count(self: *Raw) usize {
        const f = self.fixture.?;
        return f.shape.rows * f.shape.n;
    }

    pub fn reference(self: *Raw, want: []f64, mag: []f64) !void {
        return self.fixture.?.reference(want, mag);
    }

    pub fn simulate(self: *Raw, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.fixture.?.simulate(acc, order, out);
    }
};

/// Reuse each production table while varying activations, checking row widths and captured multi-tile replay.
fn qualifyProductionRepeatability(raw: *Raw) !void {
    const shape: c.Shape = .{ .rows = 33, .n = 128000, .k = 2048 };
    if (!try raw.prepare(shape, .random, @as(u64, 0x5075_1000) + raw.entry.bits)) return error.RefusedProductionRepeatShape;
    const allocator = raw.rig.gpu.gpa;
    const fixture = raw.fixture.?;
    const sums = try allocator.alloc(f32, shape.rows * (shape.k / 64));
    defer allocator.free(sums);
    const x_buffer: cuda.DeviceBuffer = .{ .d = raw.rig.gpu.d, .ptr = raw.x, .len = fixture.x.len * @sizeOf(u16), .borrowed = true };
    const xs_buffer: cuda.DeviceBuffer = .{ .d = raw.rig.gpu.d, .ptr = raw.xs, .len = sums.len * @sizeOf(f32), .borrowed = true };
    var eager_patterns: PatternOutputs = .{};
    defer eager_patterns.deinit(allocator);

    try setProductionActivation(raw, 0, sums);
    try uploadProductionActivation(raw, fixture, sums, x_buffer, xs_buffer);
    for (1..17) |rows| {
        try compareProductionHeadRows(raw, rows, sums, if (rows == 16) &eager_patterns else null, 0);
    }
    try setProductionActivation(raw, 1, sums);
    try uploadProductionActivation(raw, fixture, sums, x_buffer, xs_buffer);
    try compareProductionHeadRows(raw, 16, sums, &eager_patterns, 1);
    try setProductionActivation(raw, 0, sums);
    try uploadProductionActivation(raw, fixture, sums, x_buffer, xs_buffer);
    try compareProductionHeadRows(raw, 16, sums, &eager_patterns, 0);
    try setProductionActivation(raw, 1, sums);
    try uploadProductionActivation(raw, fixture, sums, x_buffer, xs_buffer);
    try compareProductionHeadRows(raw, 16, sums, &eager_patterns, 1);

    try raw.rig.s.synchronize();
    try cuda.graph.beginCapture(raw.rig.s, .thread_local);
    var capturing = true;
    errdefer if (capturing) {
        var discarded = cuda.graph.endCapture(raw.rig.s) catch null;
        if (discarded) |*graph| graph.deinit();
    };
    try decodeRawChunks(raw, shape.rows);
    var graph = try cuda.graph.endCapture(raw.rig.s);
    capturing = false;
    defer graph.deinit();
    var exec = try graph.instantiate();
    defer {
        cuda.completion.drain(raw.rig.gpu.d, raw.rig.s, "production affine graph did not drain");
        exec.deinit();
    }

    var graph_patterns: PatternOutputs = .{};
    defer graph_patterns.deinit(allocator);
    for ([_]usize{ 0, 1, 0, 1 }) |phase| {
        try setProductionActivation(raw, phase, sums);
        try uploadProductionActivation(raw, fixture, sums, x_buffer, xs_buffer);
        try compareProductionGraph(raw, exec, shape.rows, sums, &graph_patterns, &eager_patterns, phase);
    }
    if (!try productionInputsIntact(raw, sums)) return error.ProductionHeadInputsChanged;
    std.debug.print("PASS production {d}-bit head repeat: widths 1..16, alternating activations, two 16-row tiles plus one, captured graph replay\n", .{raw.entry.bits});
}

fn setProductionActivation(raw: *Raw, phase: usize, sums: []f32) !void {
    const fixture = raw.fixture.?;
    for (fixture.x, 0..) |*value, i| {
        const lane: i32 = @as(i32, @intCast((i + phase * 13) % 31)) - 15;
        value.* = c.toBf16(@as(f32, @floatFromInt(lane)) * 0.0625);
    }
    const groups = fixture.shape.k / fixture.group;
    for (0..fixture.shape.rows) |row| for (0..groups) |group| {
        var sum: f32 = 0;
        for (fixture.x[row * fixture.shape.k + group * fixture.group ..][0..fixture.group]) |value|
            sum += c.fromBf16(value);
        sums[row * groups + group] = sum;
    };
}

fn uploadProductionActivation(raw: *Raw, fixture: Affine, sums: []const f32, x: cuda.DeviceBuffer, xs: cuda.DeviceBuffer) !void {
    try x.upload(0, std.mem.sliceAsBytes(fixture.x));
    try xs.upload(0, std.mem.sliceAsBytes(sums));
    try raw.rig.s.synchronize();
}

fn compareProductionHeadRows(raw: *Raw, rows: usize, sums: []const f32, patterns: ?*PatternOutputs, phase: usize) !void {
    const fixture = raw.fixture.?;
    const bytes = rows * fixture.shape.n * @sizeOf(u16);
    const full_bytes = fixture.shape.rows * fixture.shape.n * @sizeOf(u16);
    const allocator = raw.rig.gpu.gpa;
    const output: cuda.DeviceBuffer = .{ .d = raw.rig.gpu.d, .ptr = raw.out, .len = full_bytes, .borrowed = true };
    const baseline: cuda.DeviceBuffer = .{ .d = raw.rig.gpu.d, .ptr = raw.base, .len = full_bytes, .borrowed = true };
    try output.fill8(0xff, raw.rig.s.handle);
    try raw.kernels.decodeRaw(raw.rig.s, raw.x, raw.xs, raw.q, raw.out, rows);
    const got = try raw.rig.bytes(raw.out, full_bytes);
    if (hasPoison(got[0..bytes])) return error.ProductionHeadOutputWasNotWritten;
    if (!all(got[bytes..], 0xff)) return error.ProductionHeadWrotePastActiveRows;
    const candidate = try allocator.dupe(u8, got[0..bytes]);
    defer allocator.free(candidate);
    if (patterns) |saved| try saved.compareOrRemember(allocator, phase, candidate);
    if (!try activationInputsIntact(raw, fixture, sums)) return error.ProductionHeadActivationChanged;
    if (!try raw.checkIntegrity()) return error.ProductionHeadMappedInputOrGuardCorrupt;

    try baseline.fill8(0xff, raw.rig.s.handle);
    try raw.kernels.decode(raw.rig.s, raw.x, raw.xs, raw.tiled, raw.base, rows);
    const want = try raw.rig.bytes(raw.base, full_bytes);
    if (hasPoison(want[0..bytes])) return error.ProductionHeadBaselineWasNotWritten;
    if (!all(want[bytes..], 0xff)) return error.ProductionBaselineWrotePastActiveRows;
    if (!std.mem.eql(u8, candidate, want[0..bytes])) return error.ProductionHeadRepeatDiffersFromTiled;
    if (!try activationInputsIntact(raw, fixture, sums)) return error.ProductionHeadActivationChanged;
    if (!try raw.checkIntegrity()) return error.ProductionHeadMappedInputOrGuardCorrupt;
}

fn compareProductionGraph(raw: *Raw, exec: cuda.graph.Exec, rows: usize, sums: []const f32, patterns: *PatternOutputs, eager: *const PatternOutputs, phase: usize) !void {
    const fixture = raw.fixture.?;
    const bytes = rows * fixture.shape.n * @sizeOf(u16);
    const full_bytes = fixture.shape.rows * fixture.shape.n * @sizeOf(u16);
    const allocator = raw.rig.gpu.gpa;
    const output: cuda.DeviceBuffer = .{ .d = raw.rig.gpu.d, .ptr = raw.out, .len = full_bytes, .borrowed = true };
    const baseline: cuda.DeviceBuffer = .{ .d = raw.rig.gpu.d, .ptr = raw.base, .len = full_bytes, .borrowed = true };
    try output.fill8(0xff, raw.rig.s.handle);
    try exec.launchOn(raw.rig.s);
    const got = try raw.rig.bytes(raw.out, full_bytes);
    if (hasPoison(got[0..bytes])) return error.ProductionHeadGraphOutputWasNotWritten;
    if (!all(got[bytes..], 0xff)) return error.ProductionHeadGraphWrotePastActiveRows;
    const candidate = try allocator.dupe(u8, got[0..bytes]);
    defer allocator.free(candidate);
    try patterns.compareOrRemember(allocator, phase, candidate);
    const eager_output = eager.outputs[phase] orelse return error.MissingProductionEagerPatternOutput;
    if (candidate.len < eager_output.len or !std.mem.eql(u8, eager_output, candidate[0..eager_output.len])) return error.ProductionGraphDiffersFromEagerPattern;
    if (!try activationInputsIntact(raw, fixture, sums)) return error.ProductionHeadGraphActivationChanged;
    if (!try raw.checkIntegrity()) return error.ProductionHeadMappedInputOrGuardCorrupt;

    try baseline.fill8(0xff, raw.rig.s.handle);
    try decodeTiledChunks(raw, rows);
    const want = try raw.rig.bytes(raw.base, full_bytes);
    if (hasPoison(want[0..bytes])) return error.ProductionHeadGraphBaselineWasNotWritten;
    if (!all(want[bytes..], 0xff)) return error.ProductionGraphBaselineWrotePastActiveRows;
    if (!std.mem.eql(u8, candidate, want[0..bytes])) return error.ProductionHeadGraphDiffersFromTiled;
    if (!try activationInputsIntact(raw, fixture, sums)) return error.ProductionHeadGraphActivationChanged;
    if (!try raw.checkIntegrity()) return error.ProductionHeadMappedInputOrGuardCorrupt;
}

fn decodeRawChunks(raw: *Raw, rows: usize) !void {
    var chunks = try cuda.affine_chunks.ProjectionChunks.init(
        raw.x,
        raw.xs,
        raw.out,
        rows,
        raw.q.n,
        raw.q.k,
        cuda.affine_chunks.decode_rows_per_tile,
    );
    while (chunks.next()) |chunk| {
        try raw.kernels.decodeRaw(raw.rig.s, chunk.x, chunk.xs, raw.q, chunk.out, chunk.rows);
    }
}

fn decodeTiledChunks(raw: *Raw, rows: usize) !void {
    var chunks = try cuda.affine_chunks.ProjectionChunks.init(
        raw.x,
        raw.xs,
        raw.base,
        rows,
        raw.q.n,
        raw.q.k,
        cuda.affine_chunks.decode_rows_per_tile,
    );
    while (chunks.next()) |chunk| {
        try raw.kernels.decode(raw.rig.s, chunk.x, chunk.xs, raw.tiled, chunk.out, chunk.rows);
    }
}

fn productionInputsIntact(raw: *Raw, sums: []const f32) !bool {
    defer raw.rig.seen.clearAndFree(raw.rig.gpu.gpa);
    const observed = try raw.rig.inputBytes();
    const fixture = raw.fixture.?;
    const snapshot = raw.mapped_snapshot orelse return false;
    const words_len = fixture.shape.n * fixture.shape.k * @as(usize, fixture.bits) / 8;
    const scales_at = std.mem.alignForward(usize, words_len, 16);
    const biases_at = std.mem.alignForward(usize, scales_at + fixture.shape.n * (fixture.shape.k / fixture.group) * @sizeOf(u16), 16);
    var at: usize = 0;
    if (!consume(observed, &at, std.mem.sliceAsBytes(fixture.x))) return false;
    if (!consume(observed, &at, snapshot[0..words_len])) return false;
    if (!consume(observed, &at, snapshot[scales_at..][0 .. fixture.shape.n * (fixture.shape.k / fixture.group) * @sizeOf(u16)])) return false;
    if (!consume(observed, &at, snapshot[biases_at..][0 .. fixture.shape.n * (fixture.shape.k / fixture.group) * @sizeOf(u16)])) return false;
    if (!consume(observed, &at, std.mem.sliceAsBytes(sums))) return false;
    return at == observed.len;
}

fn activationInputsIntact(raw: *Raw, fixture: Affine, sums: []const f32) !bool {
    const x = try raw.rig.bytes(raw.x, fixture.x.len * @sizeOf(u16));
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(fixture.x), x)) return false;
    const xs = try raw.rig.bytes(raw.xs, sums.len * @sizeOf(f32));
    return std.mem.eql(u8, std.mem.sliceAsBytes(sums), xs);
}

fn consume(input: []const u8, at: *usize, expected: []const u8) bool {
    if (at.* > input.len or expected.len > input.len - at.*) return false;
    const matches = std.mem.eql(u8, expected, input[at.* .. at.* + expected.len]);
    at.* += expected.len;
    return matches;
}

fn hasPoison(bytes: []const u8) bool {
    for (0..bytes.len / 2) |i| if (std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little) == 0xffff) return true;
    return false;
}

fn all(bytes: []const u8, value: u8) bool {
    for (bytes) |byte| if (byte != value) return false;
    return true;
}

const MappingStatus = union(enum) { available, unsupported: []const u8 };

fn mappingAvailable(gpu: check.Gpu) !MappingStatus {
    if (try gpu.ctx.attribute(.can_map_host_memory) == 0)
        return .{ .unsupported = "the CUDA device reports can_map_host_memory=0" };

    // CUDA defers unsupported DEVICEMAP handling to cuMemHostGetDevicePointer; allocation errors stay fatal.
    var probe = try cuda.HostBuffer.allocMapped(gpu.d, 4096);
    defer probe.free();
    var device: cuda.abi.DevicePtr = 0;
    const result = gpu.d.api.cuMemHostGetDevicePointer_v2(&device, probe.bytes.ptr, 0);
    if (result == cuda.abi.success) {
        if (device == 0) return error.InvalidMappedDevicePointer;
        return .available;
    }
    if (result == 1)
        return .{ .unsupported = "cuMemHostGetDevicePointer rejected the DEVICEMAP allocation" };
    try gpu.d.check(result, "cuMemHostGetDevicePointer");
    unreachable;
}

/// Optional mapped cases in the broad kernel contract; unsupported devices get an explicit N/A.
pub const General = struct {
    affine: ?qlinear.AffineNKernels = null,
    raws: [entries.len]Raw = undefined,
    len: usize = 0,

    pub fn init(self: *General, gpu: check.Gpu, stream: cuda.Stream, mod: cuda.Module, prefill_mod: cuda.Module, pack_mod: cuda.Module, sms: usize, gb10: bool) !void {
        switch (try mappingAvailable(gpu)) {
            .available => {},
            .unsupported => |reason| {
                std.debug.print("N/A mapped affine contract: {s}\n", .{reason});
                return;
            },
        }
        self.affine = try qlinear.AffineNKernels.resolveWithRawHead(gpu.d, mod, prefill_mod, pack_mod, sms, gb10);
        for (entries, &self.raws) |entry, *raw| raw.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .kernels = &self.affine.?, .entry = entry };
        self.len = entries.len;
    }

    pub fn append(self: *General, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !void {
        for (self.raws[0..self.len]) |*raw| try kernels.append(a, raw.kernel());
    }

    pub fn deinit(self: *General) void {
        for (self.raws[0..self.len]) |*raw| raw.deinit();
        self.len = 0;
        if (self.affine) |*affine| affine.deinit();
        self.affine = null;
    }
};

/// Strict, production-geometry qualification, separate from the general contract's optional mapped cases.
pub fn qualifyProduction(gpu: check.Gpu) !void {
    const release_failures_before = cuda.memory.releaseFailureCount();
    const passed = try qualifyProductionWork(gpu);
    const release_failures_after = cuda.memory.releaseFailureCount();
    requireTrackedAllocationReleases(release_failures_before, release_failures_after) catch |err| {
        std.debug.print("FAIL lfm2-moe-host-offload: tracked CUDA allocation-release count changed from {d} to {d}\n", .{ release_failures_before, release_failures_after });
        return err;
    };
    std.debug.print("PASS lfm2-moe-host-offload: 2 widths, 7 production row counts, {d} kernel contracts passed; no tracked allocation-release failure observed\n", .{passed});
}

fn requireTrackedAllocationReleases(before: u64, after: u64) error{ProductionAllocationReleaseFailed}!void {
    if (after != before) return error.ProductionAllocationReleaseFailed;
}

fn qualifyProductionWork(gpu: check.Gpu) !usize {
    switch (try mappingAvailable(gpu)) {
        .available => {},
        .unsupported => |reason| {
            std.debug.print("FAIL lfm2-moe-host-offload: {s}\n", .{reason});
            return error.HostMappingUnsupported;
        },
    }
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var embed = try cuda.embed_rows.EmbedRows.load(gpu.d);
    defer embed.unload();
    try mapped_embed.qualify(gpu, stream, &embed, 6);
    try mapped_embed.qualify(gpu, stream, &embed, 8);
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.affine8);
    defer mod.unload();
    var prefill_mod = try cuda.Module.load(gpu.d, cuda.kernels.affine_prefill);
    defer prefill_mod.unload();
    var pack_mod = try cuda.Module.load(gpu.d, cuda.kernels.affine4_pack);
    defer pack_mod.unload();
    const capability = try gpu.ctx.capability();
    const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
    var affine = try qlinear.AffineNKernels.resolveWithRawHead(gpu.d, mod, prefill_mod, pack_mod, sms, capability == 121);
    defer affine.deinit();
    var raw: [2]Raw = undefined;
    for ([_]u8{ 6, 8 }, &raw) |bits, *case| case.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .kernels = &affine, .entry = .{ .bits = bits, .production = true } };
    defer for (&raw) |*case| case.deinit();
    for (&raw) |*case| {
        try qualifyProductionRepeatability(case);
        case.drop();
        case.rig.finishGates();
    }
    var kernels: [raw.len]g.Kernel = undefined;
    for (&raw, &kernels) |*case, *kernel| kernel.* = case.kernel();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, &kernels, 0, &tally);
    if (tally.problems() != 0) return error.TestFailed;
    return tally.passed;
}

test "raw affine registration declares both widths, exact tiled replacements and launch records" {
    for ([_]Entry{ .{ .bits = 6 }, .{ .bits = 8 } }) |entry| {
        const s = spec(entry);
        try std.testing.expectEqualStrings("resident AffineN tiled decode", s.replaces.?);
        try std.testing.expectEqual(c.Accum.f32, s.accum);
        try std.testing.expectEqual(c.Elem.bf16, s.out);
    }
    try std.testing.expectEqual(@as(u32, 51072), qlinear.rawGemvSmem(6));
    try std.testing.expectEqual(@as(u32, 63360), qlinear.rawGemvSmem(8));
    try std.testing.expectEqual(@as(usize, 7), production_shapes.len);
    try std.testing.expectEqual(@as(usize, 16), production_contract_shapes[0].n);
    try std.testing.expectEqual(@as(usize, 2048), production_contract_shapes[0].k);
    for (production_shapes, [_]usize{ 1, 2, 3, 4, 8, 9, 16 }) |shape, rows| {
        try std.testing.expectEqual(rows, shape.rows);
        try std.testing.expectEqual(@as(usize, 128000), shape.n);
        try std.testing.expectEqual(@as(usize, 2048), shape.k);
    }
}

test "production qualification rejects a tracked allocation release failure" {
    try std.testing.expectError(error.ProductionAllocationReleaseFailed, requireTrackedAllocationReleases(7, 8));
    try requireTrackedAllocationReleases(7, 7);
}
