//! The pipeline bank on a stand-in Metal runtime: the constants it sends, what it keeps, and how it fails.
const std = @import("std");
const pipeline = @import("pipeline.zig");
const plan = @import("variant.zig");
const Variant = plan.Variant;
const t = std.testing;

/// Metal's calls as the bank makes them: it records the constants and dispatch, counts objects, and can refuse.
const recorder = struct {
    const Refuse = enum { nothing, library, function, pipeline, simd_width };
    var refuse: Refuse = .nothing;
    /// Objects made and not yet released.
    var live: usize = 0;
    var made: usize = 0;
    var pipelines: usize = 0;
    var words: [8]u32 = @splat(0);
    var types: [8]usize = @splat(0);
    var label: [128]u8 = undefined;
    var label_len: usize = 0;
    var bound: u32 = 0;
    var sent: plan.Shape = undefined;
    var groups: Size = .{};
    var threads: Size = .{};

    fn reset() void {
        refuse = .nothing;
        live = 0;
        pipelines = 0;
        bound = 0;
        groups = .{};
    }

    pub const objc = struct {
        pub const Id = *opaque {};

        fn object() Id {
            live += 1;
            made += 1;
            return @ptrFromInt(made * 16);
        }

        pub fn class(name: [:0]const u8) [:0]const u8 {
            return name;
        }

        pub fn string(_: []const u8) Id {
            return object();
        }

        pub fn release(_: Id) void {
            live -= 1;
        }

        pub fn errorText(_: ?Id) [*:0]const u8 {
            return "refused";
        }

        pub fn msg(comptime Ret: type, target: anytype, comptime name: [:0]const u8, args: anytype) Ret {
            if (comptime std.mem.eql(u8, name, "setConstantValue:type:atIndex:")) {
                words[args[2]] = args[0].*;
                types[args[2]] = args[1];
                return;
            }
            if (comptime std.mem.startsWith(u8, name, "newFunction"))
                return if (refuse == .function) null else object();
            if (comptime std.mem.startsWith(u8, name, "newComputePipeline")) {
                if (refuse == .pipeline) return null;
                pipelines += 1;
                return object();
            }
            if (Ret == void) return;
            return if (comptime std.mem.eql(u8, name, "alloc")) object() else target;
        }
    };
    pub const built = struct {
        pub fn reportPipeline(name: []const u8, _: bool) void {
            @memcpy(label[0..name.len], name);
            label_len = name.len;
        }
    };
    pub const Device = struct { id: objc.Id };
    pub const CompileOptions = struct {
        pub fn mlxPrecise() CompileOptions {
            return .{};
        }
    };
    pub const Library = struct {
        id: objc.Id,

        pub fn fromSource(_: Device, text: []const u8, _: CompileOptions) error{Refused}!Library {
            if (refuse == .library or !std.mem.eql(u8, text, pipeline.source)) return error.Refused;
            return .{ .id = objc.object() };
        }

        pub fn deinit(self: Library) void {
            objc.release(self.id);
        }
    };
    pub const Pipeline = struct {
        id: objc.Id,

        pub fn simdWidth(_: Pipeline) usize {
            return if (refuse == .simd_width) 16 else 32;
        }

        pub fn maxThreads(_: Pipeline) usize {
            return 1024;
        }

        pub fn deinit(self: Pipeline) void {
            objc.release(self.id);
        }
    };
    pub const Buffer = struct { id: usize };
    pub const Size = struct {
        width: usize = 0,
        height: usize = 0,
        depth: usize = 0,

        pub fn of(w: usize, h: usize, d: usize) Size {
            return .{ .width = w, .height = h, .depth = d };
        }
    };
    pub const ComputeEncoder = struct {
        pub fn setPipeline(_: ComputeEncoder, _: Pipeline) void {}

        pub fn setBuffer(_: ComputeEncoder, buffer: Buffer, offset: usize, index: usize) void {
            if (buffer.id == index and offset == 2 * index) bound |= @as(u32, 1) << @intCast(index);
        }

        pub fn setValue(_: ComputeEncoder, value: plan.Shape, index: usize) void {
            sent = value;
            bound |= @as(u32, 1) << @intCast(index);
        }

        pub fn dispatchGroups(_: ComputeEncoder, count: Size, size: Size) void {
            groups = count;
            threads = size;
        }
    };
};

const Bank = pipeline.Bank(recorder);
const device: recorder.Device = .{ .id = @ptrFromInt(8) };
const rich: Variant = .{
    .quant = .affine4,
    .group = 64,
    .norm = .rms,
    .act = .swiglu,
    .mixer = .token_shift,
    .residual = true,
    .rows = 4,
};

test "megakernel bank: eight typed constants, one pipeline a variant, and nothing left at the end" {
    recorder.reset();
    var bank = try Bank.init(t.allocator, device);
    const first = try bank.get(rich);
    try t.expectEqual([8]u32{ 4, 1, 1, 1, 0, 1, 64, 4 }, recorder.words);
    try t.expectEqual(@as([8]usize, @splat(33)), recorder.types);
    try t.expectEqualStrings("tf_fluid_mega[4,1,1,1,0,1,64,4]", recorder.label[0..recorder.label_len]);
    try t.expectEqual(first.id, (try bank.get(rich)).id);
    try t.expectEqual(@as(usize, 1), recorder.pipelines);
    const all = try plan.all(t.allocator);
    defer t.allocator.free(all);
    for (all) |v| {
        _ = try bank.get(v);
        const words = v.constants();
        if (!std.mem.eql(u32, &words, &rich.constants())) try t.expectEqual(words, recorder.words);
    }
    try t.expectEqual(all.len, recorder.pipelines);
    // the library and the pipelines are all that is held
    try t.expectEqual(all.len + 1, recorder.live);
    bank.deinit();
    try t.expectEqual(@as(usize, 0), recorder.live);
}

test "megakernel bank: each refusal has its own error, keeps no object and leaves the bank usable" {
    recorder.reset();
    recorder.refuse = .library;
    try t.expectError(error.LibraryLoad, Bank.init(t.allocator, device));
    recorder.refuse = .nothing;
    var bank = try Bank.init(t.allocator, device);
    defer bank.deinit();
    const cases = [_]struct { recorder.Refuse, pipeline.Error }{
        .{ .function, error.NoSpecialization },
        .{ .pipeline, error.PipelineBuild },
        .{ .simd_width, error.SimdWidth },
    };
    for (cases) |case| {
        recorder.refuse = case[0];
        try t.expectError(case[1], bank.get(rich));
        try t.expectEqual(@as(usize, 1), recorder.live);
    }
    recorder.refuse = .nothing;
    try t.expectError(error.UnsupportedGroup, bank.get(.{ .quant = .affine4, .group = 48 }));
    _ = try bank.get(rich);
}

test "megakernel bank: a dispatch binds what the variant reads, and a missing buffer stops it first" {
    recorder.reset();
    var bank = try Bank.init(t.allocator, device);
    defer bank.deinit();
    const s: plan.Shape = .{ .k = 128, .n = 12, .rows = 5 };
    var slots: Bank.Slots = .initFill(null);
    for (std.enums.values(plan.Binding)) |b| if (b != .shape and b != .gain) {
        const index: usize = @backingInt(b);
        slots.set(b, .{ .buffer = .{ .id = index }, .offset = 2 * index });
    };
    try t.expectError(error.MissingBuffer, bank.encode(.{}, rich, s, slots));
    try t.expectEqual(@as(u32, 0), recorder.bound);
    try t.expectEqual(@as(usize, 0), recorder.pipelines);
    slots.set(.gain, .{ .buffer = .{ .id = 9 }, .offset = 18 });
    try bank.encode(.{}, rich, s, slots);
    var want: u32 = 0;
    for (std.enums.values(plan.Binding)) |b| {
        if (rich.binds(b)) want |= @as(u32, 1) << @intCast(@backingInt(b));
    }
    try t.expectEqual(want, recorder.bound);
    try t.expectEqual(s, recorder.sent);
    try t.expectEqual(recorder.Size.of(3, 2, 1), recorder.groups);
    try t.expectEqual(recorder.Size.of(32, 1, 1), recorder.threads);
}
