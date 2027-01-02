//! Specializes the megakernel: one library from one source, and one pipeline for each variant a caller asks for.
const std = @import("std");
const plan = @import("variant.zig");
const Variant = plan.Variant;

pub const source = @embedFile("mega.metal");
pub const entry = "tf_fluid_mega";

/// MTLDataTypeUInt: every function constant is a `uint`.
const uint_type: usize = 33;
/// Lanes in a SIMD-group, and threads in a threadgroup: the shader's reduction tree is written for exactly 32.
const lanes = 32;

pub const Error = plan.Refusal || error{ LibraryLoad, NoSpecialization, PipelineBuild, SimdWidth, OutOfMemory };

/// One device's pipelines over the runtime `mtl` (`metal`, or the host tests' recorder), for one thread.
pub fn Bank(comptime mtl: type) type {
    return struct {
        const Self = @This();
        const objc = mtl.objc;
        const Id = objc.Id;

        /// A buffer and the byte its data starts at.
        pub const Slot = struct { buffer: mtl.Buffer, offset: usize = 0 };
        /// A dispatch's buffers. `encode` writes `shape` itself and ignores a slot the variant does not bind.
        pub const Slots = std.EnumArray(plan.Binding, ?Slot);

        gpa: std.mem.Allocator,
        device: mtl.Device,
        library: mtl.Library,
        made: std.AutoHashMapUnmanaged([8]u32, mtl.Pipeline) = .empty,

        /// Compiles the source once, with safe math and precise functions, for every variant to come.
        pub fn init(gpa: std.mem.Allocator, device: mtl.Device) Error!Self {
            const library = mtl.Library.fromSource(device, source, mtl.CompileOptions.mlxPrecise()) catch
                return error.LibraryLoad;
            return .{ .gpa = gpa, .device = device, .library = library };
        }

        pub fn deinit(self: *Self) void {
            var pipelines = self.made.valueIterator();
            while (pipelines.next()) |p| p.deinit();
            self.made.deinit(self.gpa);
            self.library.deinit();
        }

        /// The pipeline of `v`: specialized the first time it is asked for, then kept until `deinit`.
        pub fn get(self: *Self, v: Variant) Error!mtl.Pipeline {
            try v.check();
            const key = v.constants();
            if (self.made.get(key)) |kept| return kept;
            try self.made.ensureUnusedCapacity(self.gpa, 1);
            const made = try self.specialize(v);
            self.made.putAssumeCapacity(key, made);
            return made;
        }

        fn specialize(self: *Self, v: Variant) Error!mtl.Pipeline {
            var buf: [128]u8 = undefined;
            const label = v.label(&buf);
            const function = try self.constantFunction(v, label);
            defer objc.release(function);
            const desc = create("MTLComputePipelineDescriptor");
            defer objc.release(desc);
            const title = objc.string(label);
            defer objc.release(title);
            objc.msg(void, desc, "setLabel:", .{title});
            objc.msg(void, desc, "setComputeFunction:", .{function});
            objc.msg(void, desc, "setThreadGroupSizeIsMultipleOfThreadExecutionWidth:", .{true});
            var err: ?Id = null;
            const selector = "newComputePipelineStateWithDescriptor:options:reflection:error:";
            const no_options: usize = 0;
            const no_reflection: ?*anyopaque = null;
            const id = objc.msg(?Id, self.device.id, selector, .{ desc, no_options, no_reflection, &err }) orelse
                return refuse(error.PipelineBuild, label, err);
            const made: mtl.Pipeline = .{ .id = id };
            errdefer made.deinit();
            if (made.simdWidth() != lanes or made.maxThreads() < lanes) return error.SimdWidth;
            mtl.built.reportPipeline(label, false);
            return made;
        }

        /// The kernel with its eight constants set. Metal ignores an index the shader does not declare, silently.
        fn constantFunction(self: *Self, v: Variant, label: []const u8) Error!Id {
            const values = create("MTLFunctionConstantValues");
            defer objc.release(values);
            const words = v.constants();
            for (&words, 0..) |*word, index|
                objc.msg(void, values, "setConstantValue:type:atIndex:", .{ word, uint_type, index });
            const name = objc.string(entry);
            defer objc.release(name);
            var err: ?Id = null;
            const selector = "newFunctionWithName:constantValues:error:";
            return objc.msg(?Id, self.library.id, selector, .{ name, values, &err }) orelse
                return refuse(error.NoSpecialization, label, err);
        }

        fn create(comptime name: [:0]const u8) Id {
            return objc.msg(Id, objc.msg(Id, objc.class(name), "alloc", .{}), "init", .{});
        }

        fn refuse(why: Error, label: []const u8, err: ?Id) Error {
            if (!@import("builtin").is_test) std.log.err("{s}: {s}", .{ label, objc.errorText(err) });
            return why;
        }

        /// One dispatch of `v` at `s`; a shape or a missing buffer is refused before anything reaches the encoder.
        pub fn encode(self: *Self, enc: mtl.ComputeEncoder, v: Variant, s: plan.Shape, slots: Slots) Error!void {
            try s.check(v);
            for (std.enums.values(plan.Binding)) |b|
                if (b != .shape and v.binds(b) and slots.get(b) == null) return error.MissingBuffer;
            enc.setPipeline(try self.get(v));
            for (std.enums.values(plan.Binding)) |b| if (b != .shape and v.binds(b)) {
                const slot = slots.get(b).?;
                enc.setBuffer(slot.buffer, slot.offset, @backingInt(b));
            };
            enc.setValue(s, @backingInt(plan.Binding.shape));
            const grid = s.grid(v);
            enc.dispatchGroups(mtl.Size.of(grid[0], grid[1], 1), mtl.Size.of(lanes, 1, 1));
        }
    };
}
