//! Staged prep Cases use the staged library, the engine's bindings, ring offsets, grid and thread reservation.
const std = @import("std");
const metal = @import("metal");
const family = @import("qwen4").family;
const ct = @import("contract");
const common = family.qsa_stage_contract;
const stage = family.metal_attention_stage;
const Pipe = struct {
    pipe: metal.Pipeline,
    control: common.Control,
    fn open(a: std.mem.Allocator, device: metal.Device, control: common.Control) !Pipe {
        const source = try stage.source(a, common.reference.geometry);
        defer a.free(source);
        const text = try family.qsa_control_source.stage(a, source, control);
        defer a.free(text);
        const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try metal.Pipeline.init(device, lib, stage.name, false);
        errdefer pipe.deinit();
        if (pipe.maxThreads() < stage.threads or pipe.simdWidth() != 32) return error.Qwen4AttentionThreads;
        return .{ .pipe = pipe, .control = control };
    }
};
const Backend = struct {
    pub const name = "metal";
    pub const Rig = @import("rig.zig").Rig;
    pub const served: []const ct.spec.Shape = &.{ .{ .rows = 1, .n = 24, .k = 4 }, .{ .rows = 128, .n = 24, .k = 4 } };
    pipe: *Pipe,
    input: [6]@import("rig.zig").Ref = undefined,
    output: [5]@import("rig.zig").Ref = undefined,
    launched: [4]usize = @splat(0),
    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture) !void {
        for (f.norm.inputs[0..6], 0..) |bytes, i| b.input[i] = try r.input(bytes);
        for (std.enums.values(common.Part)) |part| {
            const n = 2 * common.elements(part, f.rows);
            b.output[@backingInt(part)] = if (part == f.part) try r.output(n) else try r.scratch(n);
        }
        for (std.mem.bytesAsSlice(u16, r.bytes(b.output[@backingInt(f.part)], 2 * f.want.len))) |*v| v.* = common.sentinel;
    }
    pub fn launch(b: *@This(), r: *Rig, f: common.Fixture, _: common.Control, repeat: u32) !void {
        const pass = r.begin();
        const e = pass.e;
        e.setPipeline(b.pipe.pipe);
        if (b.pipe.control == .repeat) family.metal_control.bind(e, repeat);
        const eps: f32 = 1e-6;
        for ([_]usize{ 0, 4, 1, 2, 3, 5 }, [_]usize{ 0, 1, 2, 3, 4, 6 }) |from, to| e.setBuffer(b.input[from].buf, b.input[from].off, to);
        e.setBytes(std.mem.asBytes(&eps), 5);
        for (std.enums.values(common.Part), [_]usize{ 7, 8, 9, 10, 11 }) |part, to| {
            const ref = b.output[@backingInt(part)];
            e.setBuffer(ref.buf, ref.off + common.offset(part), to);
        }
        const l = common.launch(f.rows);
        e.dispatchGroups(metal.Size.of(l[0], l[1], l[2]), metal.Size.of(l[3], 1, 1));
        e.barrier();
        try r.finish(pass);
        b.launched = l;
    }
};
pub const Case = common.Case(ct, Backend);
pub const Suite = struct {
    a: std.mem.Allocator,
    pipes: [5]Pipe = undefined,
    opened: usize = 0,
    cases: [23]Case = undefined,
    made: usize = 0,
    pub fn create(a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, out: *std.ArrayList(ct.gates.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (std.enums.values(common.Control)) |control| {
            s.pipes[s.opened] = try Pipe.open(a, device, control);
            const pipe = &s.pipes[s.opened];
            s.opened += 1;
            for (std.enums.values(common.Part)) |part| {
                if (control == .sums and Case.copies(part)) continue;
                const case = &s.cases[s.made];
                case.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .pipe = pipe }, .part = part, .control = control };
                s.made += 1;
                const kernel = case.kernel();
                if (only) |needle| if (std.mem.indexOf(u8, kernel.spec.name, needle) == null) continue;
                try out.append(a, kernel);
            }
        }
        return s;
    }
    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*case| case.deinit();
        for (s.pipes[0..s.opened]) |*pipe| pipe.pipe.deinit();
        const a = s.a;
        a.destroy(s);
    }
};
