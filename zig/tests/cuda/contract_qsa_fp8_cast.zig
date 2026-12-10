//! The exact BF16-to-E4M3FN cast shared by Qwen4 query preparation and pooled-key writes.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const encoder = @import("contract_qsa_fp8_reference.zig");

fn depth(_: c.Shape) usize {
    return 0;
}

pub const Cast = struct {
    rig: @import("contract_rig.zig").Rig,
    f: cuda.Function,
    src: u64 = 0,
    dst: u64 = 0,
    n: usize = 0,

    const vt = g.hooks(Cast);

    pub fn init(gpu: @import("check.zig").Gpu, s: cuda.Stream, attn: cuda.Module) !Cast {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .f = try attn.function("fn_qsa_fp8_convert_test") };
    }

    pub fn kernel(self: *Cast) g.Kernel {
        return .{ .ctx = self, .vt = &vt, .spec = .{
            .name = "cuda Qwen4 QSA BF16 to E4M3FN",
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "preserve sign, overflow and infinities become E4M3FN NaN" },
            .tiles = .{ .{ .size = 8 }, .{}, .{} },
            .served = &.{ .{ .rows = 8, .n = 512, .k = 1 }, .{ .rows = 1, .n = 128, .k = 1 }, .{ .rows = 128, .n = 512, .k = 1 } },
        } };
    }

    pub fn prepare(self: *Cast, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 128 or (shape.n != 128 and shape.n != 512) or shape.k != 1) return false;
        self.rig.reset();
        self.n = shape.rows * shape.n;
        const words = try self.rig.gpu.gpa.alloc(u16, self.n);
        defer self.rig.gpu.gpa.free(words);
        for (words, 0..) |*v, i| v.* = @truncate(seed +% i);
        if (fill == .nonfinite) words[0..8].* = .{ 0x7fc1, 0xffc1, 0x7f80, 0xff80, 0x8000, 0, 0x3f80, 0xbf80 };
        self.src = try self.rig.input(std.mem.sliceAsBytes(words));
        self.dst = try self.rig.output(self.n);
        return true;
    }

    pub fn run(self: *Cast) !void {
        var args: cuda.Args = .{};
        args.add(self.src);
        args.add(self.dst);
        args.add(@as(c_int, @intCast(self.n)));
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast((self.n + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Cast) usize {
        return self.n;
    }

    pub fn reference(_: *Cast, _: []f64, _: []f64) !void {
        unreachable; // Raw bytes are checked against the independent E4M3FN codebook.
    }

    pub fn check(self: *Cast, _: g.Gate) !?[]const u8 {
        const input = try self.rig.inputBytes();
        encoder.expectBf16Encoding(input, try self.rig.outputBytes()) catch return "E4M3FN bytes differ";
        return null;
    }
};
