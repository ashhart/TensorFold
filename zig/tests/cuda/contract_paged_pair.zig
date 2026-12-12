//! Byte gate for the paired G6 prompt chunk kernel against the unchanged segmented chunk and merge.
const std = @import("std");
const cuda = @import("cuda");
const contract = @import("core").contract;
const check = @import("check.zig");
const paged = @import("contract_paged_attn.zig");

const controls = struct {
    const bytes align(16) = @embedFile("fatbin_contract_controls").*;
};

const Case = struct { rows: usize, k: usize, hk: usize = 8, fill: contract.gates.Fill = .random };
const cases = [_]Case{
    .{ .rows = 1, .k = 0, .hk = 2 },
    .{ .rows = 3, .k = 0 },
    .{ .rows = 2, .k = 63, .fill = .nonfinite },
    .{ .rows = 5, .k = 511, .fill = .nonfinite },
    .{ .rows = 4, .k = 2046 },
    .{ .rows = 65, .k = 1984, .hk = 2 },
    .{ .rows = 64, .k = 1984 },
    .{ .rows = 129, .k = 8063 },
    .{ .rows = 4, .k = 8128, .fill = .stress },
};

const Buffer = enum { po, pm, pl, out, xs };
const names = std.enums.values(Buffer);

fn launch(x: *paged.Paged, comptime pair: bool, fns: [2]cuda.Function, sizes: [names.len]usize) !void {
    inline for (names, sizes) |name, size| {
        @field(x.dev, @tagName(name)) = try x.rig.scratch(size);
    }
    try x.decode(pair, fns, x.promptSegments(), x.shape.rows, x.dev.q, x.dev.out);
}

pub fn compare(gpu: check.Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var image = try cuda.Module.load(gpu.d, cuda.kernels.nemotron_attention);
    defer image.unload();
    var ctl = try cuda.Module.load(gpu.d, &controls.bytes);
    defer ctl.unload();
    const merge = try image.function("tf_nemo_attn_merge_segs");
    const serial = [2]cuda.Function{ try image.function("tf_nemo_attn_chunk_segs"), merge };
    const pair = [2]cuda.Function{ try image.function("tf_paged_attn_prompt_pair_reuse_128_g6"), merge };
    const shifted = [2]cuda.Function{ try ctl.function("tf_ctl_paged_attn_prompt_pair_128_g6"), merge };

    for (cases) |fixture| {
        const h = fixture.hk * 6;
        const shape: contract.spec.Shape = .{ .rows = fixture.rows, .n = h, .k = fixture.k };
        var x: paged.Paged = .{
            .rig = .{ .gpu = gpu, .s = stream },
            .f = .{ .name = "G6 paired prompt", .h = h, .hk = fixture.hk, .d = 128, .form = .{
                .prompt = .{ .sym = "", .rows = 64, .smem = 0 },
            }, .served = &.{shape} },
            .fns = serial,
        };
        defer x.deinit();
        if (!try x.prepare(shape, fixture.fill, 0x4e423433)) return error.BadShape;
        if (fixture.fill == .nonfinite) try x.plantFuture();

        const partials = x.nch * shape.rows * h;
        const sizes = [names.len]usize{ partials * 128 * 4, partials * 4, partials * 4, x.count() * 2, x.count() / 64 * 4 };
        var wanted: [names.len]?[]u8 = @splat(null);
        defer for (wanted) |bytes| if (bytes) |b| gpu.gpa.free(b);
        try launch(&x, false, serial, sizes);
        inline for (names, sizes, &wanted) |name, size, *bytes| {
            bytes.* = try gpu.gpa.dupe(u8, try x.rig.bytes(@field(x.dev, @tagName(name)), size));
        }
        try launch(&x, true, pair, sizes);
        inline for (names, sizes, wanted) |name, size, bytes| {
            try check.sameBytes(@tagName(name), try x.rig.bytes(@field(x.dev, @tagName(name)), size), bytes.?);
        }
        if (fixture.rows == 3) {
            try launch(&x, true, shifted, sizes);
            inline for (.{ Buffer.po, Buffer.out }) |name| {
                const id = @backingInt(name);
                const data = try x.rig.bytes(@field(x.dev, @tagName(name)), sizes[id]);
                if (std.mem.eql(u8, data, wanted[id].?)) return error.PairedAttentionControlMissed;
            }
            std.log.info("RED shifted V lane changes PO and output", .{});
        }
        if (!try x.rig.intact()) return error.AttentionGuardCorrupted;
        std.log.info("PASS G6 {d}/{d}, start {d}, rows {d}, {t}: PO/PM/PL, output and XS match bytes", .{
            h, fixture.hk, fixture.k, fixture.rows, fixture.fill,
        });
    }
    std.log.info("SUMMARY G6 paired prompt: {d} byte-exact shapes, 1 control red", .{cases.len});
}
