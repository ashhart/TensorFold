//! Nanbeige4.3-3B INT4: every packed projection expanded by the shared reader against a BF16 reference checkpoint.
const std = @import("std");
const core = @import("core");
const check = @import("check.zig");
const family = @import("nanbeige43_cuda");

const pq = core.quant.pack_quantized;

const projections = [_][]const u8{
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj",    "mlp.up_proj",      "mlp.down_proj",
};
const shapes = [_][2]usize{
    .{ 6144, 3072 },  .{ 1024, 3072 },  .{ 1024, 3072 },  .{ 3072, 6144 },
    .{ 10752, 3072 }, .{ 10752, 3072 }, .{ 3072, 10752 },
};

/// Modules whose expansion differs from the reference's bytes, by each plant; `none` must stay 0.
const Count = struct { none: usize = 0, field_order: usize = 0, zeros_transposed: usize = 0, twos_complement: usize = 0 };

/// tf-cuda-test nanbeige43-decode INT4_DIR REF_DIR: REF_DIR holds `{module}.weight` BF16 decoded outside TensorFold.
pub fn run(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len != 2) {
        std.debug.print("usage: tf-cuda-test nanbeige43-decode INT4_DIR REF_DIR\n", .{});
        return error.MissingArgument;
    }
    const a = gpu.gpa;
    const path = try std.fs.path.join(a, &.{ args[0], "config.json" });
    defer a.free(path);
    const json = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, a, .limited(1 << 20));
    defer a.free(json);
    // Nanbeige's own admission, as the loader reads it; a control that cannot fail is refused below
    var why: pq.Why = .{};
    var storage = try family.admission.admit(a, json, &why);
    defer storage.deinit();
    if (storage != .pack_quantized) return error.NotPackQuantized;
    try plantedAllSymmetric(a, json);
    var q = try core.Checkpoint.openModel(a, gpu.io, args[0]);
    defer q.close();
    var ref = try core.Checkpoint.openModel(a, gpu.io, args[1]);
    defer ref.close();
    const out = try a.alloc(u16, 10752 * 3072);
    defer a.free(out);
    var n = Count{};
    var by_bits = [2]usize{ 0, 0 };
    var modules: usize = 0;
    for (0..22) |layer| for (projections, shapes) |part, shape| {
        var name: [96]u8 = undefined;
        const module = try std.fmt.bufPrint(&name, "model.layers.{d}.{s}", .{ layer, part });
        const scheme = storage.schemeOf(module) orelse return error.ModuleNotQuantized;
        const h = pq.read(&q, module, scheme, shape[0], shape[1], &why) catch |err| {
            std.log.err("{s}", .{why.text()});
            return err;
        };
        var wname: [112]u8 = undefined;
        const want = try ref.expect(try std.fmt.bufPrint(&wname, "{s}.weight", .{module}), .bf16, &shape);
        const got = out[0 .. shape[0] * shape[1]];
        inline for (.{ "none", "field_order", "zeros_transposed", "twos_complement" }) |f| {
            try pq.expandPlanted(h, @field(pq.Plant, f), got);
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(got), want.bytes)) @field(n, f) += 1;
        }
        by_bits[@intFromBool(scheme.bits == 8)] += 1;
        modules += 1;
    };
    const asym = by_bits[0];
    // the published split, so the zero-point control's denominator is the release's, not whatever the input holds
    if (!published(asym, by_bits[1])) {
        std.log.err("decode: {d} int4 g32 and {d} int8 g128 projections, the release has 121 and 33", .{ asym, by_bits[1] });
        return error.UnpublishedSplit;
    }
    std.debug.print("decode: {d} modules ({d} int4 g32 asymmetric, {d} int8 g128 symmetric)\n", .{ modules, asym, by_bits[1] });
    std.debug.print("SUMMARY decode: {d}/{d} bit-identical to the reference; plants differ: field_order {d}/{d}, " ++
        "zeros_transposed {d}/{d} (int4), twos_complement {d}/{d}\n", .{
        modules - n.none,  modules, n.field_order, modules, n.zeros_transposed, asym,
        n.twos_complement, modules,
    });
    if (n.none != 0 or n.field_order != modules or n.zeros_transposed != asym or n.twos_complement != modules)
        return error.DecodeMismatch;
}

fn published(int4: usize, int8: usize) bool {
    return int4 == 121 and int8 == 33;
}

/// Control: the release with every group symmetric must not reach the byte gate (admission refuses it, and an
/// all-int8 split fails `published`).
fn plantedAllSymmetric(a: std.mem.Allocator, json: []const u8) !void {
    const sym = try std.mem.replaceOwned(u8, a, json, "\"symmetric\": false", "\"symmetric\": true");
    defer a.free(sym);
    if (std.mem.eql(u8, sym, json)) return error.PlantNotApplied;
    var why: pq.Why = .{};
    if (family.admission.admit(a, sym, &why)) |st| {
        var s = st;
        s.deinit();
        return error.AllSymmetricAdmitted;
    } else |err| std.debug.print("RED plant all_symmetric: admission refuses it ({t}: {s})\n", .{ err, why.text() });
    if (published(0, 154)) return error.AllSymmetricSplitAccepted;
    std.debug.print("RED plant all_symmetric: a 0 int4 / 154 int8 split fails the published-split check\n", .{});
}
