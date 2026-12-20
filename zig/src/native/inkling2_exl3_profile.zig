//! Chip-aware execution profile re-export and EXL3/Block-FP8 checkpoint detector for Inkling 2 Mini on Metal.
const std = @import("std");
const api = @import("engine_api");
const prof_mod = @import("../families/inkling2/metal_exl3/profile.zig");

pub const Profile = prof_mod.Profile;
pub const gib = prof_mod.gib;

/// True when `dir` is an Inkling 2 Mini EXL3 or Block-FP8 checkpoint.
pub fn shouldHandle(a: std.mem.Allocator, io: std.Io, dir: []const u8, o: api.Open) bool {
    _ = o;
    const markers = [_][]const u8{ "exl3-layer-00.safetensors", "dense-00001.safetensors" };
    for (markers) |name| {
        const path = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(path);
        if (std.Io.Dir.cwd().statFile(io, path, .{})) |_| return true else |_| {}
    }
    const ck_path = std.fs.path.join(a, &.{ dir, "checkpoint.json" }) catch return false;
    defer a.free(ck_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, ck_path, a, .limited(1 << 20))) |bytes| {
        defer a.free(bytes);
        if (std.mem.indexOf(u8, bytes, "inkling2-mini-exl3") != null or
            std.mem.indexOf(u8, bytes, "exl3_modules") != null or
            std.mem.indexOf(u8, bytes, "block-fp8-e4m3") != null) return true;
    } else |_| {}
    const cfg_path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(cfg_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20))) |bytes| {
        defer a.free(bytes);
        var parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return false;
        defer parsed.deinit();
        if (parsed.value == .object) {
            const root = parsed.value.object;
            const model_type = if (root.get("model_type")) |v| (if (v == .string) v.string else "") else "";
            if (!std.mem.eql(u8, model_type, "inkling2")) {
                if (root.get("quantization_config")) |qc| if (qc == .object) {
                    if (qc.object.get("quant_method")) |qm| {
                        if (qm == .string and std.ascii.eqlIgnoreCase(qm.string, "exl3")) return true;
                    }
                };
            }
        }
    } else |_| {}
    return false;
}

test "Profile splits portable Metal 3 defaults cleanly from M5 tensor-unit defaults and scales prompt_rows by RAM" {
    const bare = Profile.bare();
    try std.testing.expect(!bare.fast and !bare.units_v3 and !bare.attn_gqa3);
    try std.testing.expectEqual(@as(u32, 512), bare.prompt_rows);

    const portable = Profile.resolveForChip(true, false);
    try std.testing.expect(portable.fast and !portable.tensor_units);
    try std.testing.expectEqual(@as(u32, 4096), portable.prompt_rows);
    try std.testing.expect(portable.attn_gqa3 and portable.attn_gqa3_v2 and portable.attn_gqa3_v2_direct);
    try std.testing.expect(portable.df2_q4 and portable.df2_q4_head and portable.df2_fuse_ops and portable.df2_fast_hold);
    try std.testing.expect(portable.df2_tree and portable.exl3_rot_hoist and portable.units_const_cb);
    try std.testing.expect(!portable.prefill_attn_m5u and !portable.prefill_attn_w4 and !portable.exl3_prefill_w6 and !portable.units_v3);

    const m5 = Profile.resolveForChip(true, true);
    try std.testing.expect(m5.fast and m5.tensor_units);
    try std.testing.expect(m5.prefill_attn_m5u and m5.prefill_attn_w4 and m5.exl3_prefill_w6 and m5.units_v3);
    try std.testing.expectEqual(@as(u32, 128), Profile.resolve(true, false, 16 * gib).prompt_rows);
    try std.testing.expectEqual(@as(u32, 512), Profile.resolve(true, true, 24 * gib).prompt_rows);
    try std.testing.expectEqual(@as(u32, 4096), Profile.resolve(true, true, 36 * gib).prompt_rows);
    try std.testing.expectEqual(@as(u32, 4096), Profile.resolve(true, true, 96 * gib).prompt_rows);
}

test "shouldHandle ignores --loops on non-EXL3 checkpoints and detects EXL3 Mini config.json without Small" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);

    // Non-EXL3 directory must return false even when --loops is set.
    try tmp.dir.createDirPath(io, "plain_mini");
    try tmp.dir.writeFile(io, .{ .sub_path = "plain_mini/config.json", .data = "{\"model_type\":\"inkling2_loop\",\"quantization_config\":{\"quant_method\":\"modelopt\"}}" });
    const plain = try std.fs.path.join(a, &.{ root, "plain_mini" });
    try std.testing.expect(!shouldHandle(a, io, plain, .{ .dir = plain, .model_type = "inkling2_loop", .loops = 2 }));

    // EXL3 Mini config.json routes to inkling2_exl3 even without checkpoint.json.
    try tmp.dir.createDirPath(io, "exl3_mini");
    try tmp.dir.writeFile(io, .{ .sub_path = "exl3_mini/config.json", .data = "{\"model_type\":\"inkling2_loop\",\"quantization_config\":{\"quant_method\":\"exl3\",\"format\":\"inkling2-mini-exl3-v2\"}}" });
    const mini = try std.fs.path.join(a, &.{ root, "exl3_mini" });
    try std.testing.expect(shouldHandle(a, io, mini, .{ .dir = mini, .model_type = "inkling2_loop" }));

    // EXL3 Small config.json must NOT be captured by Mini EXL3 opener.
    try tmp.dir.createDirPath(io, "exl3_small");
    try tmp.dir.writeFile(io, .{ .sub_path = "exl3_small/config.json", .data = "{\"model_type\":\"inkling2\",\"quantization_config\":{\"quant_method\":\"exl3\"}}" });
    const small = try std.fs.path.join(a, &.{ root, "exl3_small" });
    try std.testing.expect(!shouldHandle(a, io, small, .{ .dir = small, .model_type = "inkling2" }));
}
