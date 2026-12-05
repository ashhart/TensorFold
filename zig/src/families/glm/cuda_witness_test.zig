//! The GLM witness path's admission, expert width and rank agreement, with no GPU.
const std = @import("std");
const w = @import("cuda_witness.zig");
const config = @import("config.zig");

const flash: config.Config = .{ .exl3 = true };

test "execution witness: GLM-5.3-Flash EXL3 4-bit at 2, 4 and 8 ranks without drafting takes its path" {
    try std.testing.expectEqualStrings("glm5_3-flash/cuda/tp2/exl3-4bpw/text", w.pathOf(flash, 4, 2, false).?);
    try std.testing.expectEqualStrings("glm5_3-flash/cuda/tp4/exl3-4bpw/text", w.pathOf(flash, 4, 4, false).?);
    try std.testing.expectEqualStrings("glm5_3-flash/cuda/tp8/exl3-4bpw/text", w.pathOf(flash, 4, 8, false).?);
}

test "execution witness: GLM drafting, another width, world, format, thin backbone or full GLM-5.3 takes no path" {
    try std.testing.expect(w.pathOf(flash, 4, 2, true) == null);
    try std.testing.expect(w.pathOf(flash, 3, 2, false) == null);
    try std.testing.expect(w.pathOf(flash, null, 2, false) == null);
    for ([_]usize{ 1, 3, 16 }) |world| try std.testing.expect(w.pathOf(flash, 4, world, false) == null);
    var nvfp4 = flash;
    nvfp4.exl3 = false;
    try std.testing.expect(w.pathOf(nvfp4, 4, 2, false) == null);
    var thin = flash;
    thin.run = 4;
    try std.testing.expect(w.pathOf(thin, 4, 2, false) == null);
    var dsa = flash;
    dsa.dsa = true;
    try std.testing.expect(w.pathOf(dsa, 4, 2, false) == null);
    var wide = flash;
    wide.hidden = 6144;
    try std.testing.expect(w.pathOf(wide, 4, 2, false) == null);
}

test "execution witness: GLM's expert width is config.json's whole mcg bits, never an average" {
    const a = std.testing.allocator;
    const tr3 = "{\"model_type\":\"glm5_next\",\"quantization_config\":{\"bits\":4,\"codebook\":\"mcg\",\"head_bits\":16,\"quant_method\":\"exl3\"}}";
    try std.testing.expectEqual(@as(?u32, 4), w.uniformBits(a, tr3));
    const nested = "{\"text_config\":{\"quantization_config\":{\"bits\":4,\"codebook\":\"mcg\",\"quant_method\":\"exl3\"}}}";
    try std.testing.expectEqual(@as(?u32, 4), w.uniformBits(a, nested));
    for ([_][]const u8{
        "{\"quantization_config\":{\"bits\":4,\"avg_bits\":4.05,\"codebook\":\"mcg\",\"quant_method\":\"exl3\"}}",
        "{\"quantization_config\":{\"bits\":4,\"codebook\":\"mul1\",\"quant_method\":\"exl3\"}}",
        "{\"quantization_config\":{\"bits\":3.5,\"codebook\":\"mcg\",\"quant_method\":\"exl3\"}}",
        "{\"quantization_config\":{\"codebook\":\"mcg\",\"quant_method\":\"exl3\"}}",
        "{}",
        "not json",
    }) |text| try std.testing.expectEqual(@as(?u32, null), w.uniformBits(a, text));
}

fn peer(boot: u8, dir: u8, kernels: u8, device: u8) w.Peer {
    return .{ .boot = @splat(boot), .dir = @splat(dir), .kernels = @splat(kernels), .device = @splat(device), .capability = 120, .driver = 13000, .sms = 188 };
}

test "execution witness: GLM ranks agree only on rank 0's host, folder and kernels; the digest binds every rank's GPU" {
    const same = [_]w.Peer{ peer(1, 2, 0, 3), peer(1, 2, 0, 3) };
    const d = w.agree(&same).?;
    try std.testing.expect(w.agree(&[_]w.Peer{ peer(1, 2, 0, 3), peer(9, 2, 0, 3) }) == null); // another host
    try std.testing.expect(w.agree(&[_]w.Peer{ peer(1, 2, 0, 3), peer(1, 9, 0, 3) }) == null); // another folder
    try std.testing.expect(w.agree(&[_]w.Peer{ peer(1, 2, 0, 3), peer(1, 2, 7, 3) }) == null); // another captured set
    try std.testing.expect(w.agree(&[_]w.Peer{ peer(0, 2, 0, 3), peer(0, 2, 0, 3) }) == null); // boot unread
    try std.testing.expect(w.agree(&[_]w.Peer{ peer(1, 0, 0, 3), peer(1, 0, 0, 3) }) == null); // folder unresolved
    try std.testing.expect(w.agree(&.{}) == null);
    var other = same;
    other[1].device = @splat(4);
    try std.testing.expect(!std.mem.eql(u8, &d, &w.agree(&other).?));
    other = same;
    other[1].driver = 13010;
    try std.testing.expect(!std.mem.eql(u8, &d, &w.agree(&other).?));
    const f = w.facts(d, 2, 4);
    try std.testing.expectEqual(@as(u64, 2), f[4]);
    try std.testing.expectEqual(@as(u64, 4), f[5]);
}

const Open = struct {
    execution_witness: bool = true,
    rank: u32 = 0,
    drafts: bool = false,
    vision: ?u32 = null,
    drafter: ?[]const u8 = null,
    glp: ?[]const u8 = null,
    slide: bool = false,
    record: ?[]const u8 = null,
    learn: ?[]const u8 = null,
    recall: bool = false,
    mtp_drafts: ?u32 = null,
};

test "execution witness: GLM opens a witness on rank 0 only, its drafting judged after the load" {
    try std.testing.expect(w.wanted(Open{}));
    try std.testing.expect(!w.wanted(Open{ .execution_witness = false }));
    try std.testing.expect(!w.wanted(Open{ .rank = 1 }));
    try std.testing.expect(w.wanted(Open{ .drafts = true })); // drafting is checked after the load (feature_excluded)
    try std.testing.expect(!w.wanted(Open{ .drafter = "d" }));
    try std.testing.expect(!w.wanted(Open{ .vision = 1 }));
    try std.testing.expect(!w.wanted(Open{ .glp = "g" }));
    try std.testing.expect(!w.wanted(Open{ .slide = true }));
    try std.testing.expect(!w.wanted(Open{ .record = "r" }));
    try std.testing.expect(!w.wanted(Open{ .learn = "l" }));
    try std.testing.expect(!w.wanted(Open{ .recall = true }));
    try std.testing.expect(!w.wanted(Open{ .mtp_drafts = 2 }));
}
