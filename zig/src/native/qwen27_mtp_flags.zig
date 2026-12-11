//! --mtp-drafts and --mtp-confidence on a Mac: Qwen3.8-27B's MTP head, opt-in, exclusive with DFlash2.
const std = @import("std");

/// Drafts a chain holds at most: a verify window's rows less the pending token.
pub const max_drafts = 15;

/// Why the flags are refused for this checkpoint (`target`: Qwen3.8-27B), or null.
pub fn refusal(drafts: ?u32, confidence: ?f64, drafter: bool, target: bool) ?[]const u8 {
    if (drafts == null and confidence == null) return null;
    if (!target) return "--mtp-drafts and --mtp-confidence draft with Qwen3.8-27B's MTP head on a Mac; serve this checkpoint without them";
    if (confidence) |c| if (!(c >= 0 and c <= 1)) return "--mtp-confidence must be from 0 to 1";
    const n = drafts orelse return "--mtp-confidence stops the MTP head's chains, which --mtp-drafts N turns on: serve with both or neither";
    if (n > max_drafts) return std.fmt.comptimePrint("--mtp-drafts: Qwen3.8-27B on a Mac drafts at most {d} a round", .{max_drafts});
    if (n > 0 and drafter) return "--mtp-drafts drafts with the MTP head, and --drafter with DFlash2: serve with one of them";
    return null;
}

/// Why the MTP head is refused on this Mac: an M5's tensor units, or K/V pages its chained rows do not cover.
pub fn deviceRefusal(drafts: ?u32, tensor_units: bool, pages: bool) ?Refused {
    return releaseDeviceRefusal(drafts, tensor_units, pages, false);
}
pub fn releaseDeviceRefusal(drafts: ?u32, tensor_units: bool, pages: bool, exlr8: bool) ?Refused {
    if ((drafts orelse 0) == 0) return null;
    if (tensor_units and !exlr8) return .{ .err = error.MtpOnTensorUnits, .why = "--mtp-drafts: the MTP head drafts on Macs without tensor units (M1 to M4); an M5 serves Qwen3.8-27B with DFlash2 or plain rounds" };
    if (pages) return .{ .err = error.MtpWithKvPages, .why = "--mtp-drafts: the MTP head's chained rows do not take K/V pages yet; unset TF_QWEN27_METAL_KV_PAGES or serve without --mtp-drafts" };
    return null;
}
pub const Refused = struct { err: anyerror, why: []const u8 };

/// Pre-open EXLR8 refusals: --variant needs a manifest, --myelin has no slots, MTP must qualify.
pub fn exlr8Precheck(variant: ?[]const u8, exlr8: bool, myelin_on: bool, drafts: ?u32, pages: bool) ?Refused {
    if (variant != null and !exlr8) return .{ .err = error.QwenExlr8Variant, .why = "--variant picks a Kindling AI EXLR8 manifest, and this checkpoint has none: serve without it" };
    if (!exlr8) return null;
    if (myelin_on) return .{ .err = error.QwenExlr8Myelin, .why = "EXLR8: --myelin has no qualified EXLR8 projection slots" };
    return releaseDeviceRefusal(drafts, false, pages, true);
}

/// The one wording every YaRN load refusal carries.
pub const rope_why = "--rope-yarn / rope_parameters ({s}): YaRN requires valid factor and original_max_position_embeddings matching max_position_embeddings";

/// Why --drafter is refused before the target or the drafter loads.
pub fn drafterRefusal(a: std.mem.Allocator, dir: []const u8, drafter: []const u8, err: anyerror) ![]const u8 {
    if (err == error.DraftForAnotherTarget) return std.fmt.allocPrint(a, "--drafter {s} drafts for another target: its width, vocabulary or tapped layers do not fit {s} (DraftForAnotherTarget)", .{ drafter, dir });
    return std.fmt.allocPrint(a, "--drafter {s} is not a drafter the native Qwen engine serves for {s} ({s}): it takes DFlash2 or DSpine for Qwen3.8-27B, or a DFlash drafter made for this target", .{ drafter, dir, @errorName(err) });
}

/// The MTP head's device check, then its weights from `file` beside the checkpoint; `why` names a refusal.
pub fn openHead(model: anytype, io: std.Io, dir: []const u8, drafts: ?u32, pages: bool, file: []const u8, a: std.mem.Allocator, why: *[]const u8) !void {
    if (releaseDeviceRefusal(drafts, model.device.tensorUnits(), pages, model.weights.exlr8)) |r| {
        why.* = r.why;
        return r.err;
    }
    if ((drafts orelse 0) > 0) model.loadMtp(io, dir) catch |err| {
        if (err == error.MissingMtpFile) why.* = try std.fmt.allocPrint(a, "--mtp-drafts: Qwen3.8-27B's MTP head is read from {s} beside the checkpoint, and {s} has none", .{ file, dir });
        return err;
    };
}

/// Hashes the disk identity's mode words; the head's word joins only when it is on, as main keys the rest.
pub fn identityWords(w: *std.hash.Wyhash, words: []const u64, head: bool) void {
    w.update(std.mem.sliceAsBytes(words));
    if (head) w.update(std.mem.asBytes(&@as(u64, 1)));
}

test "qwen27 MTP flags: a server without the head keys disk states as main does, and one with it does not" {
    const words = [_]u64{ 0x5eed, 1, 0, 1, 0x9e37 };
    var main = std.hash.Wyhash.init(0x7132);
    main.update(std.mem.sliceAsBytes(&words));
    var off = std.hash.Wyhash.init(0x7132);
    identityWords(&off, &words, false);
    var on = std.hash.Wyhash.init(0x7132);
    identityWords(&on, &words, true);
    try std.testing.expectEqual(main.final(), off.final());
    try std.testing.expect(main.final() != on.final());
}

test "qwen27 MTP flags: the 27B takes them, each misuse is refused by name, and no flag changes nothing" {
    try std.testing.expect(refusal(null, null, true, false) == null);
    try std.testing.expect(refusal(3, null, false, true) == null);
    try std.testing.expect(refusal(3, 0.4, false, true) == null);
    try std.testing.expect(refusal(0, null, true, true) == null); // 0 turns the head off, so DFlash2 may draft
    try std.testing.expect(refusal(max_drafts, 1, false, true) == null);
    try std.testing.expectStringStartsWith(refusal(3, null, false, false).?, "--mtp-drafts and --mtp-confidence draft with Qwen3.8-27B's");
    try std.testing.expectStringStartsWith(refusal(null, 0.5, false, true).?, "--mtp-confidence stops");
    try std.testing.expectStringStartsWith(refusal(3, 1.5, false, true).?, "--mtp-confidence must be");
    try std.testing.expectStringStartsWith(refusal(3, std.math.nan(f64), false, true).?, "--mtp-confidence must be");
    try std.testing.expectStringStartsWith(refusal(max_drafts + 1, null, false, true).?, "--mtp-drafts: Qwen3.8-27B on a Mac drafts at most 15");
    try std.testing.expectStringStartsWith(refusal(2, null, true, true).?, "--mtp-drafts drafts with the MTP head, and --drafter");
}

test "qwen27 MTP flags: the head is refused by name on an M5 and with K/V pages, and taken otherwise" {
    try std.testing.expect(deviceRefusal(null, true, true) == null);
    try std.testing.expect(deviceRefusal(0, true, true) == null); // 0 turns the head off
    try std.testing.expect(deviceRefusal(3, false, false) == null);
    const m5 = deviceRefusal(3, true, false).?;
    try std.testing.expectEqual(error.MtpOnTensorUnits, m5.err);
    try std.testing.expectStringStartsWith(m5.why, "--mtp-drafts: the MTP head drafts on Macs without tensor units");
    const paged = deviceRefusal(3, false, true).?;
    try std.testing.expectEqual(error.MtpWithKvPages, paged.err);
    try std.testing.expect(std.mem.indexOf(u8, paged.why, "TF_QWEN27_METAL_KV_PAGES") != null);
}

test "qwen27 MTP flags: raw EXLR8 BF16 projections admit tensor units but keep the paged-state refusal" {
    try std.testing.expect(releaseDeviceRefusal(3, true, false, true) == null);
    try std.testing.expect(releaseDeviceRefusal(3, true, false, false) != null);
    try std.testing.expectEqual(error.MtpWithKvPages, releaseDeviceRefusal(3, true, true, true).?.err);
    try std.testing.expect(exlr8Precheck("m", true, false, null, false) == null);
    try std.testing.expect(exlr8Precheck(null, false, false, null, false) == null);
    try std.testing.expectEqual(error.QwenExlr8Variant, exlr8Precheck("m", false, false, null, false).?.err);
    try std.testing.expectEqual(error.QwenExlr8Myelin, exlr8Precheck(null, true, true, null, false).?.err);
}
