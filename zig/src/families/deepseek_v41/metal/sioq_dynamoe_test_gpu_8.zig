const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ks = @import("kernel_sources");
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;
const host = @import("dsv41");
const sioq_math = host.sioq_v098_math;
const e8m0_lut = @import("e8m0_lut.zig");
const dm_mod = @import("sioq_dynamoe.zig");
const meta = dm_mod.meta;
const cfg = dm_mod.cfg;
const DynaMoE = dm_mod.DynaMoE;
const validateColdShardHeader = dm_mod.validateColdShardHeader;
const validateHiHeaderFd = dm_mod.validateHiHeaderFd;
const parseMixedExpertAux = dm_mod.parseMixedExpertAux;
const fillSigns = dm_mod.fillSigns;
const fillCptLut12 = dm_mod.fillCptLut12;
const fillCptLut12I8 = dm_mod.fillCptLut12I8;
const fillCptLut12Fp8 = dm_mod.fillCptLut12Fp8;
const cptFp8ToF32 = dm_mod.cptFp8ToF32;
const cptEvalFp8F32 = dm_mod.cptEvalFp8F32;
const CPT_LUT_FP8_E4M3 = dm_mod.CPT_LUT_FP8_E4M3;
const computeAutoHotGib = dm_mod.computeAutoHotGib;
const parseHotGibStr = dm_mod.parseHotGibStr;
const selectCptNaxTiled = dm_mod.selectCptNaxTiled;
const isSupportedRateQ4 = dm_mod.isSupportedRateQ4;
const isSupportedMixedRateQ4 = dm_mod.isSupportedMixedRateQ4;
const expectedExpertDataBytes = dm_mod.expectedExpertDataBytes;
const expectedExpertScaleBytes = dm_mod.expectedExpertScaleBytes;
const slotPtrsFor = meta.slotPtrsFor;
const slotByteOffsetLut = meta.slotByteOffsetLut;
const poolBytesLut = meta.poolBytesLut;
const parseLayerAndProj = meta.parseLayerAndProj;
const computeHeaderCrc = meta.computeHeaderCrc;
const FwhtArgs = meta.FwhtArgs;
const UpArgs = meta.UpArgs;
const DownArgs = meta.DownArgs;
const TallyArgs = meta.TallyArgs;
const CombInvFwhtArgs = meta.CombInvFwhtArgs;
const InvFwhtYrArgs = meta.InvFwhtYrArgs;
const MixedExpertMeta = meta.MixedExpertMeta;
const SLOT_BYTES = meta.SLOT_BYTES;
const OFF_W1P = meta.OFF_W1P;
const OFF_W1S = meta.OFF_W1S;
const OFF_W3P = meta.OFF_W3P;
const OFF_W3S = meta.OFF_W3S;
const OFF_W2P = meta.OFF_W2P;
const OFF_W2S = meta.OFF_W2S;
const SIOQ_ROT_NONE = meta.SIOQ_ROT_NONE;
const SIOQ_ROT_H128 = meta.SIOQ_ROT_H128;
const posix_c = meta.posix_c;
const O_WRONLY_CREAT_TRUNC = meta.O_WRONLY_CREAT_TRUNC;
const O_RDONLY = meta.O_RDONLY;
const ExpertPtrs = @import("experts.zig").ExpertPtrs;
const CptNaxChoice = dm_mod.CptNaxChoice;
fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

test "dsv41 metal sioq_dynamoe validateHiHeaderFd shared-source accept and fail-closed reject" {
    const t = std.testing;
    const weights_sha: [32]u8 = @splat(0xAB);
    const source_sha: [32]u8 = @splat(0x5A);
    const zero_sha: [32]u8 = @splat(0);
    const bad_sha: [32]u8 = @splat(0xCD);
    const fsz: usize = 65536 * 2;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const fname = "layer_00.sioqhi";
    var fbuf: [std.fs.max_path_bytes]u8 = undefined;
    const fpath_len = try std.Io.Dir.realPathFile(tmp.dir, t.io, ".", &fbuf);
    const full = try std.fmt.allocPrintSentinel(t.allocator, "{s}/{s}", .{ fbuf[0..fpath_len], fname }, 0);
    defer t.allocator.free(full);

    const writeHdr = struct {
        fn run(io: std.Io, dir: std.Io.Dir, name: []const u8, h_in: sioq_hi.HiCompanionHeader, size: usize) !void {
            var h = h_in;
            h.header_crc32 = 0;
            h.header_crc32 = sioq.crc32c(std.mem.asBytes(&h), 0);
            const wf = try dir.createFile(io, name, .{ .truncate = true });
            defer wf.close(io);
            try wf.writeStreamingAll(io, std.mem.asBytes(&h));
            var z: [256]u8 = @splat(0);
            try wf.writePositionalAll(io, &z, size - z.len);
        }
    }.run;

    var hdr: sioq_hi.HiCompanionHeader = std.mem.zeroes(sioq_hi.HiCompanionHeader);
    hdr.magic = sioq_hi.HI_COMPANION_MAGIC;
    hdr.version_major = sioq_hi.HI_HEADER_VERSION;
    hdr.header_bytes = @sizeOf(sioq_hi.HiCompanionHeader);
    hdr.layout_abi = @backingInt(sioq.LayoutAbi.apple_nax);
    hdr.payload_align_bytes = sioq_hi.HI_ALIGN_UNIVERSAL;
    hdr.cold_tier = @backingInt(sioq.Tier.trellis_i8);
    hdr.hot_tier = @backingInt(sioq.Tier.mxfp4);
    hdr.companion_kind = @backingInt(sioq_hi.HiCompanionKind.full_replace);
    hdr.flags = sioq_hi.HI_FLAG_SEALED | sioq_hi.HI_FLAG_SHARED_SOURCE;
    hdr.num_model_layers = 1;
    hdr.num_moe_layers = 1;
    hdr.num_experts = 1;
    hdr.hidden_dim = 128;
    hdr.moe_inter_dim = 128;
    hdr.sub_n_cols = 128;
    hdr.file_bytes = fsz;
    hdr.payload_offset = 65536;
    hdr.up_bytes = 32768;
    hdr.dn_bytes = 32768;
    hdr.expert_stride = 65536;
    hdr.target_weights_sha256 = source_sha;

    try writeHdr(t.io, tmp.dir, fname, hdr, fsz);
    const fd = posix_c.open(full, O_RDONLY);
    try t.expect(fd >= 0);
    defer _ = posix_c.close(fd);

    // Accept FULL_REPLACE with matching non-zero source_sha (even when weights_sha differs)
    const parsed = try validateHiHeaderFd(fd, weights_sha, source_sha);
    try t.expect((parsed.flags & sioq_hi.HI_FLAG_SHARED_SOURCE) != 0);
    // Reject zero or mismatched source_sha
    try t.expectError(error.KeyMismatch, validateHiHeaderFd(fd, weights_sha, zero_sha));
    try t.expectError(error.KeyMismatch, validateHiHeaderFd(fd, weights_sha, bad_sha));

    // Reject non-FULL_REPLACE kinds
    hdr.companion_kind = @backingInt(sioq_hi.HiCompanionKind.refinement_plane);
    try writeHdr(t.io, tmp.dir, fname, hdr, fsz);
    try t.expectError(error.Unsupported, validateHiHeaderFd(fd, weights_sha, source_sha));

    // Without SHARED_SOURCE, match strictly against weights_sha
    hdr.companion_kind = @backingInt(sioq_hi.HiCompanionKind.full_replace);
    hdr.flags = sioq_hi.HI_FLAG_SEALED;
    hdr.target_weights_sha256 = weights_sha;
    try writeHdr(t.io, tmp.dir, fname, hdr, fsz);
    _ = try validateHiHeaderFd(fd, weights_sha, zero_sha);
    try t.expectError(error.KeyMismatch, validateHiHeaderFd(fd, bad_sha, source_sha));
}
