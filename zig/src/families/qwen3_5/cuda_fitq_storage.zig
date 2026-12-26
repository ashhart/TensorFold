//! FITQ dense kit bytes from the checkpoint index alone: startup admission and Kit.init size the same buffers from it.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

const fq = cuda.fitq;
const host = fq.host;
const Record = core.fitq.Record;

fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

pub fn recordCode(r: *const Record) !fq.Code {
    if (r.isFitq2()) return error.UnsupportedFitqVersion;
    return switch (r.kind) {
        .@"packed" => switch (r.code orelse return error.UnsupportedFitqCode) {
            .t2 => .t2,
            .t2p5 => .t2p5,
            .t3 => .t3,
            .t3p5 => .t3p5,
            .t4 => .t4,
            .t5 => .t5,
            .t6 => .t6,
        },
        .plain8 => .plain8,
        else => error.UnsupportedFitqKind,
    };
}

pub fn rawBytes(r: *const Record) ![]const u8 {
    return switch (r.kind) {
        .@"packed" => if (r.parts.streams.len > 0) r.parts.streams else error.FitqMissingPart,
        .plain8 => if (r.parts.u8.len > 0) r.parts.u8 else error.FitqMissingPart,
        else => error.UnsupportedFitqKind,
    };
}

/// A projection the engine runs (the drafting block and the vision tower are not this loader's).
pub fn served(r: *const Record) bool {
    if (r.kind != .@"packed" and r.kind != .plain8) return false;
    if (r.rank != 2) return false;
    return !std.mem.startsWith(u8, r.name, "mtp.") and std.mem.indexOf(u8, r.name, "visual.") == null;
}

/// The device bytes of one repacked matrix, its row scales, output signs and (u4v codes) row sums.
fn deviceBytes(r: *const Record) !usize {
    const code = try recordCode(r);
    const n: u32 = @intCast(r.shape[0]);
    const k: u32 = @intCast(r.shape[1]);
    var total = alignUp(try fq.layout(code, n, k), 256);
    total += alignUp(r.parts.s_row.len, 16) + 16;
    if (r.rot_out > 1) total += alignUp(r.parts.out_signs.len, 16) + 16;
    if (code.hasVsum()) total += alignUp(@as(usize, host.rows128(n)) * 4, 16) + 16;
    return total;
}

/// The planned row cap of the dense kit for passes of `rows` rows.
pub fn cap(rows: usize) u32 {
    return @intCast(@min(@max(rows, 1), 2048));
}

/// Every buffer the dense FITQ kit allocates: `buf`, `staging` and `ones` exactly, `work` as an upper bound.
pub const Plan = struct {
    /// Repacked matrices, row scales, output signs, row sums and input signs: one buffer for the engine's life.
    buf: usize,
    /// Raw-record staging, freed once every matrix is packed.
    staging: usize,
    /// The ones row for row sums, freed with the staging buffer.
    ones: usize,
    /// The dense kit's work buffer and its promptOnce scratch for `sms` SMs, kept for the engine's life.
    work: usize,
    /// Served projections, one planned call each.
    count: usize,

    /// The plan of `index`'s served projections for passes of `rows` rows on `sms` SMs.
    pub fn of(index: core.fitq.Index, rows: usize, sms: u32) !Plan {
        if (index.isFitq2()) return error.UnsupportedFitqVersion;
        const rows_cap = cap(rows);
        var total: usize = 256;
        var raw_most: usize = 0;
        var k_most: u32 = 0;
        var count: usize = 0;
        var sign_bytes: usize = 0;
        var acc_most: usize = 0;
        var cnt_most: usize = 0;
        var nacc_most: usize = 0;
        var once_most: usize = 0;
        for (index.records) |*r| {
            if (r.kind == .signs) sign_bytes += alignUp(r.parts.bits.len, 16) + 16;
            if (!served(r)) continue;
            total += try deviceBytes(r);
            raw_most = @max(raw_most, (try rawBytes(r)).len);
            const code = try recordCode(r);
            const n: u32 = @intCast(r.shape[0]);
            const k: u32 = @intCast(r.shape[1]);
            k_most = @max(k_most, k);
            count += 1;
            const nb = host.rows128(n) / 128;
            acc_most = @max(acc_most, alignUp(host.segAccBytes(code, n, k, sms), 256));
            cnt_most = @max(cnt_most, alignUp(host.countBytes(n), 256));
            if (host.narrowFits(nb, 1, sms) and host.narrowFrom(code) != null)
                nacc_most = @max(nacc_most, alignUp(host.narrowAccBytes(n, host.narrowSplitsMost((k + 63) / 64, nb, sms)), 256));
            if (rows_cap >= 384 and code != .plain8) once_most = @max(once_most, host.onceBytes(nb, k));
        }
        if (count == 0) return error.MissingFitq;
        const segs = count * alignUp(@sizeOf(host.Seg), 256);
        const rows_bytes = alignUp(fq.rowsBytes(rows_cap, k_most), 256);
        const work = @max(rows_bytes + acc_most + cnt_most + alignUp(host.rot_spread_bytes, 256) + nacc_most + segs, 256);
        return .{
            .buf = alignUp(total + sign_bytes, 256),
            .staging = alignUp(raw_most, 256),
            .ones = @max(host.rowPitch(k_most), 256),
            .work = work + once_most,
            .count = count,
        };
    }

    /// Bytes the kit keeps after startup.
    pub fn kept(p: Plan) u64 {
        return @as(u64, p.buf) +| p.work;
    }

    /// Device bytes a FITQ startup needs: arena and kit, then the larger of the load's staging and later startup work.
    pub fn required(p: Plan, arena: u64, overhead: u64, later: u64) u64 {
        return arena +| overhead +| p.kept() +| @max(@as(u64, p.staging) +| p.ones, later);
    }
};
