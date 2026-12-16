//! TF_FLASHNEXT_HEAD_MXFP8: a BF16 lm_head re-coded to MXFP8 at load (#7383); a host contract no backend loads yet.
const std = @import("std");
const environment = @import("sys").environment;

pub const name = "TF_FLASHNEXT_HEAD_MXFP8";

/// The setting's text as its reader takes it: unset is off; blank and anything but 0 or 1 are refused by name.
pub fn parse(raw: ?[]const u8) !bool {
    return environment.value(bool, name, raw, false);
}

pub fn enabled() !bool {
    return environment.read(bool, name, false);
}

/// How the checkpoint stores lm_head: a head its quantization config leaves unlisted is BF16.
pub const Stored = enum { bf16, mxfp8, nvfp4 };

/// What the load does with the head: as today, or the BF16 head re-coded to MXFP8.
pub const Plan = enum { bf16, as_stored, mxfp8 };

/// E4M3 codes with one power-of-two UE8M0 scale per 32 inputs along k, the checkpoint MXFP8 projection's form.
pub const group = 32;

/// The MXFP8 projection takes K in whole 64-input tiles and pads its rows to 128.
pub const k_tile = 64;
pub const row_tile = 128;

pub const Error = error{ HeadMxfp8Shape, HeadMxfp8Geometry };

/// The admitted checkpoint's geometry, as the loader's shape gives it.
pub const Model = struct { qwen4_35b: bool, vocab: u64, hidden: u64 };

/// The plan for a head of `rows` x `cols` stored as `stored` in model `m`; refusals name the field at fault.
pub fn plan(on: bool, m: Model, stored: Stored, rows: u64, cols: u64) Error!Plan {
    if (stored != .bf16) return .as_stored; // a head the checkpoint already quantized is left as stored
    if (!on) return .bf16;
    if (!m.qwen4_35b) return error.HeadMxfp8Shape;
    if (rows != m.vocab or cols != m.hidden) return error.HeadMxfp8Geometry;
    if (rows == 0 or cols == 0 or cols % k_tile != 0 or rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32))
        return error.HeadMxfp8Geometry;
    _ = mxfp8Bytes(rows, cols) catch return error.HeadMxfp8Geometry;
    return .mxfp8;
}

/// Why `plan` refused, in the words a start-up log gives.
pub fn why(err: Error) []const u8 {
    return switch (err) {
        error.HeadMxfp8Shape => name ++ "=1: only the Qwen4-35B-A3B Flash Next shape re-codes its lm_head; unset it or set 0",
        error.HeadMxfp8Geometry => name ++ "=1: lm_head must be [vocab_size, hidden_size] with hidden_size a multiple of 64",
    };
}

/// Device bytes of the BF16 head.
pub fn bf16Bytes(rows: u64, cols: u64) error{Overflow}!u64 {
    return std.math.mul(u64, try std.math.mul(u64, rows, cols), 2);
}

/// Device bytes of the re-coded head: codes and scales over rows padded to 128, as the projection allocates them.
pub fn mxfp8Bytes(rows: u64, cols: u64) error{Overflow}!u64 {
    const padded = (try std.math.add(u64, rows, row_tile - 1)) / row_tile * row_tile;
    return std.math.add(u64, try std.math.mul(u64, padded, cols), try std.math.mul(u64, padded, cols / group));
}

/// What every backend says while no loader takes the re-coded head: 1 stops the start, unset and 0 keep BF16.
pub const unwired = name ++ "=1: the MXFP8 lm_head is a host contract no Flash Next backend loads yet; unset it or set 0";

/// A flag refusal for a backend's start: null keeps the BF16 head, else why the start stops.
pub fn refusal(on: anyerror!bool) ?[]const u8 {
    const v = on catch return name ++ ": expected 0 or 1 (unset or 0 keeps the BF16 lm_head)";
    return if (v) unwired else null;
}

/// The start-up check env_validate runs before any checkpoint or device work.
pub fn startup() !void {
    const text = refusal(enabled()) orelse return;
    if (!@import("builtin").is_test) std.log.err("{s}", .{text});
    return error.InvalidEnvironment;
}
