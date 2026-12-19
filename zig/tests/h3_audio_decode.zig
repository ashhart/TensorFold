//! tf-h3-audio-decode: audio latents to stereo WAV via the pure-Zig BigVGAN decoder. Args: dir latents out.
const std = @import("std");
const mtl = @import("metal");
const vae = @import("vae_audio");

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
extern "c" fn fwrite(ptr: *const anyopaque, size: usize, count: usize, file: *anyopaque) usize;
extern "c" fn fclose(file: *anyopaque) c_int;

const vae_ch: usize = 32;
/// Output samples per latent frame.
const samples_per_frame: usize = 800;

/// The latent frames (207 by default): positive, within the WAV's 32-bit RIFF length, and the floats two planes.
fn latentFrames(floats: usize, arg: ?[]const u8) !usize {
    const frames: usize = if (arg) |a| try std.fmt.parseInt(usize, a, 10) else 207;
    if (frames == 0 or frames > (std.math.maxInt(u32) - 36) / (samples_per_frame * 4)) return error.BadLatentFrames;
    if (floats % (vae_ch * frames) != 0) return error.BadLatentLength;
    if (floats / (vae_ch * frames) != 2) return error.NotTwoPlanes;
    return frames;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4 and args.len != 5) {
        std.debug.print("usage: tf-h3-audio-decode model_dir latents.f32 out.wav [latent_frames]\n", .{});
        return error.BadArguments;
    }
    const gpa = std.heap.page_allocator;
    const device = try mtl.Device.init();

    const model_dir = args[1];
    const latents_bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], gpa, .limited(1 << 30));
    defer gpa.free(latents_bytes);
    const latents = @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, latents_bytes)));
    // the latent frame count comes from the caller when the input is not the released 207-frame shape
    const frames = try latentFrames(latents.len, if (args.len == 5) args[4] else null);
    const batch = latents.len / vae_ch / frames; // two planes, checked above
    const T: usize = frames;
    std.debug.print("latents: {d} floats => {d} x {d} x {d}\n", .{ latents.len, batch, vae_ch, T });

    var mean: [32]f32 = undefined;
    var sstd: [32]f32 = undefined;
    std.debug.print("loading mean/std...\n", .{});
    try loadMeanStd(gpa, init.io, model_dir, &mean, &sstd);
    std.debug.print("loading audio vae...\n", .{});

    const av = try vae.AudioVAE.load(gpa, device, model_dir);

    std.debug.print("vae loaded\n", .{});
    const T_out = T * 800;
    const wave = try gpa.alloc(f32, batch * T_out);
    @memset(wave, 0);
    for (0..batch) |b_| {
        const zb = try gpa.alloc(f32, vae_ch * T);
        defer gpa.free(zb);
        for (0..vae_ch) |c| {
            for (0..T) |t| {
                const v = latents[(b_ * T + t) * vae_ch + c];
                zb[c * T + t] = v * sstd[c] + mean[c];
            }
        }
        const w = try av.decodeOne(gpa, zb, T);
        defer gpa.free(w);
        if (w.len != T_out) return error.BadWaveLength;
        @memcpy(wave[b_ * T_out ..][0..T_out], w);
    }

    var peak: f32 = 0;
    for (wave) |v| {
        const a = @abs(v);
        if (a > peak) peak = a;
    }
    const gain: f32 = if (peak > 1.0) 1.0 / peak else 1.0;
    const nsamp = T_out; // stereo frames: L from the first plane, R from the second
    const data_len: u32 = @intCast(nsamp * 4);
    const riff_len: u32 = 36 + data_len;
    const wf = fopen(args[3], "wb") orelse return error.CannotWrite;
    _ = fwrite("RIFF".ptr, 1, 4, wf);
    _ = fwrite(std.mem.asBytes(&riff_len).ptr, 1, 4, wf);
    _ = fwrite("WAVE".ptr, 1, 4, wf);
    _ = fwrite("fmt ".ptr, 1, 4, wf);
    const fmt_len: u32 = 16;
    const fmt_tag: u16 = 1;
    const ch: u16 = 2;
    const rate: u32 = 32000;
    const byte_rate: u32 = 32000 * 4;
    const block: u16 = 4;
    const bits: u16 = 16;
    _ = fwrite(std.mem.asBytes(&fmt_len).ptr, 1, 4, wf);
    _ = fwrite(std.mem.asBytes(&fmt_tag).ptr, 1, 2, wf);
    _ = fwrite(std.mem.asBytes(&ch).ptr, 1, 2, wf);
    _ = fwrite(std.mem.asBytes(&rate).ptr, 1, 4, wf);
    _ = fwrite(std.mem.asBytes(&byte_rate).ptr, 1, 4, wf);
    _ = fwrite(std.mem.asBytes(&block).ptr, 1, 2, wf);
    _ = fwrite(std.mem.asBytes(&bits).ptr, 1, 2, wf);
    _ = fwrite("data".ptr, 1, 4, wf);
    _ = fwrite(std.mem.asBytes(&data_len).ptr, 1, 4, wf);
    writeStereo(wave, nsamp, gain, wf);
    _ = fclose(wf);
    std.debug.print("peak {d:.3} frames {d} wrote\n", .{ peak, nsamp });
}

/// Interleave the planar wave buffer, L from the first plane, R from the second.
fn writeStereo(wave: []const f32, nsamp: usize, gain: f32, wf: *anyopaque) void {
    for (0..nsamp) |i| {
        const l: i16 = @intFromFloat(std.math.clamp(wave[i] * gain, -1.0, 1.0) * 32767.0);
        const r: i16 = @intFromFloat(std.math.clamp(wave[nsamp + i] * gain, -1.0, 1.0) * 32767.0);
        _ = fwrite(std.mem.asBytes(&l).ptr, 1, 2, wf);
        _ = fwrite(std.mem.asBytes(&r).ptr, 1, 2, wf);
    }
}

fn loadMeanStd(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, mean: *[32]f32, sstd: *[32]f32) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const p = try std.fmt.allocPrintSentinel(arena, "{s}/config.json", .{dir}, 0);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, p, arena, .limited(1 << 20));
    const parsed = try std.json.parseFromSlice(std.json.Value, arena, bytes, .{});
    const o = parsed.value.object;
    const ma = o.get("latents_mean").?.array;
    const sa = o.get("latents_std").?.array;
    for (ma.items, 0..) |v, i| mean[i] = if (v == .float) @floatCast(v.float) else @floatFromInt(v.integer);
    for (sa.items, 0..) |v, i| sstd[i] = if (v == .float) @floatCast(v.float) else @floatFromInt(v.integer);
}

test "stereo output interleaves the two planes, not one plane twice" {
    // planar buffer: [L0, L1, L2, R0, R1, R2] must give frames (L0, R0), not (L0, L1)
    const wave = [_]f32{ 0.5, -0.5, 0.25, 0.75, -0.75, 0.125 };
    const bytes = try writtenStereo(&wave, 3);
    defer std.testing.allocator.free(bytes);
    // 3 stereo frames of two 2-byte samples: frame 0 = (L0, R0)
    try std.testing.expectEqual(@as(usize, 12), bytes.len);
    const l0: i16 = std.mem.readInt(i16, bytes[0..2], .little);
    const r0: i16 = std.mem.readInt(i16, bytes[2..4], .little);
    const l1: i16 = std.mem.readInt(i16, bytes[4..6], .little);
    const r2: i16 = std.mem.readInt(i16, bytes[10..12], .little);
    try std.testing.expectEqual(@as(i16, 16383), l0);
    try std.testing.expectEqual(@as(i16, 24575), r0);
    try std.testing.expectEqual(@as(i16, -16383), l1);
    try std.testing.expectEqual(@as(i16, 4095), r2);
    // the old bug read channel two from the first plane, giving L1 instead of R0
    try std.testing.expect(r0 != l1);
}

/// What writeStereo puts in a file: written to a test-only temporary folder, read back, the folder removed.
fn writtenStereo(wave: []const f32, nsamp: usize) ![]u8 {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    const path = try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}/stereo.wav", .{dir}, 0);
    defer std.testing.allocator.free(path);
    const wf = fopen(path, "wb") orelse return error.CannotWrite;
    writeStereo(wave, nsamp, 1.0, wf);
    _ = fclose(wf);
    return tmp.dir.readFileAlloc(std.testing.io, "stereo.wav", std.testing.allocator, .limited(1 << 20));
}

test "the latent frames are refused at zero, past the WAV's 32-bit length, and unless the floats are two planes" {
    try std.testing.expectEqual(@as(usize, 207), try latentFrames(2 * 32 * 207, null));
    try std.testing.expectEqual(@as(usize, 1), try latentFrames(2 * 32, "1"));
    try std.testing.expectError(error.BadLatentFrames, latentFrames(0, "0"));
    try std.testing.expectError(error.BadLatentFrames, latentFrames(2 * 32, "0"));
    // the largest count whose data and RIFF lengths fit 32 bits, then one more
    const top: usize = (std.math.maxInt(u32) - 36) / (800 * 4);
    var buf: [24]u8 = undefined;
    try std.testing.expectEqual(top, try latentFrames(2 * 32 * top, try std.fmt.bufPrint(&buf, "{d}", .{top})));
    try std.testing.expectError(error.BadLatentFrames, latentFrames(2 * 32 * (top + 1), try std.fmt.bufPrint(&buf, "{d}", .{top + 1})));
    try std.testing.expectError(error.BadLatentFrames, latentFrames(64, "18446744073709551615"));
    try std.testing.expectError(error.InvalidCharacter, latentFrames(2 * 32 * 5, "five"));
    // one plane would read the second past the wave's end; three would drop one
    try std.testing.expectError(error.NotTwoPlanes, latentFrames(32 * 207, null));
    try std.testing.expectError(error.NotTwoPlanes, latentFrames(3 * 32 * 5, "5"));
    try std.testing.expectError(error.NotTwoPlanes, latentFrames(0, "5"));
    try std.testing.expectError(error.BadLatentLength, latentFrames(2 * 32 * 5 + 1, "5"));
}

test "one stereo frame holds the first plane's sample, then the second's, at full scale" {
    const wave = [_]f32{ 1.5, -2.0 };
    const bytes = try writtenStereo(&wave, 1);
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqual(@as(usize, 4), bytes.len);
    try std.testing.expectEqual(@as(i16, 32767), std.mem.readInt(i16, bytes[0..2], .little));
    try std.testing.expectEqual(@as(i16, -32767), std.mem.readInt(i16, bytes[2..4], .little));
}
