//! Deterministic JSON (/v1/status & Desktop HUD) and single-line terminal status strip formatters.
const std = @import("std");
const ttft = @import("ttft.zig");
const residency = @import("residency.zig");
const utf8 = @import("utf8.zig");

pub const schema_version: u32 = 1;

pub const FormatError = error{
    NoSpaceLeft,
};

pub const TerminalOptions = struct {
    include_first_decode_when_nonzero: bool = true,
    include_spec_ratio: bool = false,
};

const BufSink = struct {
    buf: []u8,
    pos: usize = 0,

    fn writeAll(self: *BufSink, bytes: []const u8) FormatError!void {
        if (bytes.len > self.buf.len - self.pos) return error.NoSpaceLeft;
        @memcpy(self.buf[self.pos .. self.pos + bytes.len], bytes);
        self.pos += bytes.len;
    }

    fn writeByte(self: *BufSink, byte: u8) FormatError!void {
        if (self.pos >= self.buf.len) return error.NoSpaceLeft;
        self.buf[self.pos] = byte;
        self.pos += 1;
    }

    fn print(self: *BufSink, comptime fmt: []const u8, args: anytype) FormatError!void {
        const slice = std.fmt.bufPrint(self.buf[self.pos..], fmt, args) catch return error.NoSpaceLeft;
        self.pos += slice.len;
    }

    fn written(self: *const BufSink) []u8 {
        return self.buf[0..self.pos];
    }
};

const AllocSink = struct {
    gpa: std.mem.Allocator,
    list: std.ArrayList(u8) = .empty,

    fn deinit(self: *AllocSink) void {
        self.list.deinit(self.gpa);
    }

    fn writeAll(self: *AllocSink, bytes: []const u8) std.mem.Allocator.Error!void {
        try self.list.appendSlice(self.gpa, bytes);
    }

    fn writeByte(self: *AllocSink, byte: u8) std.mem.Allocator.Error!void {
        try self.list.append(self.gpa, byte);
    }

    fn print(self: *AllocSink, comptime fmt: []const u8, args: anytype) std.mem.Allocator.Error!void {
        try self.list.print(self.gpa, fmt, args);
    }

    fn toOwnedSlice(self: *AllocSink) std.mem.Allocator.Error![]u8 {
        return self.list.toOwnedSlice(self.gpa);
    }
};

fn writeJsonString(sink: anytype, text: []const u8) !void {
    try sink.writeByte('"');
    var index: usize = 0;
    while (utf8.next(text, &index)) |bytes| {
        const ch = bytes[0];
        switch (ch) {
            '"' => try sink.writeAll("\\\""),
            '\\' => try sink.writeAll("\\\\"),
            0x08 => try sink.writeAll("\\b"),
            0x0c => try sink.writeAll("\\f"),
            '\n' => try sink.writeAll("\\n"),
            '\r' => try sink.writeAll("\\r"),
            '\t' => try sink.writeAll("\\t"),
            else => {
                if (ch < 0x20) {
                    const hex = "0123456789abcdef";
                    var esc = [6]u8{ '\\', 'u', '0', '0', hex[ch >> 4], hex[ch & 0x0f] };
                    try sink.writeAll(&esc);
                } else {
                    try sink.writeAll(bytes);
                }
            },
        }
    }
    try sink.writeByte('"');
}

fn writeFixed1(sink: anytype, raw: f64) !void {
    const clean = ttft.sanitizeFiniteNonNeg(raw);
    try sink.print("{d:.1}", .{clean});
}

fn writeFixed3(sink: anytype, raw: f64) !void {
    const clean = residency.sanitizeUnitRatio(raw);
    try sink.print("{d:.3}", .{clean});
}

fn writeJsonTo(sink: anytype, snap: residency.HudSnapshot) !void {
    const t = snap.ttft;
    const r = snap.residency.sanitized();

    try sink.print("{{\"schema_version\":{d},\"tick\":{d},\"model\":", .{ schema_version, snap.tick });
    try writeJsonString(sink, snap.model);
    try sink.writeAll(",\"quant_format\":");
    try writeJsonString(sink, snap.quant_format);

    try sink.print(
        ",\"ttft\":{{\"queue_wait_ns\":{d},\"cache_restore_ns\":{d},\"prefill_compute_ns\":{d},\"first_decode_ns\":{d},\"total_ttft_ns\":{d},\"total_ttft_saturated\":{s},\"queue_wait_ms\":",
        .{
            t.queue_wait_ns,
            t.cache_restore_ns,
            t.prefill_compute_ns,
            t.first_decode_ns,
            t.total_ttft_ns,
            if (t.total_ttft_saturated) "true" else "false",
        },
    );
    try writeFixed1(sink, t.queueWaitMs());
    try sink.writeAll(",\"cache_restore_ms\":");
    try writeFixed1(sink, t.cacheRestoreMs());
    try sink.writeAll(",\"prefill_compute_ms\":");
    try writeFixed1(sink, t.prefillComputeMs());
    try sink.writeAll(",\"first_decode_ms\":");
    try writeFixed1(sink, t.firstDecodeMs());
    try sink.writeAll(",\"total_ttft_ms\":");
    try writeFixed1(sink, t.totalTtftMs());
    try sink.print(",\"cached_tokens\":{d},\"computed_tokens\":{d},\"cache_hit_pct\":", .{
        t.cached_tokens,
        t.computed_tokens,
    });
    try writeFixed1(sink, t.cache_hit_pct);
    try sink.writeAll(",\"effective_prefill_tok_s\":");
    try writeFixed1(sink, t.effective_prefill_tok_s);
    try sink.writeAll(",\"compute_prefill_tok_s\":");
    try writeFixed1(sink, t.compute_prefill_tok_s);
    try sink.writeAll(",\"dominant_phase\":");
    try writeJsonString(sink, t.dominant_phase.label());

    try sink.print(
        "}},\"residency\":{{\"vram_used_bytes\":{d},\"vram_cap_bytes\":{d},\"vram_used_gib\":",
        .{ r.vram_used_bytes, r.vram_cap_bytes },
    );
    try writeFixed1(sink, r.vramUsedGiB());
    try sink.writeAll(",\"vram_cap_gib\":");
    try writeFixed1(sink, r.vramCapGiB());
    try sink.writeAll(",\"vram_usage_pct\":");
    try writeFixed1(sink, r.vramUsagePct());
    try sink.print(",\"ram_used_bytes\":{d},\"ram_cap_bytes\":{d},\"ram_used_gib\":", .{
        r.ram_used_bytes,
        r.ram_cap_bytes,
    });
    try writeFixed1(sink, r.ramUsedGiB());
    try sink.writeAll(",\"ram_cap_gib\":");
    try writeFixed1(sink, r.ramCapGiB());
    try sink.writeAll(",\"ram_usage_pct\":");
    try writeFixed1(sink, r.ramUsagePct());
    try sink.print(",\"nvme_used_bytes\":{d},\"nvme_cap_bytes\":{d},\"nvme_used_gib\":", .{
        r.nvme_used_bytes,
        r.nvme_cap_bytes,
    });
    try writeFixed1(sink, r.nvmeUsedGiB());
    try sink.writeAll(",\"nvme_cap_gib\":");
    try writeFixed1(sink, r.nvmeCapGiB());
    try sink.writeAll(",\"nvme_usage_pct\":");
    try writeFixed1(sink, r.nvmeUsagePct());
    try sink.print(",\"vram_hits\":{d},\"ram_hits\":{d},\"nvme_hits\":{d},\"vram_hit_pct\":", .{
        r.vram_hits,
        r.ram_hits,
        r.nvme_hits,
    });
    try writeFixed1(sink, r.vramHitPct());
    try sink.writeAll(",\"ram_hit_pct\":");
    try writeFixed1(sink, r.ramHitPct());
    try sink.writeAll(",\"nvme_hit_pct\":");
    try writeFixed1(sink, r.nvmeHitPct());

    try sink.writeAll("},\"decode\":{\"tok_s\":");
    try writeFixed1(sink, r.decode_tok_s);
    try sink.writeAll(",\"spec_accept_ratio\":");
    try writeFixed3(sink, r.spec_accept_ratio);

    try sink.writeAll("},\"exactness\":{\"status\":");
    try writeJsonString(sink, r.exactness.statusLabel());
    try sink.writeAll(",\"profile_prefix\":");
    switch (r.exactness) {
        .bit_exact_default => try sink.writeAll("null"),
        .opt_in_guarded => |maybe_prefix| {
            if (maybe_prefix) |prefix| {
                if (residency.isHexPrefix(&prefix)) {
                    try writeJsonString(sink, &prefix);
                } else {
                    try sink.writeAll("null");
                }
            } else {
                try sink.writeAll("null");
            }
        },
    }
    try sink.writeAll("}}");
}

fn writeTerminalTo(sink: anytype, snap: residency.HudSnapshot, opts: TerminalOptions) !void {
    const t = snap.ttft;
    const r = snap.residency.sanitized();

    try sink.writeAll("TTFT ");
    try writeFixed1(sink, t.totalTtftMs());
    try sink.writeAll("ms (restore ");
    try writeFixed1(sink, t.cacheRestoreMs());
    try sink.writeAll("ms / attn ");
    try writeFixed1(sink, t.prefillComputeMs());
    try sink.writeAll("ms / q ");
    try writeFixed1(sink, t.queueWaitMs());
    try sink.writeAll("ms");
    if (opts.include_first_decode_when_nonzero and t.first_decode_ns > 0) {
        try sink.writeAll(" / dec ");
        try writeFixed1(sink, t.firstDecodeMs());
        try sink.writeAll("ms");
    }
    try sink.writeAll(") | ");
    try writeFixed1(sink, t.cache_hit_pct);
    try sink.writeAll("% hit | ");
    try writeFixed1(sink, r.decode_tok_s);
    try sink.writeAll(" tok/s");
    if (opts.include_spec_ratio) {
        try sink.writeAll(" | spec ");
        try writeFixed1(sink, r.spec_accept_ratio * 100.0);
        try sink.writeByte('%');
    }
    try sink.writeAll(" | VRAM ");
    try writeFixed1(sink, r.vramUsedGiB());
    try sink.writeAll("G RAM ");
    try writeFixed1(sink, r.ramUsedGiB());
    try sink.writeAll("G NVMe ");
    try writeFixed1(sink, r.nvmeUsedGiB());
    try sink.writeAll("G | ");
    switch (r.exactness) {
        .bit_exact_default => try sink.writeAll("exact"),
        .opt_in_guarded => |maybe_prefix| {
            try sink.writeAll("opt-in");
            if (maybe_prefix) |prefix| {
                if (residency.isHexPrefix(&prefix)) {
                    try sink.writeByte(':');
                    try sink.writeAll(&prefix);
                }
            }
        },
    }
}

/// Formats a deterministic RFC 8259 JSON payload into a caller-owned fixed buffer with zero allocation.
pub fn formatJsonBuf(buf: []u8, snap: residency.HudSnapshot) FormatError![]u8 {
    var sink = BufSink{ .buf = buf };
    try writeJsonTo(&sink, snap);
    return sink.written();
}

/// Formats a deterministic RFC 8259 JSON payload using the supplied allocator (caller owns slice).
pub fn formatJsonAlloc(gpa: std.mem.Allocator, snap: residency.HudSnapshot) std.mem.Allocator.Error![]u8 {
    var sink = AllocSink{ .gpa = gpa };
    errdefer sink.deinit();
    try writeJsonTo(&sink, snap);
    return sink.toOwnedSlice();
}

/// Formats a single-line terminal status strip into a caller-owned fixed buffer with zero allocation.
pub fn formatTerminalBuf(buf: []u8, snap: residency.HudSnapshot) FormatError![]u8 {
    return formatTerminalBufOpts(buf, snap, .{});
}

/// Formats a single-line terminal status strip with explicit options into a caller-owned fixed buffer.
pub fn formatTerminalBufOpts(buf: []u8, snap: residency.HudSnapshot, opts: TerminalOptions) FormatError![]u8 {
    var sink = BufSink{ .buf = buf };
    try writeTerminalTo(&sink, snap, opts);
    return sink.written();
}

/// Formats a single-line terminal status strip using the supplied allocator (caller owns slice).
pub fn formatTerminalAlloc(gpa: std.mem.Allocator, snap: residency.HudSnapshot) std.mem.Allocator.Error![]u8 {
    return formatTerminalAllocOpts(gpa, snap, .{});
}

/// Formats a single-line terminal status strip with explicit options using the supplied allocator.
pub fn formatTerminalAllocOpts(
    gpa: std.mem.Allocator,
    snap: residency.HudSnapshot,
    opts: TerminalOptions,
) std.mem.Allocator.Error![]u8 {
    var sink = AllocSink{ .gpa = gpa };
    errdefer sink.deinit();
    try writeTerminalTo(&sink, snap, opts);
    return sink.toOwnedSlice();
}
