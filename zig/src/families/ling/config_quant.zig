//! Quantization config parsing for Ling checkpoints (FP8 block-128, ModelOpt NVFP4, EXL3, FITQ 2.0).
const std = @import("std");
const config = @import("config.zig");

const Config = config.Config;
const Codebook = config.Codebook;
const Why = config.Why;

fn text(o: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn exceptions(v: ?std.json.Value, c: *Config, why: *Why) !void {
    const list = v orelse return;
    if (list != .array) return;
    var at: usize = if (c.plain_n == 0) 0 else c.plain_ends[c.plain_n - 1];
    for (list.array.items) |m| {
        if (m != .string or c.plain_n == c.plain_ends.len or at + m.string.len > c.plain_text.len) {
            why.set("the quantization's exception list holds more than the loader keeps", .{});
            return error.Quant;
        }
        @memcpy(c.plain_text[at..][0..m.string.len], m.string);
        at += m.string.len;
        c.plain_ends[c.plain_n] = @intCast(at);
        c.plain_n += 1;
    }
}

fn fp8Block(q: std.json.ObjectMap, c: *Config, why: *Why) !void {
    const block = q.get("weight_block_size");
    const b128 = block != null and block.? == .array and block.?.array.items.len == 2 and
        block.?.array.items[0] == .integer and block.?.array.items[0].integer == 128 and
        block.?.array.items[1] == .integer and block.?.array.items[1].integer == 128;
    if (!b128 or !std.mem.eql(u8, text(q, "fmt") orelse "e4m3", "e4m3") or
        !std.mem.eql(u8, text(q, "activation_scheme") orelse "dynamic", "dynamic"))
    {
        why.set("quantization fp8: the loader reads FP8 e4m3 in 128x128 blocks with dynamic activations", .{});
        return error.Quant;
    }
    c.quant = .fp8_block128;
    try exceptions(q.get("modules_to_not_convert"), c, why);
}

fn isInt(v: std.json.Value, want: i64) bool {
    return v == .integer and v.integer == want;
}

fn groups16(why: *Why) error{Quant} {
    why.set("ModelOpt NVFP4 with weights other than 4-bit in groups of 16", .{});
    return error.Quant;
}

/// ModelOpt NVFP4 from config.json's quantization_config or hf_quant_config.json's "quantization" block.
pub fn modelopt(q: std.json.ObjectMap, c: *Config, why: *Why) !void {
    const algo = text(q, "quant_algo") orelse "";
    if (!std.ascii.eqlIgnoreCase(algo, "NVFP4")) {
        why.set("ModelOpt {s}: the loader reads ModelOpt NVFP4 (e2m1 in groups of 16)", .{if (algo.len > 0) algo else "without quant_algo"});
        return error.Quant;
    }
    if (q.get("group_size")) |v| if (!isInt(v, 16)) return groups16(why);
    if (q.get("config_groups")) |g| if (g == .object) {
        var it = g.object.iterator();
        while (it.next()) |e| {
            const w = if (e.value_ptr.* == .object) e.value_ptr.object.get("weights") else null;
            if (w == null or w.? != .object) return groups16(why);
            const bits = w.?.object.get("num_bits") orelse return groups16(why);
            const size = w.?.object.get("group_size") orelse return groups16(why);
            if (!isInt(bits, 4) or !isInt(size, 16)) return groups16(why);
        }
    };
    c.quant = .nvfp4;
    inline for (.{ "ignore", "exclude_modules", "modules_to_not_convert" }) |key| try exceptions(q.get(key), c, why);
}

/// Parse quantization_config from text config or root fallback into `c`.
pub fn parse(o: std.json.ObjectMap, fallback: ?std.json.ObjectMap, c: *Config, why: *Why) !void {
    c.quant = .bf16;
    c.codebook = null;
    c.plain_n = 0;
    const qv = o.get("quantization_config") orelse (if (fallback) |f| f.get("quantization_config") else null) orelse return;
    if (qv == .null) return;
    if (qv != .object) {
        why.set("quantization_config is not an object", .{});
        return error.Quant;
    }
    const q = qv.object;
    const method = text(q, "quant_method") orelse "";
    if (std.mem.eql(u8, method, "fp8")) return fp8Block(q, c, why);
    if (std.ascii.eqlIgnoreCase(method, "modelopt")) return modelopt(q, c, why);
    if (std.ascii.eqlIgnoreCase(method, "exl3")) return exl3(q, c, why);
    if (std.ascii.eqlIgnoreCase(method, "fitq") or std.ascii.eqlIgnoreCase(method, "fitq2")) return fitq2(q, c, why);
    why.set("quantization {s}: the loader reads bf16, FP8 128x128 blocks, ModelOpt NVFP4, EXL3 or FITQ 2.0", .{if (method.len > 0) method else "without quant_method"});
    return error.Quant;
}

fn fitq2(q: std.json.ObjectMap, c: *Config, why: *Why) !void {
    if (text(q, "manifest")) |mf| if (!std.mem.eql(u8, mf, "fitq_manifest.json")) {
        why.set("FITQ manifest {s}: expected fitq_manifest.json", .{mf});
        return error.Quant;
    };
    if (text(q, "tile_order")) |to| if (!std.mem.eql(u8, to, "input_major")) {
        why.set("FITQ tile_order {s}: expected input_major", .{to});
        return error.Quant;
    };
    c.quant = .fitq2;
}

fn exl3(q: std.json.ObjectMap, c: *Config, why: *Why) !void {
    if (text(q, "codebook")) |book| {
        const books = [_]struct { []const u8, Codebook }{ .{ "mul1", .mul1 }, .{ "mcg", .mcg }, .{ "3inst", .inst3 } };
        for (books) |x| (if (std.mem.eql(u8, book, x[0])) {
            c.codebook = x[1];
        });
        if (c.codebook == null) {
            why.set("EXL3 codebook {s}: the shared EXL3 kernels take mul1, mcg or 3inst", .{book});
            return error.Exl3;
        }
    }
    c.quant = .exl3;
}
