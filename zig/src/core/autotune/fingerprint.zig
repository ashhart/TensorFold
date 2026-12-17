//! Hardware fingerprints and profile keys with canonical, domain-separated SHA-256 digests.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Lowercase hex text of one SHA-256 digest; the only spelling a profile path segment may take.
pub const Hex = [Sha256.digest_length * 2]u8;

pub const Backend = enum { cuda, metal, hip, xpu, cpu };

pub const max_field_len: usize = 96;
const hw_domain = "tensorfold.autotune.hw.v1";
const model_domain = "tensorfold.autotune.model.v1";

pub const Error = error{ EmptyField, FieldTooLong, BadFieldByte, BadFieldShape, ZeroCount, BadHex };

/// The device a profile was measured on; every text field is short, printable and path-inert.
pub const HardwareFingerprint = struct {
    backend: Backend,
    device_name: []const u8,
    arch_tag: []const u8,
    core_count: u32,
    memory_gib: u32,
    driver_tag: []const u8,

    pub fn validate(self: HardwareFingerprint) Error!void {
        try checkField(self.device_name);
        try checkField(self.arch_tag);
        try checkField(self.driver_tag);
        if (self.core_count == 0 or self.memory_gib == 0) return error.ZeroCount;
    }

    /// Digest over every field in a fixed order with length prefixes, so no two fingerprints share bytes.
    pub fn hwHash(self: HardwareFingerprint) Error!Hex {
        try self.validate();
        var h = Sha256.init(.{});
        putText(&h, hw_domain);
        putText(&h, @tagName(self.backend));
        putText(&h, self.device_name);
        putText(&h, self.arch_tag);
        putInt(&h, self.core_count);
        putInt(&h, self.memory_gib);
        putText(&h, self.driver_tag);
        return toHex(h.finalResult());
    }
};

/// One profile's identity: the device, the model revision and the binary that measured it.
pub const ProfileKey = struct {
    hardware: HardwareFingerprint,
    model_revision: []const u8,
    binary_build: []const u8,

    pub fn validate(self: ProfileKey) Error!void {
        try self.hardware.validate();
        try checkField(self.model_revision);
        try checkField(self.binary_build);
    }

    pub fn hwHash(self: ProfileKey) Error!Hex {
        return self.hardware.hwHash();
    }

    /// The model file name; the binary is left out so a rebuilt binary finds and refuses its stale profile.
    pub fn modelHash(self: ProfileKey) Error!Hex {
        try checkField(self.model_revision);
        var h = Sha256.init(.{});
        putText(&h, model_domain);
        putText(&h, self.model_revision);
        return toHex(h.finalResult());
    }

    /// The build identity a stored profile must repeat exactly to be used.
    pub fn binaryHash(self: ProfileKey) Error!Hex {
        try checkField(self.binary_build);
        var h = Sha256.init(.{});
        putText(&h, "tensorfold.autotune.binary.v1");
        putText(&h, self.binary_build);
        return toHex(h.finalResult());
    }
};

/// Letters, digits, space and `._+-()`; no separator, no `..`, no edge space, no control byte.
pub fn checkField(text: []const u8) Error!void {
    if (text.len == 0) return error.EmptyField;
    if (text.len > max_field_len) return error.FieldTooLong;
    for (text) |c| if (!fieldByte(c)) return error.BadFieldByte;
    if (text[0] == ' ' or text[text.len - 1] == ' ') return error.BadFieldShape;
    if (std.mem.indexOf(u8, text, "..") != null) return error.BadFieldShape;
}

fn fieldByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or switch (c) {
        ' ', '.', '_', '+', '-', '(', ')' => true,
        else => false,
    };
}

/// Exactly 64 lowercase hex digits: the one shape a store path segment is built from.
pub fn checkHex(text: []const u8) Error!void {
    if (text.len != @sizeOf(Hex)) return error.BadHex;
    for (text) |c| switch (c) {
        '0'...'9', 'a'...'f' => {},
        else => return error.BadHex,
    };
}

pub fn hexFromSlice(text: []const u8) Error!Hex {
    try checkHex(text);
    var out: Hex = undefined;
    @memcpy(&out, text);
    return out;
}

pub fn toHex(digest: [Sha256.digest_length]u8) Hex {
    return std.fmt.bytesToHex(digest, .lower);
}

fn putText(h: *Sha256, text: []const u8) void {
    putInt(h, @intCast(text.len));
    h.update(text);
}

fn putInt(h: *Sha256, value: u32) void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, value, .little);
    h.update(&b);
}
