//! UTF-8 boundary guard for incremental tool-call string argument deltas.

/// Byte length of the longest prefix of `bytes` that does not end in a truncated valid UTF-8 sequence.
pub fn completePrefix(bytes: []const u8) usize {
    if (bytes.len == 0) return 0;
    var cont: usize = 0;
    while (cont < 3 and cont < bytes.len and (bytes[bytes.len - 1 - cont] & 0xc0) == 0x80) : (cont += 1) {}
    if (cont == bytes.len) return bytes.len;
    const lead_idx = bytes.len - 1 - cont;
    const lead = bytes[lead_idx];
    const expected: usize = switch (lead) {
        0x00...0x7f => return bytes.len,
        0xc2...0xdf => 2,
        0xe0...0xef => 3,
        0xf0...0xf4 => 4,
        else => return bytes.len,
    };
    const have = cont + 1;
    if (have >= expected) return bytes.len;
    if (have >= 2) {
        const next = bytes[lead_idx + 1];
        if (lead == 0xe0 and next < 0xa0) return bytes.len;
        if (lead == 0xed and next >= 0xa0) return bytes.len;
        if (lead == 0xf0 and next < 0x90) return bytes.len;
        if (lead == 0xf4 and next >= 0x90) return bytes.len;
    }
    return lead_idx;
}
