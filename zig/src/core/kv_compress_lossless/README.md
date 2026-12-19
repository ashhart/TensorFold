# Lossless KV page wire codec

This isolated host module encodes little-endian BF16 or FP16 bit patterns without floating point arithmetic.
It does not interpret, round or canonicalize values, including NaN payloads and signed zeros.
Pages must contain 1 to 32,768 elements (2 to 65,536 bytes). All storage belongs to the caller.
Readable and writable buffers must be disjoint; overlap is rejected before either buffer changes.

`maxEncodedSize(n)` returns the checked bound `56 + n`; page validation happens in `encodePage`.
Supply that full capacity even for compressible input, then retain only the receipt's `encoded_bytes`.
Decode requires the exact frame slice and enough output for the declared raw length.
On any decode error, all supplied output bytes are cleared, except overlap rejection, which changes neither buffer.
On success, bytes past the decoded page remain untouched.

## Version 1 header

The 56-byte header uses explicit little-endian integer reads and writes, without native casts or padding.

| Offset | Bytes | Field |
| --- | --- | --- |
| 0 | 4 | Magic `TFKV` |
| 4 | 2 | Version, 1 |
| 6 | 1 | Mode: 0 raw, 1 byte-plane RLE, 2 exponent-plane pack |
| 7 | 1 | Dtype: 0 BF16, 1 FP16 |
| 8 | 4 | Raw byte length, positive, even, at most 65,536 |
| 12 | 4 | Payload byte length |
| 16 | 32 | SHA-256 of the exact raw bytes |
| 48 | 8 | Caller-supplied metadata tag |

The caller must derive the expected metadata tag from its weight revision, layer, page identity and any other
compatibility keys, and retain that expectation independently of the received frame.
The tag is an opaque 64-bit identity, not a cryptographic authentication key; collisions remain possible.
SHA-256 detects content corruption but does not authenticate a malicious peer that can replace both data and digest.

## Payload

Raw mode copies bytes unchanged and requires payload length equal to raw length.
RLE mode concatenates the high-byte plane's PackBits stream with the low-byte plane's stream.
Each plane must produce exactly half the raw byte length, so no plane-length prefix is needed.
Tokens 0 through 127 introduce 1 through 128 literal bytes; tokens 129 through 255 introduce
128 through 2 copies of the following byte. Token 128 is refused.
Runs cannot cross a plane boundary, and bytes after both planes are refused.
The encoder emits repeats of at least three bytes, prefers them to literals, and splits at 128 bytes.
The decoder requires that canonical encoding, comparing a streaming re-encoding without allocating scratch.
This rejects token corruption that changes the compressed representation while preserving the raw digest.
Exponent-plane pack mode (mode 2) separates the pure sign-independent exponent plane (8 bits for BF16,
5 bits for FP16) from the sign and mantissa bits without floating-point arithmetic.
Its payload begins with a 1-byte flags field (common trailing zero mantissa shift in bits 0..3 and sign
mode in bits 4..5: mixed, all-positive or all-negative; bits 6..7 zero), a 1-byte active symbol count
minus one, a sparse sorted symbol table with nibble-packed length-limited canonical prefix lengths (at most
12 bits, exact Kraft equality 4096), the MSB-first zero-padded exponent bitstream, and the MSB-first
zero-padded sign/mantissa bitstream.
The decoder verifies exact Kraft equality, zero padding bits, SHA-256 of the decoded bytes, and canonical
re-encoding without allocating scratch.
The encoder chooses the strictly smallest payload among raw passthrough, byte-plane RLE and exponent-plane
pack; ties prefer raw over compressed and byte-plane RLE over exponent-plane pack.
The full wire size includes the 56-byte header even when raw fallback is selected.
Existing version 1 frames using modes 0 and 1 decode unchanged.

## Multi-page bundle framing (`TFKB` v1)

`encodeBundle`, `verifyBundle` and `decodeBundlePage` pack 1 to 1,024 `TFKV` page frames into a single
random-access wire bundle with zero heap allocation:

| Offset | Bytes | Field |
| --- | --- | --- |
| 0 | 4 | Magic `TFKB` |
| 4 | 2 | Version, 1 |
| 6 | 2 | Reserved, 0 |
| 8 | 4 | Page count (1 to 1,024) |
| 12 | 4 | Total bundle byte length |
| 16 | 8 | Caller-supplied bundle tag |
| 24 | 8 | Total uncompressed raw bytes across all pages |
| 32 | 32 | SHA-256 over header bytes 0..32 followed by directory and all page frames |

Immediately after the 64-byte header sit `page_count` contiguous 24-byte directory entries (frame offset,
frame length, raw length, mode, dtype, reserved 0, page metadata tag), followed by the tightly packed
`TFKV` page frames. `decodeBundlePage` decodes any single page in O(1) without decoding sibling pages,
while `verifyBundle` checks the whole-bundle SHA-256, strict directory contiguity and every page header.

The module adds no serving, spill or transfer integration. Its host fixtures establish byte preservation and
compression on synthetic Gaussian and correlated planes, without claiming checkpoint performance or competitor comparisons.
