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
| 6 | 1 | Mode: 0 raw, 1 byte-plane RLE |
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
Compression must strictly reduce payload size; ties and expansion use raw mode.
The full wire size includes the 56-byte header even when raw fallback is selected.

The module adds no serving, spill or transfer integration. Its host fixtures establish byte preservation and
compression on synthetic correlated planes, without claiming checkpoint performance or competitor comparisons.
