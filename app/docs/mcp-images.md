# MCP image results

Validated MCP `image` content is retained with the tool's persisted API message. PNG,
JPEG, GIF, and WebP content must have canonical base64 and a matching format signature.
Each tool result accepts at most four images, 2 MiB per image and 4 MiB total. Invalid,
unsupported, or excess images keep the textual result but do not become image inputs.
The app does not fetch remote URLs from tool image results.

For the Chat Completions transport, the provider receives a text tool response followed
by a labelled user image message after all adjacent tool responses. This preserves
tool-call pairing and identifies images as untrusted tool data. A vision-capable model
and provider are required to interpret the image; the image label does not grant tool
content any authority. Older tool images are removed by the existing compaction pre-pass
even when their text was already prepared for storage. Delegated CLI transports retain
the textual image description and do not gain an image transport from this change.

## Validation

`mcp-images.test.ts` runs the real agent loop against a local OpenAI-compatible fixture
and checks persisted images, the next provider request, tool ordering, limits, and
compaction. These are integration checks; they do not claim visual recognition quality
on a particular model.
