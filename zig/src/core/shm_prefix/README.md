# Shared prompt prefixes

Several TensorFold processes on one machine often start from the same system prompt.
This library lets one of them write a computed prefix to shared memory and the others read it there, without a second copy in host memory.
It knows nothing about models: a caller gives it names, page bytes and an opaque state, and gets the same bytes back.

## Who writes what

Each process owns one **segment** and is the only one that ever writes to it.
All other processes map it read-only, so a faulty reader cannot damage a prefix that others use.

| File | Holds | Written |
|---|---|---|
| `<owner>.idx` | a header and a table of 128-byte slots | by its owner, slot by slot |
| `<owner>.<serial>.ext` | the pages and the state of one cut | once, before anyone can see it |

The files lie in `<root>/<identity>/`. Both folders must belong to this user, with no access for others, and must not be links.
`identity` is a digest of all that decides a page's bits: the checkpoint, the arithmetic and the layout.
`abi.zig` has every offset.

## The index is a prefix tree

A page's name is a SHA-256 of every token up to its end, so a name stands for a whole path from the root.
A slot holds the name, where the bytes lie, the slot of the page before it, and how many cuts end there.
A lookup walks a prompt's names down from the first page, then takes the deepest cut that the prompt may resume from.

## Reading while the owner writes

Every slot has a generation counter (`seqlock.zig`).
The owner makes it odd, stores the slot's words, and makes it even again.
A reader takes the counter, the words and the counter once more, and uses the slot only if both counters are equal and even.
After 64 failed looks the lookup is a miss, so an owner that died halfway through a write delays nobody.

Extents need no lock because they never change.
The owner writes one under another name, makes it read-only and renames it. It clears the slots before it deletes the file.
A reader that still has the file mapped keeps its bytes; one that comes too late finds no file, which is a miss.

## What is checked before a byte is used

- The index header: magic, byte order, version, sizes, the file's length, the owner in the file's name, and the whole identity and page shape.
- Each slot: a known kind, and an offset and length that some extent could hold.
- Each extent: its header, its owner and serial, its real length, and that its owner can no longer write it.
- Each payload: aligned, past the header, whole inside the file, and equal to its 64-bit sum.

Anything that fails is a miss: the prompt is then computed as if nothing were shared.
The sums find damage. They do not stop another program with this user's rights, which could read this process's memory anyway.

## Limits

- A segment's extents stay within the cap its owner sets. The extent idle longest leaves first, and never one that a later cut still needs.
- Two processes that publish the same prefix each hold a copy: extents are shared for reading, not between owners.
- A killed process leaves its files behind. The next publisher under the same root removes them; files of a running process are never touched.
- Windows is refused: it has neither `flock` nor POSIX shared mappings.

`test-shm-prefix-host` runs the tests. They need no GPU.
