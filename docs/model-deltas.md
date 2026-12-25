# Model deltas

`tensorfold delta` updates a model from a small file that holds only what changed. `diff` compares the old model with
the new one and writes that file, a pack. `apply` builds the new model from the old one and the pack, as a new folder.
The old model is never changed. Every file built is compared with its SHA-256 digest before the new folder gets its
name, so you end up with exactly the new model or with nothing.

## Make a pack

```sh
tensorfold delta diff ./flash-rev1 ./flash-rev2 -o flash-rev2.tfdelta
```

This is what it prints for a made-up 32 MiB model in which three tensors were tuned, one was added and one dropped:

```text
wrote flash-rev2.tfdelta: 110.48KiB for a model of 32.01MiB
               parts       model        pack
  unchanged       13    26.00MiB          0B
  patched          5     6.00MiB   100.29KiB
  new              1     8.00KiB     8.00KiB
  dropped          1         16B          0B
digest of ./flash-rev1: 4928be902f5513e609413683b0a02ffa84f09ffd19df78e4acdf297b17138f48
digest of ./flash-rev2: 87bf058f6ee017ef57eb475bfd7531e1cc4fdbd4a4a6666fb254f133d2e96455
to build it: tensorfold delta apply ./flash-rev1 flash-rev2.tfdelta -o NEW --expect 87bf058f6ee017ef57eb475bfd7531e1cc4fdbd4a4a6666fb254f133d2e96455
```

A part is a tensor, a file's tensor table or a file that is not weights. Unchanged parts are named by digest and not
stored. Patched ones are stored as the difference from their old bytes, and new ones whole.

If others will use the pack, put the new model's digest where they already trust you, such as the model card.

## Build the new model

```sh
tensorfold delta apply ./flash-rev1 flash-rev2.tfdelta -o ./flash-rev2 --expect 87bf058f6ee017ef57eb475bfd7531e1cc4fdbd4a4a6666fb254f133d2e96455
tensorfold serve ./flash-rev2
```

`--expect` takes the new model's digest from its publisher. Without it, `apply` checks against the digests in the pack:
that finds any damage, but anyone can make a pack whose own digests agree.

Either command takes a model folder or a model in the Hugging Face cache, written `owner/name` or
`owner/name@revision`. The result is always a plain folder, so serve it by its path.

The folder is built under the hidden name `.flash-rev2.partial` and renamed once everything has been checked. A run that
fails removes it. Nothing that already exists is ever replaced.

The digest covers every file's path and content. To compute it yourself, or to read a pack without TensorFold, see
[the pack format](../zig/src/formats/tfdelta/README.md).

## When it refuses

The message says what is wrong and names the file or folder. With `--json` it comes with one of these codes:

| Code | What happened | What to do |
| --- | --- | --- |
| `WrongBase` | the old model is not the one the pack starts from | get the revision whose digest the message shows |
| `WrongTarget` | the pack makes another model than the one `--expect` names | get the pack from the publisher again |
| `CorruptPack` | the pack is damaged | download it again |
| `NotDeltaPack`, `UnsupportedPackVersion` | the file is no pack, or a newer version of the format | check the file, or update TensorFold |
| `DestinationExists` | the name after `-o` is taken | choose another name |
| `StagingExists` | `.NAME.partial` is there: another run is going, or one was stopped | delete it if no run is going |
| `Busy` | another TensorFold process is changing the model | wait for it to finish |
| `CheckpointChanged` | a model file changed while it was read | run it again |
| `UnsupportedPath`, `UnsupportedEntry` | the model holds a name, a link or a device that a pack cannot | rename it or take it out |
| `OutputInsideModel` | the result would land inside one of the models | put it in another folder |
| `NoSpaceLeft` | the disk is full; the partial result has been removed | free some space |

## For scripts

The exit code is 0 when the work is done, 1 when it is refused or fails, and 2 when the command line is wrong.
`--json` prints one line on stdout; progress and notes stay on stderr.

- Both commands: `ok`, `path`, `id` (the pack's), `target_sha256`, and `durable`, which is false when the result is
  complete but its folder could not be flushed to disk.
- `diff` adds `source_sha256`, `pack_bytes`, `target_bytes`, a count of `ops`, `bytes` and `payload_bytes` under each of
  `copied`, `patched`, `added` and `dropped`, and two warnings: `unreadable_weight_files` and `missing_weight_files`.
- `apply` adds `files`, `bytes`, and `expected`, which is true when `--expect` was given.
- A failure is `{"ok":false,"code":"WrongBase","error":"..."}`.

## Limits

- What a pack saves depends on the update. A model whose every weight was retrained can need a pack almost as large as
  the model.
- `apply` needs room for the whole new model beside the old one.
- `diff` reads both models in full, and `apply` reads and writes the whole new model, so large ones take minutes.
- Files and folders whose names start with `.` are left out.
- A model that is a single GGUF file must be in a folder of its own.
- If you stop a run with Ctrl-C, its `.NAME.partial` stays. The next run names it, and you can delete it.
- NFS and a few other file systems have no rename that refuses to replace. There the name is checked just before the
  rename, so a file made in that instant could be lost.
- `tensorfold pull` does not fetch packs yet.
