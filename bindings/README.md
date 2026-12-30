# Bindings

[`include/tensorfold.h`](../include/tensorfold.h) is one small C ABI for running a model inside your own process:
open it, stream replies through a callback, close it. Two libraries export it. Run `zig build --release=fast` in the
library's folder to build it:

| Library | Folder | Runs on |
|---|---|---|
| `libmlxtf.dylib` | `engines/mlx_tf` | Metal, Apple silicon |
| `libvulkantf.so`, `vulkantf.dll` | `engines/vulkan_tf` | Vulkan, Linux and Windows |

Through this ABI, Qwen4 (`qwen4_moe`, `qwen4_exp`) opens on Metal only, in a `libmlxtf.dylib` built with the native
Qwen4 engine. Other models open as in the library above. Build it from the repository root, into the folder where the
bindings look:

```sh
zig build mlx-qwen4-build --release=fast --prefix engines/mlx_tf/zig-out
```

The main `tensorfold` engine (CUDA, HIP, XPU and its own Metal path) is a server and does not export this ABI: use its
[HTTP API](../docs/api.md). Parallel streams, serving and conversion stay in each engine's own header.

Each binding is one file with no dependencies, so you can copy it into a project; Swift also needs the header. Python
and JavaScript load the library that `TENSORFOLD_LIB` names, or this checkout's build of it. They never look in the
current directory.

## Python

```python
from tensorfold_abi import Engine

with Engine("/models/qwen") as engine:
    for token in engine.stream("Why is the sky blue?", max_tokens=200, use_chat_template=True):
        print(token.text, end="", flush=True)
    first_line = engine.generate("Name three moons.", on_token=lambda token: "\n" not in token.text)
    print(first_line.text, first_line.stats.tok_per_sec)
```

`stream` runs the engine on a thread, and leaving the loop stops it. If you keep the generator in a variable, call its
`close()`. `generate` calls `on_token` on your thread and returns the text, bytes, token ids and stats. On the main
thread, Ctrl-C stops either one as `False` would and is raised in your code. The exception is a stream that a `break` is
still stopping: Python then only prints the Ctrl-C.

## JavaScript

```js
import { open } from "./tensorfold.mjs";

const engine = await open("/models/qwen");
engine.generate("Why is the sky blue?", {
  maxTokens: 200,
  onToken: ({ text }) => { process.stdout.write(text); },
});
engine.close();
```

It needs a runtime with FFI: Bun, Deno (`--allow-ffi --allow-read --allow-env`) or Node.js 26.1 or newer. The first
Node.js versions with FFI also need `--experimental-ffi`. `generate` blocks its thread, so call it from a worker in a
server. Keep the braces in `onToken`: `write` returns `false` when its buffer is full, and `false` stops the reply.

## Rust

```rust
use std::{io::Write, ops::ControlFlow, path::Path};
use tensorfold_abi::{Engine, Options, Utf8Stream};

let mut engine = Engine::open(Path::new("/models/qwen"), None, 0)?;
let mut utf8 = Utf8Stream::default();
engine.generate(b"Why is the sky blue?", &[], &Options::default(), |token| {
    print!("{}", utf8.push(token.bytes));
    if std::io::stdout().flush().is_ok() { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
})?;
```

Tell the linker where the library is, for example `RUSTFLAGS="-L engines/vulkan_tf/zig-out/lib"`.

## Swift

```swift
import Foundation
import Tensorfold

let engine = try Engine(model: "/models/qwen")
let options = Options(maxTokens: 200, useChatTemplate: true)
for try await token in engine.stream("Why is the sky blue?", options: options) {
    print(token.text, terminator: "")
    fflush(nil)
}
let firstLine = try engine.generate("Name three moons.") { !$0.text.contains("\n") }
print(firstLine.text, firstLine.stats.tokPerSec)
```

Your `Package.swift` needs `platforms: [.macOS(.v14)]` or later, `.package(path: "tensorfold/bindings/swift")` in its
dependencies, and `.product(name: "Tensorfold", package: "swift")` in the target that uses it. Then tell the linker
where the engine is:

```sh
lib="$PWD/tensorfold/engines/mlx_tf/zig-out/lib"
swift build -Xlinker "-L$lib" -Xlinker -rpath -Xlinker "$lib"
```

`stream` runs the engine on a thread of its own, which starts with the loop. Leaving the loop or cancelling its task
stops the reply at the next token, and the engine's next call waits for that. A second loop over the same stream writes
a new reply. `generate` blocks its thread, so an app should call it off the main thread.

Without the package, add `Tensorfold.swift` to your target, include `tensorfold.h` in its bridging header and link
`mlxtf`. This does not suit a target that puts all its code on the main actor by default, as new Xcode 26 apps do: use
the package there.

## C

```sh
cc -I include bindings/c/example.c -L engines/vulkan_tf/zig-out/lib -lvulkantf -o example
LD_LIBRARY_PATH=engines/vulkan_tf/zig-out/lib ./example /models/qwen "Why is the sky blue?"
```

On a Mac, link `-lmlxtf` from `engines/mlx_tf/zig-out/lib` and set `DYLD_LIBRARY_PATH`.

## Rules of the ABI

- Tokens arrive in order, on the thread that called `tensorfold_generate`, before it returns. The end token is not sent
  unless `stop_on_eos` is off.
- A token's bytes arrive as the engine decoded them, last only for the call and may hold part of a character. The
  bindings copy them; Python and JavaScript also give `text`, which holds each character back until its last byte
  arrives.
- Returning 0 (`False`, `false`, `Break`) ends the reply: no more calls, and the result is still a success.
- On Metal, a stop does not always save the work. A drafted reply, and most greedy replies to prompts of 96 tokens or
  more, are still computed up to the end token or `max_tokens` before `generate` returns. The extra tokens are dropped.
- An exception or a panic in a callback stops the reply and comes out of the binding's `generate`.
- A failed `generate` may already have delivered tokens. Its stats are not written.
- Each binding names the codes of the header: `Code.TOO_LONG` in Python, `CODES.TOO_LONG` in JavaScript,
  `code::TOO_LONG` in Rust and `Code.tooLong` in Swift.
- An engine takes one call at a time and must not be called from its own callback. The bindings enforce both.
- `temperature` is 0 or more, `top_p` above 0 and up to 1, `min_p` 0 to 1, `repetition_penalty` above 0, all finite.
  Anything else is refused with -8, where the engines' own `mlxtf_*` and `vktf_*` functions may ignore the value.
- Qwen4 replies are greedy, one token a step without drafts. A `temperature` above 0, a penalty or `stop_on_eos` off is
  refused with -8, images with -10, and a `draft_path` fails the open. A turn's end token always ends the reply.
  Without `use_chat_template`, marks such as `<|im_start|>` in a Qwen4 prompt stay plain text. Other models read them as
  control tokens.
- On Vulkan, a quantized GGUF opens with 16-bit weights. They take more memory than the 4-bit tiles `vktf_load` makes,
  but the model is not rounded to 4 bits a second time. Inkling 2 is the exception: the engine always packs it.

## Changing the ABI

Edit the header, then rewrite what is generated from it: the types, defaults, codes and function tables of each binding,
between two marks in its file.

```sh
python3 bindings/generate_bindings.py          # rewrite them
python3 bindings/generate_bindings.py --check  # only name the files that are out of date
```

- A new option reaches every binding this way, with its default. A new function still needs a method written by hand.
- A change to a struct, a function or a code needs a new `TENSORFOLD_ABI_VERSION`. The script writes nothing until it
  has one, because old bindings would misread a library that claims their version. Comments, defaults and the order of
  functions are free.
- [`c/abi_check.c`](c/abi_check.c) records the current version: every size, offset, code and signature. Compile it with
  your own compiler and flags to confirm that they agree with the bindings.
- The engines' structs, exports and `abi_version` (`engines/*/src/c_api*.zig`) and `c/fake_engine.c` are edited by hand.
  The tests compare the engines with the header.

## Tests

`python3 -m pytest bindings` needs no model, GPU or engine build. It streams a scripted reply through each binding and
checks all five, and both engines' exports, against the header.

A part is skipped when its tool is missing, and Windows skips the parts that build C code. `CC`, `CXX`, `RUSTC`,
`SWIFT`, `SWIFTC`, `NODE`, `BUN` and `DENO` each name the command to use, such as `CC="zig cc"` and `CXX="zig c++"`.
`tensorfold.test.mjs` uses stand-ins for each runtime's FFI module. The other checks call a compiled `fake_engine.c`,
which prints back every option it received, so a field at a wrong offset shows. They need a C compiler.
