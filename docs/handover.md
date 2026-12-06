# Conversation handover

Handing a conversation's prompt state from one server process to another (#2349). The routes are listed in the
[API reference](api.md):

| Route | What it does |
| --- | --- |
| `POST /v1/imprint/handover` | Make a handover scope; the token is shown once |
| `POST /v1/imprint/export` | Write this scope's prompt state to a bundle |
| `POST /v1/imprint/import` | Read a bundle into a scope (owner-only files, copied once) |
| `DELETE /v1/imprint/handover` | Forget this scope, its store and its bundle |

A server started with `--handover` and `--prompt-cache-disk DIR` (or `--learn-conversations`) can hand a conversation's
prompt state from one process to another. `--handover` is off unless given, and is refused at startup unless the disk
cache is also given. A server that already uses the disk cache and is started without `--handover` answers the four
routes below with 404 `{"error": {"message": "unknown path ..."}}`, the same body as any other unrecognised route.
Chat completions that omit `handover` keep their usual tokens and time to first token. A `handover` field on a chat
body is read only when `--handover` is on.

`POST /v1/imprint/handover` makes a scope. The body may be empty. The reply is `object: "imprint.handover"`, a 32-hex
`id`, a 64-hex `token` shown this once (the server keeps only its SHA-256), and `expires_in_seconds` (24 hours). A
later chat, export, import or delete names that pair as `"handover": {"id", "token"}`.

`POST /v1/imprint/export` takes a chat body plus `handover`. It writes the longest kept state for that prompt into
`<learn-dir>/handovers/<id>` and answers `object: "imprint.export"`, `id`, `tokens` and `identity`.

`POST /v1/imprint/import` takes a chat body plus `handover`. The handovers root is opened with no-follow, must be this
uid with no group or world write, and must not be a symlink; the bundle's id directory, store directory and each file
must be this uid with no group or world bits, and none of them may be a symlink. Listed store files are hashed while
copied into a private 0700 tree created relative to that root handle; the store then opens only that copy. A 2.00 GiB
state hashed while copied in 7.6 s, with 2.00 GiB peak extra disk, removed when the import ends. The reply is
`object: "imprint.import"`, `id` and `loaded_tokens`. A bundle is single use: a successful import removes it, so a
third session imports the second session's own export.

`DELETE /v1/imprint/handover` with `{"id", "token"}` forgets the scope, its store and its bundle and answers
`object: "imprint.handover.deleted"`.

A chat completion with `"handover": {"id", "token"}` runs in that scope's private store. When the handed-over state
fails to read, the import answers 422 `handover_corrupt`; when it fails to restore, the chat answers 409
`handover_not_loaded` before any token. After either, every chat in that handover answers 409 `handover_not_loaded`,
and a shorter state of the same prompt kept in RAM, in the scope or in the shared cache, never stands in. An import
whose bundle is missing (404) or whose token is not the bundle's (403) leaves the id unknown on that server.

When `--handover` is on and the engine keeps no prompt states, or keeps them without handover scopes, the four routes
answer 501 `handover_unsupported`.

| Status | Code | When |
| --- | --- | --- |
| 404 | `handover_not_found` | no scope for this id |
| 403 | `handover_denied` | token mismatch, expired, or the id is taken with another token |
| 409 | `handover_foreign_build` | the bundle was made by another build or model |
| 409 | `handover_not_loaded` | a chat in a handover whose state failed to read or restore |
| 422 | `handover_corrupt` | the bundle failed its check, or its state is not a prefix of this prompt |
| 404 | `handover_no_state` | this scope holds no state for this prompt |
| 503 | `handover_no_room` | no room for another scope or state |
| 503 | `handover_unanswered` | the engine did not answer in time |
| 501 | `handover_unsupported` | this engine keeps no prompt states it can hand over |
| 400 | `handover_required` | export or import omitted `handover` |
