#!/bin/bash
# Rebuild the run directories the analysis scripts read (each arm's .jsonl next to its .server.log trace) from this receipt.
# usage: unpack.sh DEST   then: RUNS=DEST/campaign python3 -I fixedcheck.py fixed11-text text 11
set -e
D=${1:?usage: unpack.sh DEST}; H=$(dirname $(readlink -f $0))/..
for s in campaign seeded long8 confirm; do
  mkdir -p $D/$s; cp $H/requests/$s/*.jsonl $D/$s/
  for t in $H/traces/$s/*.trace.xz; do xz -dc $t > $D/$s/$(basename $t .trace.xz).server.log; done
done
for g in code deep text; do ln -sf ../campaign/f0-$g.jsonl $D/confirm/f0-$g.jsonl; ln -sf ../campaign/f0-$g.server.log $D/confirm/f0-$g.server.log; done
ln -sf sf0-text.jsonl $D/seeded/f0-text.jsonl; ln -sf sf0-text.server.log $D/seeded/f0-text.server.log
ln -sf shead-text.jsonl $D/seeded/head-fwd-text.jsonl; ln -sf shead-text.server.log $D/seeded/head-fwd-text.server.log
