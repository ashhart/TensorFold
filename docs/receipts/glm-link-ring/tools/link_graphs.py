"""link_graphs.py OUT: each rank's TF_GLM_LINK_GRAPHS files for a ring of four (rank r's link-rank{r}-prev.xml and
link-rank{r}-next.xml).

A link's communicator is a two-rank ring out to the neighbour and back over that one cable, so both <net dev> of a
channel name the same NIC: the one whose cable reaches that neighbour, as an index in NCCL's NIC order on that host
(its "NET/IB : Using [0]... [1]..." line). The sender is the link's rank 0: a rank is 0 on its next link, 1 on its
previous one. The rest copies NCCL's own ring search for the world's communicator on the same hosts (dump it with
NCCL_GRAPH_DUMP_FILE): pattern 4, crossnic, the channel count, the speeds and the path types.
"""
import pathlib
import sys

# rank: (NICs toward the previous rank, NICs toward the next rank); the channels take each tuple's NICs in turn.
# Here a port is two NICs (its two PCIe functions, dev p and p + 2); with a NIC pair per link, list the pair's NICs.
RING = {0: ((0, 2), (1, 3)), 1: ((1, 3), (0, 2)), 2: ((1, 3), (0, 2)), 3: ((0, 2), (1, 3))}
NCHANNELS = 4
HEAD = ('<graphs version="1">\n  <graph id="0" pattern="4" crossnic="1" nchannels="%d" speedintra="0.24" speedinter="0.24"'
        ' latencyinter="0" typeintra="LOC" typeinter="P2C" samechannels="1">\n' % NCHANNELS)


def link(rank, which):
    nics, link_rank = (RING[rank][1], 0) if which == "next" else (RING[rank][0], 1)
    out = HEAD
    for c in range(NCHANNELS):
        dev = nics[c % len(nics)]
        out += ('    <channel>\n      <net dev="%d"/>\n      <gpu dev="0" rank="%d"/>\n      <net dev="%d"/>\n'
                '    </channel>\n' % (dev, link_rank, dev))
    return out + "  </graph>\n</graphs>\n"


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for r in RING:
        for w in ("prev", "next"):
            (out / ("link-rank%d-%s.xml" % (r, w))).write_text(link(r, w), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
