"""Convert one Chandra ACIS level-2 event file (FITS, optionally gzipped) to a
flat binary table that prepare.R reads.

    python3 -I analysis/bullet-cluster/fits2bin.py <evt2.fits[.gz]> <out_prefix>

Writes <out_prefix>.bin (little-endian float64, one row per event, columns in
the order given by "have" in the JSON) and <out_prefix>.json (header keywords:
exposure, live time, observation identifiers, and the sky-coordinate WCS of
the x and y columns). Uses only the Python standard library and numpy; the
FITS parsing follows the FITS 4.0 standard for binary tables (2880-byte
blocks, 80-character header cards, big-endian columns). Run with -I so that
nothing is imported from the current or the input directory.
"""
import gzip
import json
import re
import sys

import numpy as np


def read_hdus(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as fh:
        b = fh.read()
    off = 0
    hdus = []
    while off < len(b):
        hdr = {}
        while True:
            blk = b[off:off + 2880]
            off += 2880
            end = False
            for i in range(36):
                c = blk[i * 80:(i + 1) * 80].decode("ascii", "replace")
                k = c[:8].strip()
                if k == "END":
                    end = True
                    break
                if c[8:10] == "= ":
                    v = c[10:]
                    if v.strip().startswith("'"):
                        v = v.strip()[1:]
                        v = v[:v.find("'")].strip()
                    else:
                        v = v.split("/")[0].strip()
                    hdr[k] = v
            if end:
                break
        nax = int(hdr.get("NAXIS", "0"))
        bitpix = abs(int(hdr["BITPIX"]))
        size = 0
        if nax > 0:
            size = bitpix // 8
            for i in range(1, nax + 1):
                size *= int(hdr["NAXIS%d" % i])
            size += int(hdr.get("PCOUNT", "0"))
        data = b[off:off + size]
        off += ((size + 2879) // 2880) * 2880
        hdus.append((hdr, data))
    return hdus


CODE = {"L": ("u1", 1), "B": ("u1", 1), "I": (">i2", 2), "J": (">i4", 4),
        "K": (">i8", 8), "E": (">f4", 4), "D": (">f8", 8), "A": ("S1", 1)}


def table(hdr, data):
    n = int(hdr["NAXIS2"])
    w = int(hdr["NAXIS1"])
    nf = int(hdr["TFIELDS"])
    cols = {}
    pos = 0
    for i in range(1, nf + 1):
        name = hdr["TTYPE%d" % i].strip().lower()
        f = hdr["TFORM%d" % i].strip()
        m = re.match(r"(\d*)([A-Z])", f)
        rep = int(m.group(1) or 1)
        t = m.group(2)
        if t == "X":
            nb = (rep + 7) // 8
            dt = None
        else:
            dt, s = CODE[t]
            nb = s * rep
        cols[name] = (pos, dt, rep, nb)
        pos += nb
    assert pos == w, "row width mismatch"
    raw = np.frombuffer(data[:n * w], dtype=np.uint8).reshape(n, w)
    out = {}
    for name, (p, dt, rep, nb) in cols.items():
        if dt is None or rep != 1 or dt == "S1":
            continue
        out[name] = raw[:, p:p + nb].copy().view(dt).ravel()
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    hdus = read_hdus(src)
    hdr, data = [h for h in hdus if h[0].get("EXTNAME", "") == "EVENTS"][0]
    t = table(hdr, data)
    keep = ["time", "ccd_id", "chipx", "chipy", "x", "y", "energy"]
    meta = {k: hdr[k] for k in hdr
            if k in ("RA_NOM", "DEC_NOM", "ROLL_NOM", "EXPOSURE", "LIVETIME", "ONTIME",
                     "DTCOR", "OBS_ID", "DATE-OBS", "TSTART", "TSTOP", "OBJECT",
                     "INSTRUME", "DETNAM")
            or k.startswith("TC") or k.startswith("TTYPE")}
    meta["n"] = int(len(t["x"]))
    meta["have"] = [k for k in keep if k in t]
    arr = np.column_stack([t[k].astype("<f8") for k in meta["have"]])
    arr.astype("<f8").tofile(dst + ".bin")
    with open(dst + ".json", "w") as fh:
        json.dump(meta, fh, indent=0)
    print(src, meta["n"], meta["have"], meta.get("OBS_ID"), meta.get("LIVETIME"))
