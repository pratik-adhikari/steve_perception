"""Taught objects (object library): which of them a segmented object is, from its appearance fingerprints.

A taught object is a target profile YAML (steve_wbc config/targets/<name>.yaml, written by steve_wbc's
object_teacher) plus <name>_views.npz next to it: the SAM fingerprints of its views ("emb", N x 256, L2-normalised,
see model_server gsam embed) and their colour signatures ("sig", N x appearance.SIZE). The profile also holds the
fingerprint threshold calibrated from its own views ("match_threshold").

    lib = ObjectLibrary.load(targets_dir)            # every profile that has views
    m = lib.match(embedding, "white_mug")            # -> Match(score, other, other_score, ok, why)

An object counts as the target only when it is BOTH like the target (score >= its threshold) AND clearly more
like it than like any other taught object (fingerprint lead + COLOUR_WEIGHT x colour lead >= margin): a look-alike that was taught too is
refused rather than picked. Pure NumPy + PyYAML (runs in the system Python of the detector and the teacher).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from steve_perception.utils.appearance import similarity

MARGIN = 0.03          # the target must beat every other taught object by this much (cosine similarity)
THRESH_SLACK = 0.03    # threshold = the views' leave-one-out similarity minimum minus this
THRESH_RANGE = (0.80, 0.95)  # never below (anything small looks ~0.8 alike) / above (no view would pass)


def views_path(profile_path, profile=None):
    """<name>_views.npz of a profile YAML (or the file its 'views' entry names)."""
    p = Path(profile_path)
    prof = profile or {}
    name = prof.get("views") or (prof.get("extra") or {}).get("views") or f"{p.stem}_views.npz"
    return p.parent / name


def calibrate_threshold(emb):
    """Fingerprint threshold from an object's own views (N x 256): how alike each view is to the nearest OTHER view
    (leave-one-out), the lowest of those minus THRESH_SLACK, clipped to THRESH_RANGE. One view: the range's low end."""
    E = np.asarray(emb, float)
    if len(E) < 2:
        return THRESH_RANGE[0], []
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    loo = S.max(axis=1)
    return float(np.clip(loo.min() - THRESH_SLACK, *THRESH_RANGE)), [float(v) for v in loo]


# The SAM fingerprint alone hardly separates small objects: a blue pasta box is 0.91 like the red ball, while the box's own
# untaught sides are only 0.89-0.94 like its taught ones (71 saved robot frames, 2026-12-22). The colours do separate them:
COLOUR_MIN = 0.5       # colour signature below this (best taught view): not that object
COLOUR_STRONG = 0.7    # ... at least this alike the target: the fingerprint may be RELAX below the threshold (a side of a
RELAX = 0.06           #     printed box that was not taught), unless the threshold was set by hand
COLOUR_SLACK = 0.12    # an object's own colour minimum: how alike its views' colours are (leave-one-out), minus this, within
COLOUR_RANGE = (COLOUR_MIN, 0.75)  # these. A yellow box is 0.52-0.66 like the beige milk box, the box itself 0.84-0.99: with
#                        0.5 for every object the yellow one was taken for it (robot 2026-12-25 13:51)
COLOUR_LEAD = 0.15     # with such a colour match another taught object is a rival only if its colours fit nearly as well (within this): a
#                        beige milk carton, 0.99 alike in colour and 0.96 by fingerprint, was refused for a silver-red can at
#                        0.74 and 0.95 (robot 2026-12-25)

COLOUR_WEIGHT = 0.2    # the lead over a look-alike = fingerprint lead + this x colour lead: colours settle a near tie. Taught views,
#                        each left out in turn (2026-12-28): milk 15 -> 23 of 24 known, can 21 -> 26 of 26, nothing taken
#                        for another object; with 0.5 a milk view passed for the can

SIZE_WEIGHT = 0.1      # ... + this x size lead (log ratio of the apparent size to the nearest taught view's): milk 23 -> 24 of 24,
#                        18 -> 21 with the neighbouring views left out too, nothing taken for another object
SIZE_OUTLIER = 2.0     # a view this many times larger than the object's median view shows the table, not the object: not used
#                        (corny views of 28-31 cm among 8-13 cm made the beige milk box look like it)


def calibrate_colour(sig):
    """Colour signature minimum of an object from its own views (COLOUR_SLACK, COLOUR_RANGE)."""
    if sig is None or len(sig) < 3:
        return COLOUR_MIN
    loo = [max(similarity(a, b) for j, b in enumerate(sig) if j != i) for i, a in enumerate(sig)]
    return float(np.clip(min(loo) - COLOUR_SLACK, *COLOUR_RANGE))


@dataclass
class Match:
    score: float          # best similarity to one of the target's views
    other: str            # the most alike OTHER taught object ("" if none)
    other_score: float    # ... its best similarity
    ok: bool
    why: str              # reason when not ok
    like: bool = False    # like the target itself (threshold, colours), whether or not another taught object is as well


class ObjectLibrary:
    def __init__(self, objects):
        self.objects = objects  # name -> {"emb": N x 256, "sig": N x S | None, "threshold": float, "profile": dict}

    @classmethod
    def load(cls, folder):
        import yaml
        objects = {}
        for y in sorted(Path(folder).glob("*.yaml")):
            try:
                prof = yaml.safe_load(y.read_text()) or {}
            except Exception:
                continue
            v = views_path(y, prof)
            if not v.is_file():
                continue
            d = np.load(v)
            emb = np.asarray(d["emb"], float)
            if emb.ndim != 2 or not len(emb):
                continue
            sizes = np.asarray(d["sizes"], float) if "sizes" in d else None
            sig = np.asarray(d["sig"], float) if "sig" in d else None
            if sizes is not None and len(sizes) == len(emb):
                keep = sizes <= SIZE_OUTLIER * np.median(sizes)
                if keep.sum() >= 3:
                    emb, sizes = emb[keep], sizes[keep]
                    sig = sig[keep] if sig is not None and len(sig) == len(keep) else sig
            objects[prof.get("name", y.stem)] = {
                "colour_min": calibrate_colour(sig),
                "emb": emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9),
                "sig": sig,
                "sizes": sizes,
                "threshold": float(prof.get("match_threshold") or (prof.get("extra") or {}).get("match_threshold")
                                   or calibrate_threshold(emb)[0]),
                "profile": prof}
        return cls(objects)

    def names(self):
        return list(self.objects)

    def score(self, emb, name):
        e = np.asarray(emb, float)
        e = e / max(np.linalg.norm(e), 1e-9)
        return float(np.max(self.objects[name]["emb"] @ e))

    def colour(self, sig, name):
        """Best colour similarity of `sig` to one of the object's views (not to their mean: each side of a printed box has
        its own colours); None without a signature on either side."""
        S = self.objects[name]["sig"]
        if sig is None or S is None or not len(S):
            return None
        return max(similarity(s, sig) for s in S)

    def size_off(self, size, name):
        """|log ratio| of an apparent size [m] to the nearest of the object's views; None without sizes."""
        S = self.objects[name].get("sizes")
        if not size or S is None or not len(S):
            return None
        return float(np.min(np.abs(np.log(np.asarray(S) / size))))

    def match(self, emb, target, margin=MARGIN, sig=None, size=None):
        """sig: the candidate's colour signature — taught objects of clearly other colours are no rivals, and a strong
        colour match relaxes the fingerprint threshold (COLOUR_STRONG / RELAX). size: its apparent size [m]."""
        if target not in self.objects:
            return Match(0.0, "", 0.0, False, f"'{target}' has no taught views")
        if emb is None:
            return Match(0.0, "", 0.0, False, "no fingerprint")
        s = self.score(emb, target)
        c = self.colour(sig, target)
        least = max(COLOUR_MIN, c - COLOUR_LEAD) if c is not None and c >= COLOUR_STRONG else COLOUR_MIN
        rival = lambda n: (lambda r: r is None or r >= least)(self.colour(sig, n))
        others = [(self.score(emb, n), n) for n in self.objects if n != target and rival(n)]
        so, on = max(others) if others else (0.0, "")
        o = self.objects[target]
        thr = o["threshold"]
        if c is not None and c >= COLOUR_STRONG and not (o["profile"].get("extra") or {}).get("threshold_manual"):
            thr = min(thr, max(THRESH_RANGE[0], thr - RELAX))
        if s < thr:
            return Match(s, on, so, False, f"not {target} ({s:.2f} < {thr:.2f})")
        for n in self.objects:  # clearly the colours of another taught object that it is like as well
            r = self.colour(sig, n) if n != target and c is not None else None
            if r is not None and r >= max(COLOUR_STRONG, c + COLOUR_LEAD) and self.score(emb, n) >= self.objects[n]["threshold"]:
                return Match(s, n, self.score(emb, n), False, f"the colours of {n} ({c:.2f} vs {r:.2f})")
        if c is not None and c < o.get("colour_min", COLOUR_MIN):
            return Match(s, on, so, False, f"other colours than {target} ({c:.2f} < {o['colour_min']:.2f})")
        for sn, n in sorted(others, reverse=True):
            r = self.colour(sig, n) if c is not None else None
            lead = s - sn + (COLOUR_WEIGHT * (c - r) if r is not None else 0.0)
            z, zn = self.size_off(size, target), self.size_off(size, n)
            lead += SIZE_WEIGHT * (zn - z) if z is not None and zn is not None else 0.0
            if lead < (0.0 if s - sn >= margin else margin):  # a clear fingerprint lead: only much better colours undo it
                seen = f", colours {c:.2f} vs {r:.2f}" if r is not None else ""
                return Match(s, n, sn, False, f"as much like {n} ({s:.2f} vs {sn:.2f}{seen})", like=True)
        return Match(s, on, so, True, "", like=True)
