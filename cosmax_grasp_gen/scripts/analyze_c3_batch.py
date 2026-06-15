"""Post-synthesis analysis for c3 (rubber-tip soft weight).

Reports per-entry contact distribution (tip vs distal vs other) and picks
representative entries for downstream lift verification:
  - "tip-pure"   : all contact_point_indices land on `_tip` links
  - "tip-mostly" : ≥80% land on `_tip`, rest on `_4` distal
  - "mixed"      : any contact on non-tip / non-_4 links (should be 0 here
                   given the soft weight = 0 on others; we still flag if so)

Outputs a summary table + the chosen lift indices to a small JSON.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def link_kind(link: str) -> str:
    if link.endswith("_tip"):
        return "tip"
    if link.endswith("_4"):
        return "distal"
    return "other"


def finger_idx(link: str) -> int | None:
    if link.startswith("rl_dg_") and len(link) > 6 and link[6].isdigit():
        f = int(link[6])
        if 1 <= f <= 5:
            return f
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True, help="path to c3 cube_6cm.npy")
    ap.add_argument("--cand_json", default=str(
        Path(__file__).resolve().parents[1]
        / "assets/hands/dg5fm/urdf/dg5fm_contact_candidates.json"))
    ap.add_argument("--out", required=True, help="output JSON with picks")
    ap.add_argument("--n_pick", type=int, default=3,
                    help="number of representative entries to pick for lift")
    args = ap.parse_args()

    cands = json.load(open(args.cand_json))
    idx_to_link: list[str] = []
    for link, pts in cands.items():
        idx_to_link.extend([link] * len(pts))

    data = np.load(args.npy, allow_pickle=True)
    n_entries = len(data)
    print(f"loaded {n_entries} entries from {args.npy}")

    rows = []
    for i, e in enumerate(data):
        cpi = list(e["contact_point_indices"])
        links = [idx_to_link[int(c)] for c in cpi]
        kinds = [link_kind(L) for L in links]
        fingers = sorted({finger_idx(L) for L in links} - {None})
        n_tip = kinds.count("tip")
        n_distal = kinds.count("distal")
        n_other = kinds.count("other")
        rows.append({
            "idx": i,
            "energy": float(e.get("energy", 0.0)),
            "E_fc": float(e.get("E_fc", 0.0)),
            "E_dis": float(e.get("E_dis", 0.0)),
            "n_tip": n_tip,
            "n_distal": n_distal,
            "n_other": n_other,
            "n_contact": len(cpi),
            "n_unique_fingers": len(fingers),
            "fingers": fingers,
            "links": links,
        })

    # Aggregate stats
    print("\n=== contact-kind distribution ===")
    tot_tip = sum(r["n_tip"] for r in rows)
    tot_distal = sum(r["n_distal"] for r in rows)
    tot_other = sum(r["n_other"] for r in rows)
    tot = tot_tip + tot_distal + tot_other
    print(f"  total contacts across {n_entries} entries: {tot}")
    print(f"    tip    {tot_tip:>5} ({100*tot_tip/tot:.1f}%)")
    print(f"    distal {tot_distal:>5} ({100*tot_distal/tot:.1f}%)  ← _4 housing")
    print(f"    other  {tot_other:>5} ({100*tot_other/tot:.1f}%)  ← should be 0")

    print("\n=== per-entry n_tip histogram (out of n_contact) ===")
    nt_counter = Counter(r["n_tip"] for r in rows)
    for k in sorted(nt_counter):
        print(f"  n_tip={k}: {nt_counter[k]:>3} entries")

    print("\n=== n_unique_fingers histogram ===")
    nf_counter = Counter(r["n_unique_fingers"] for r in rows)
    for k in sorted(nf_counter):
        print(f"  n_unique_fingers={k}: {nf_counter[k]:>3} entries")

    # Pick representatives, sorted by energy
    rows_sorted = sorted(rows, key=lambda r: r["energy"])
    picks: list[dict] = []
    seen_signatures: set = set()

    # Pick #1: best energy with n_tip == n_contact (tip-pure)
    for r in rows_sorted:
        if r["n_tip"] == r["n_contact"] and r["n_unique_fingers"] >= 3:
            sig = ("tip-pure-3F+", r["n_unique_fingers"])
            if sig not in seen_signatures:
                picks.append({"label": "tip-pure-3F+", **r})
                seen_signatures.add(sig)
                break

    # Pick #2: best energy with n_tip == n_contact and exactly 2 fingers
    for r in rows_sorted:
        if r["n_tip"] == r["n_contact"] and r["n_unique_fingers"] == 2:
            picks.append({"label": "tip-pure-2F", **r})
            break

    # Pick #3: best energy that mixes tip + distal (≥1 distal)
    for r in rows_sorted:
        if r["n_distal"] >= 1 and r["n_tip"] >= 1:
            picks.append({"label": "tip+distal-mixed", **r})
            break

    # Cap to n_pick
    picks = picks[: args.n_pick]

    print(f"\n=== picks for lift verification (n={len(picks)}) ===")
    for p in picks:
        print(f"  idx {p['idx']:>3}  {p['label']:<18}  "
              f"energy={p['energy']:.3f}  E_fc={p['E_fc']:.4f}  "
              f"n_tip={p['n_tip']}/{p['n_contact']}  "
              f"fingers={p['fingers']}  links={p['links']}")

    out = {
        "npy": args.npy,
        "n_entries": n_entries,
        "kinds_total": {"tip": tot_tip, "distal": tot_distal, "other": tot_other},
        "n_tip_hist": {str(k): v for k, v in sorted(nt_counter.items())},
        "n_fingers_hist": {str(k): v for k, v in sorted(nf_counter.items())},
        "picks": [{k: v for k, v in p.items() if k != "links"} for p in picks],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved picks → {args.out}")


if __name__ == "__main__":
    main()
