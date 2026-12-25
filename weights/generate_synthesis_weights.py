"""Generate and verify the 99 fixed-delay synthesis weights for J=4, delay=12.

Offline combination of the four-level half-axis inverse wavelet transform
(Chaplais et al., 2006) at target instant t = n - 12 yields 99 precomputed
synthesis terms: 43 approximation terms (A4) and 56 detail terms (2 in D1,
8 in D2, 19 in D3, 27 in D4).

Usage:
    python weights/generate_synthesis_weights.py
    python weights/generate_synthesis_weights.py --verify-c99
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from fractions import Fraction as Q
from functools import lru_cache
import math
from pathlib import Path
import re
import struct
import numpy as np

SYN = (
    ((-4, -3, -2, -1, 0), ("1/16", "1/24", "-1/4", "-3/8", "73/48"), (-1, 0), ("-1/2", "1/2")),
    ((-3, -2, -1, 0, 1), ("-1/16", "-1/24", "1/4", "3/8", "23/48"), (0, 1), ("1/2", "-1/2")),
    ((-2, -1, 0, 1, 2), ("-1/16", "1/24", "1/2", "5/8", "-5/48"), (0, 1), ("1/2", "-1/2")),
    ((3, 2, 1, 0, -1, -2), ("-1/16", "1/16", "1/2", "1/2", "1/16", "-1/16"), (1, 0), ("-1/2", "1/2")),
)


def float32_hex(value: float) -> str:
    """Return IEEE-754 binary32 big-endian hexadecimal string (0xXXXXXXXX)."""
    packed = struct.pack(">f", float(np.float32(value)))
    return f"0x{packed.hex().upper()}"


@lru_cache(maxsize=None)
def build_synthesis_plan(J: int = 4, delay: int = 12) -> dict:
    """Expand the J-level half-axis inverse transform at t = n - delay."""
    nodes: set[tuple[int, int]] = set()
    details: set[tuple[int, int]] = set()

    @lru_cache(maxsize=None)
    def expand(level_r: int, offset_t: int) -> dict[tuple[str, int, int], Q]:
        nodes.add((level_r, offset_t))
        if level_r == J:
            return {("A", level_r, offset_t): Q(1)}
        stride = 1 << level_r
        q = min(3, (-offset_t) // stride)
        a_off, a_w, d_off, d_w = SYN[q]
        terms: dict[tuple[str, int, int], Q] = defaultdict(Q)
        for off, w in zip(a_off, a_w):
            for key, val in expand(level_r + 1, offset_t + off * stride).items():
                terms[key] += Q(w) * val
        for off, w in zip(d_off, d_w):
            key = ("D", level_r + 1, offset_t + off * stride)
            details.add(key[1:])
            terms[key] += Q(w)
        return {k: v for k, v in terms.items() if v != 0}

    flat = expand(0, -delay)
    ordered = sorted(flat.items(), key=lambda kv: (0 if kv[0][0] == "A" else 1, kv[0][1], kv[0][2]))

    rows = []
    for idx, ((kind, level, offset_arrival), rational_weight) in enumerate(ordered, start=1):
        physical_f64 = float(rational_weight) * (2.0 ** (-level / 2.0))
        physical_f32 = float(np.float32(physical_f64))
        if kind == "A":
            branch = f"A{level}"
            boundary_state = "NA"
            shrink_mode = "none"
        else:
            branch = f"D{level}"
            stride = 1 << (level - 1)
            boundary_state = str(min(2, (-offset_arrival) // stride))
            shrink_mode = "block3" if (level <= 3 and offset_arrival + (1 << level) <= 0) else "single"
        rows.append(
            {
                "index": idx,
                "branch": branch,
                "level": 0 if kind == "A" else level,
                "offset_from_arrival": offset_arrival,
                "offset_from_target": offset_arrival + delay,
                "boundary_state_p": boundary_state,
                "shrink_mode": shrink_mode,
                "rational_normalized_weight": str(rational_weight),
                "weight_float32": f"{physical_f32:.8g}",
                "ieee754_hex": float32_hex(physical_f32),
                "_f32": np.float32(physical_f32),
                "_f64": physical_f64,
            }
        )
    return {
        "J": J,
        "delay": delay,
        "rows": rows,
        "nodes": sorted(nodes),
        "detail_nodes": sorted(details),
    }


def verify_recursive_equivalence(J: int = 4, delay: int = 12, seed: int = 0) -> float:
    """Verify exact equivalence against direct recursive four-level inverse transform."""
    plan = build_synthesis_plan(J, delay)
    rng = np.random.default_rng(seed)
    keys = [("A", r, t) for r, t in plan["nodes"] if r == J] + [("D", j, t) for j, t in plan["detail_nodes"]]
    leaves = {k: float(rng.uniform(-0.5, 0.5)) for k in keys}
    for k, v in list(leaves.items()):
        if k[0] == "D":
            leaves[k] = math.tanh(v) ** 3

    root2 = math.sqrt(2.0)

    @lru_cache(maxsize=None)
    def recursive_eval(r: int, t: int) -> float:
        if r == J:
            return leaves.get(("A", r, t), 0.0)
        s = 1 << r
        q = min(3, (-t) // s)
        a_off, a_w, d_off, d_w = SYN[q]
        acc = sum((float(Q(w)) / root2) * recursive_eval(r + 1, t + off * s) for off, w in zip(a_off, a_w))
        acc += sum((float(Q(w)) / root2) * leaves.get(("D", r + 1, t + off * s), 0.0) for off, w in zip(d_off, d_w))
        return acc

    direct = recursive_eval(0, -delay)
    combined = sum(
        row["_f64"] * leaves[(row["branch"][0], J if row["level"] == 0 else row["level"], row["offset_from_arrival"])]
        for row in plan["rows"]
    )
    return abs(direct - combined)


def verify_against_c99(rows: list[dict], c99_path: Path) -> None:
    """Check bit-exact agreement with gw_weight, gw_term_offset, and gw_term_level in gyro_wavelet_nbg.c."""
    src = c99_path.read_text(encoding="utf-8")

    def extract_array(decl: str) -> list[str]:
        m = re.search(rf"{re.escape(decl)}\s*=\s*\{{(.*?)\}};", src, flags=re.S)
        if not m:
            raise RuntimeError(f"Array not found in {c99_path}: {decl}")
        return [tok.strip() for tok in m.group(1).split(",") if tok.strip()]

    c_weights = [float.fromhex(tok.rstrip("fF")) for tok in extract_array("static const float gw_weight[99]")]
    c_offsets = [int(tok) for tok in extract_array("static const int8_t gw_term_offset[99]")]
    c_levels = [int(tok) for tok in extract_array("static const uint8_t gw_term_level[99]")]

    assert len(rows) == 99
    for i, row in enumerate(rows):
        c_hex = float32_hex(c_weights[i])
        assert c_hex == row["ieee754_hex"], f"Weight mismatch at index {i}: {c_hex} != {row['ieee754_hex']}"
        assert c_offsets[i] == row["offset_from_arrival"], f"Offset mismatch at index {i}"
        assert c_levels[i] == row["level"], f"Level mismatch at index {i}"


def export_csv(rows: list[dict], out_path: Path) -> None:
    fieldnames = [
        "index",
        "branch",
        "level",
        "offset_from_arrival",
        "offset_from_target",
        "boundary_state_p",
        "shrink_mode",
        "weight_float32",
        "ieee754_hex",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the 99 fixed-delay synthesis weights CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "synthesis_weights_99.csv",
        help="Destination CSV path.",
    )
    parser.add_argument(
        "--verify-c99",
        action="store_true",
        help="Verify bit-exact agreement against c99_embedded/src/gyro_wavelet_nbg.c.",
    )
    args = parser.parse_args()

    plan = build_synthesis_plan(J=4, delay=12)
    rows = plan["rows"]
    err = verify_recursive_equivalence(J=4, delay=12)
    assert err < 1e-15, f"Recursive equivalence error too large: {err}"

    branch_counts = defaultdict(int)
    for row in rows:
        branch_counts[row["branch"]] += 1
    assert branch_counts == {"A4": 43, "D1": 2, "D2": 8, "D3": 19, "D4": 27}, dict(branch_counts)

    if args.verify_c99:
        repo_root = Path(__file__).resolve().parent.parent
        verify_against_c99(rows, repo_root / "c99_embedded" / "src" / "gyro_wavelet_nbg.c")

    export_csv(rows, args.output)
    a4_dc_gain = sum(row["_f64"] for row in rows if row["branch"] == "A4") * (2.0 ** 2)
    print(f"Exported {len(rows)} synthesis weights to {args.output}")
    print(f"Branch counts         : {dict(branch_counts)}")
    print(f"Recursive equiv. err  : {err:.3e}")
    print(f"A4 DC gain (16*g^4*S) : {a4_dc_gain:.12f}")
    if args.verify_c99:
        print("C99 table parity      : PASS (99/99 bit-exact IEEE-754 binary32)")


if __name__ == "__main__":
    main()
