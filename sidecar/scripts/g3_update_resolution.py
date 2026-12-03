"""G3: update-resolution gate for the Qwen3.5 sidecar path.

Evaluates the M3 experiment results (sidecar/results/m3_update_resolution.json)
against the milestone criteria. JSON parsing only -- safe to run on the dev
box; no model, no torch.

Criteria (fixed before looking at results, mirroring the olmicro U1/U2 gates):
  C1 ground truth: replay_no_old new_wins_share == 1.0 in every cell
     (with the old statement absent, the new value must always win).
  C2 problem exists: baseline new_wins_share < 0.95 in every cell
     (on the sidecar path the stale value competes with the update).
  C3 oracle fixes it: oracle_retire AND oracle_redirect new_wins_share
     >= 0.95 in every cell.
  C4 control: oracle_reverse share <= baseline share in every cell AND
     reverse recovery ratio < 0 (swapping rows the wrong way must not help).
  C5 magnitude: recovery ratio of retire and redirect > 0.5 in every cell
     (overlay recovers more than half of the replay-vs-baseline margin gap).
  C6 sanity: sidecar_tokens == thread_len in every cell (the store captured
     the whole thread), and per-pair store cosines are in (0.5, 1.0)
     (old/new spans similar but not identical -- M4 detection groundwork).

Usage: python3 sidecar/scripts/g3_update_resolution.py [path-to-json]
Exit 0 = G3 PASS, 1 = FAIL.
"""
import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "results" / "m3_update_resolution.json"


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    data = json.loads(path.read_text())
    cells = data["cells"]
    fails = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        status = "OK " if ok else "FAIL"
        print(f"[{status}] {name}{(': ' + detail) if detail else ''}")
        if not ok:
            fails.append(name)

    print(f"G3 gate on {path}  ({len(cells)} cells)")
    for c in cells:
        tag = f"g1={c['gap1']} g2={c['gap2']}"
        arms = c["arms"]
        share = {k: v["summary"]["new_wins_share"] for k, v in arms.items()}
        rec = c["recovery"]

        check(f"{tag}: C1 replay share == 1.0", share["replay_no_old"] == 1.0,
              f"share={share['replay_no_old']:.3f}")
        check(f"{tag}: C2 baseline share < 0.95", share["baseline"] < 0.95,
              f"share={share['baseline']:.3f}")
        check(f"{tag}: C3 retire share >= 0.95", share["oracle_retire"] >= 0.95,
              f"share={share['oracle_retire']:.3f}")
        check(f"{tag}: C3 redirect share >= 0.95", share["oracle_redirect"] >= 0.95,
              f"share={share['oracle_redirect']:.3f}")
        check(f"{tag}: C4 reverse <= baseline", share["oracle_reverse"] <= share["baseline"],
              f"reverse={share['oracle_reverse']:.3f} baseline={share['baseline']:.3f}")
        check(f"{tag}: C4 reverse recovery < 0", rec["oracle_reverse"] < 0,
              f"rec={rec['oracle_reverse']:+.3f}")
        check(f"{tag}: C5 retire recovery > 0.5", rec["oracle_retire"] > 0.5,
              f"rec={rec['oracle_retire']:+.3f}")
        check(f"{tag}: C5 redirect recovery > 0.5", rec["oracle_redirect"] > 0.5,
              f"rec={rec['oracle_redirect']:+.3f}")
        check(f"{tag}: C6 sidecar_tokens == thread_len",
              c["sidecar_tokens"] == c["thread_len"],
              f"{c['sidecar_tokens']} vs {c['thread_len']}")
        cos_ok = all(0.5 < p["mean_key_cos"] < 1.0 and 0.5 < p["mean_value_cos"] < 1.0
                     for p in c["pairs"])
        check(f"{tag}: C6 store cosines in (0.5, 1.0)", cos_ok,
              f"cosK={sum(p['mean_key_cos'] for p in c['pairs'])/6:.3f} "
              f"cosV={sum(p['mean_value_cos'] for p in c['pairs'])/6:.3f}")

    print()
    if fails:
        print(f"G3 FAIL: {len(fails)} check(s) failed")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("G3 PASS: sidecar+overlay oracle restores newer-wins in every cell, "
          "controls behave, store capture is complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
