"""Score a round of compare/verdicts.jsonl: the first answer of each test counts.

Usage: python3 compare/score.py ROUND
Prints the wins of each system and the two-sided sign test on the pairs that were not "Same"
(p < 0.05: a real difference), and the catch pairs (A and B the same file) that got a winner.
"""
import json, sys
from math import comb
from pathlib import Path


def sign_test(wins, n):
    """Two-sided binomial test of wins in n trials against p = 0.5."""
    k = max(wins, n - wins)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0


def main():
    want = sys.argv[1]
    first = {}
    for line in open(Path(__file__).resolve().parent / "verdicts.jsonl"):
        r = json.loads(line)
        if r["round"] == want and r["test"] not in first:
            first[r["test"]] = r
    pairs = [r for r in first.values() if r["a"] != r["b"] or "-pair-" in r["test"]]
    catch = [r for r in first.values() if "-catch-" in r["test"]]
    wins = {}
    for r in pairs:
        wins[r["better"]] = wins.get(r["better"], 0) + 1
    decided = {k: v for k, v in wins.items() if k != "same"}
    n = sum(decided.values())
    print(f"round {want}: {len(pairs)} pairs answered")
    for k, v in sorted(wins.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}")
    if decided:
        top = max(decided.values())
        print(f"  sign test on {n} decided pairs: p = {sign_test(top, n):.3f}")
    wrong = sum(r["better"] != "same" for r in catch)
    print(f"catch pairs: {len(catch)} answered, {wrong} with a winner (should be 0)")


if __name__ == "__main__":
    main()
