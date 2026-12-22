"""HiFiTTS-2 speaker miner. Stage `index`: stream the 44 kHz chapter list, sum hours per reader, keep one probe chapter each."""
import json, sys

def index(out):
    spk = {}
    for line in sys.stdin:
        c = json.loads(line)
        s = c["chapter_filepath"].split("/", 1)[0]
        u = c["utterances"]
        d = spk.setdefault(s, {"sec": 0.0, "chapters": 0, "bw": [], "probe": None})
        d["sec"] += sum(x["duration"] for x in u)
        d["chapters"] += 1
        d["bw"].append(c["bandwidth"])
        # probe chapter: utterances that start in the first 150 s, so a short ranged fetch covers them
        early = [(x["offset"], x["duration"]) for x in u if x["offset"] + x["duration"] < 150 and x["duration"] >= 3]
        p = d["probe"]
        if len(early) >= 4 and (p is None or (c["bandwidth"], len(early)) > (p["bw"], len(p["utts"]))):
            d["probe"] = {"url": c["url"], "bw": c["bandwidth"], "utts": early}
    for d in spk.values():
        b = sorted(d.pop("bw")); d["bw_med"] = b[len(b) // 2]; d["hours"] = round(d.pop("sec") / 3600, 2)
    json.dump(spk, open(out, "w"))
    print(len(spk), "speakers;", sum(d["hours"] >= 3 for d in spk.values()), "with >= 3 h", file=sys.stderr)

if __name__ == "__main__":
    {"index": index}[sys.argv[1]](*sys.argv[2:])
