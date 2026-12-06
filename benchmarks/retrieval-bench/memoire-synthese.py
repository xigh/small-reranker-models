#!/usr/bin/env python3
"""Synthèse de memoire.csv (échantillons toutes les 5 s de _memoire.ps1) : pour chaque processus herbert (port, modèle),
mémoire privée (Private Bytes) au repos (échantillon où le temps CPU n'a pas bougé depuis le précédent) et au pic quand il calcule,
puis total du pack (somme des herbert à un même instant) au repos et au pic.
Usage : _memoire-synthese.py memoire.csv [début HH:MM:SS] [fin HH:MM:SS]"""
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
lo = sys.argv[2] if len(sys.argv) > 2 else "00:00:00"
hi = sys.argv[3] if len(sys.argv) > 3 else "99:99:99"
rows = [r for r in rows if lo <= r["time"][11:] <= hi]
prev = {}
per = defaultdict(lambda: {"repos": [], "actif": [], "ws": []})
tot = defaultdict(lambda: [0, True])
for r in rows:
    if not r["name"].startswith("herbert"):
        continue
    key = (r["pid"], r["port"], r["model"])
    cpu = float(r["cpu_s"])
    active = key in prev and cpu - prev[key] > 0.5
    prev[key] = cpu
    pb = int(r["private_bytes"]) / 2**20
    per[key]["actif" if active else "repos"].append(pb)
    per[key]["ws"].append(int(r["working_set"]) / 2**20)
    tot[r["time"]][0] += pb
    tot[r["time"]][1] &= not active
print("pid\tport\tmodèle\tprivé repos (Mo, médiane)\tprivé pic actif (Mo)\tworking set max (Mo)\téchantillons repos/actif")
for (pid, port, model), v in sorted(per.items(), key=lambda kv: kv[0][1]):
    med = sorted(v["repos"])[len(v["repos"]) // 2] if v["repos"] else float("nan")
    pk = max(v["actif"]) if v["actif"] else float("nan")
    print(f"{pid}\t{port}\t{model}\t{med:.0f}\t{pk:.0f}\t{max(v['ws']):.0f}\t{len(v['repos'])}/{len(v['actif'])}")
calm = [t for t, (s, c) in tot.items() if c]
print(f"pack (somme des herbert) : repos médiane {sorted(tot[t][0] for t in calm)[len(calm)//2] if calm else float('nan'):.0f} Mo, pic {max(s for s, _ in tot.values()):.0f} Mo, sur {len(tot)} instants")
