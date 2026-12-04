"""Remove the runs that failed with MEMOUT from a results file (backup kept) and print the datasets to run again.

The 120 s random-policy runs failed from the 53rd dataset on, when the three parallel conditions exhausted the memory
of the WSL machine; even the dummy model hit the limit. Usage: python refazer_memout.py askl2_randpolicy 120
"""
import json
import shutil
import sys
from pathlib import Path

cond, orc = sys.argv[1], int(sys.argv[2])
arq = Path(__file__).parent / "resultados" / f"askl2_{cond}.jsonl"
shutil.copy(arq, arq.with_suffix(".jsonl.bak"))
linhas = arq.read_text(encoding="utf-8").splitlines()
manter, refazer = [], []
for l in linhas:
    r = json.loads(l)
    if r["orcamento"] == orc and "MEMOUT" in str(r.get("erro")):
        refazer.append(r["dataset"])
    else:
        manter.append(l)
arq.write_text("\n".join(manter) + "\n", encoding="utf-8", newline="\n")
print(",".join(refazer))
