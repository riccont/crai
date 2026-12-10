"""python -m hog26.data index|select|cache [--smoke]"""
import argparse
import json
from pathlib import Path

from hog26 import compat

DOWNLOADS = compat.ROOT.parent / "downloads"


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m hog26.data")
    ap.add_argument("command", choices=["index", "select", "cache"])
    ap.add_argument("--smoke", action="store_true", help="one shard per dataset")
    ap.add_argument("--out", default=str(compat.ROOT / "data"))
    ap.add_argument("--sets", nargs="+", help="select or cache only these sets")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    compat.check()
    out = Path(a.out) / ("smoke" if a.smoke else "")
    if a.command == "index":
        from hog26.data import index
        rep = index.build({d: DOWNLOADS / d for d in index.DATASETS}, out, a.workers, 1 if a.smoke else None)
        print(json.dumps({k: v for k, v in rep.items() if k != "reject_reasons"}, indent=1))
    elif a.command == "cache":
        from hog26.data import cache
        for name in a.sets or ("specialist", "pretrain"):
            print(json.dumps(cache.build(out, name, a.workers, 24 if a.smoke else None), indent=1), flush=True)
    else:
        from hog26.data import select
        rep = select.run(out, a.workers, 40 if a.smoke else None, a.sets)
        print(json.dumps(rep["sets"], indent=1))


if __name__ == "__main__":
    main()
