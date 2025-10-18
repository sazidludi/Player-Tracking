import argparse, json, logging
import pandas as pd
from pathlib import Path
from utils import setup_logging


def main(args):
    setup_logging()
    try:
        df = pd.read_csv(args.map, encoding="utf-8")
    except UnicodeError:
        df = pd.read_csv(args.map, encoding="utf-8-sig")

    req = {"track_id","identity"}
    if not req.issubset(df.columns):
        raise ValueError("mapping csv must contain track_id,identity columns")

    mapping = df.set_index("track_id")["identity"].to_dict()

    in_path = Path(args.tracks)
    out_path = Path(args.out)

    with in_path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            tid = int(rec["track_id"])
            if not rec.get("identity"):
                rec["identity"] = mapping.get(tid)
            fout.write(json.dumps(rec) + "\n")

    logging.info("Wrote %s", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())