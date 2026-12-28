"""Download one model of models.csv and print its local path. Usage: python download_model.py MODEL_ID"""
import csv, sys
from pathlib import Path


def main():
    r = {x["id"]: x for x in csv.DictReader(open(Path(__file__).with_name("models.csv")))}[sys.argv[1]]
    from huggingface_hub import snapshot_download
    kw = dict(allow_patterns=[r["path"] + "/*", r["path"] + "/**"]) if r["path"] else {}
    root = snapshot_download(repo_id=r["repo"], revision=r["revision"] or None, **kw)
    print(Path(root) / r["path"] if r["path"] else root)


if __name__ == "__main__":
    main()
