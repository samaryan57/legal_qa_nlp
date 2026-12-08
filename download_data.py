"""Download ContractNLI, print dataset statistics (useful for the Dataset Details section)."""
import json

from common import RESULTS_DIR
from data import download, hypotheses, load_split, stats

if __name__ == "__main__":
    download()
    RESULTS_DIR.mkdir(exist_ok=True)
    out = {}
    for split in ["train", "dev", "test"]:
        d = load_split(split)
        out[split] = stats(d)
        print(f"\n[{split}]")
        for k, v in out[split].items():
            print(f"  {k}: {v}")
    print("\nHypotheses:")
    for hid, text in hypotheses(load_split("train")).items():
        print(f"  {hid}: {text}")
    with open(RESULTS_DIR / "dataset_stats.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/dataset_stats.json")
