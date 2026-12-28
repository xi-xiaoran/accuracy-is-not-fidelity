"""Table 8 of the paper (changed answers in the 235 checkpoints) from outputs/collection_changed_answers.csv."""
from pathlib import Path
import pandas as pd

c = pd.read_csv(Path(__file__).resolve().parent.parent / "outputs/collection_changed_answers.csv"); c["hidden"] = c.changed - c.accuracy_change.abs()
v = ["accuracy_change", "changed", "lost", "gained", "wrong_to_wrong", "hidden"]
c["loss"] = pd.cut(-c.accuracy_change, [-99, 5, 10, 20, 30, 99], labels=["<5", "5-10", "10-20", "20-30", ">30"])
for g in ("loss", "keep", "method"):
    print(c.groupby(g, observed=True)[v].mean().round(1).assign(n=c.groupby(g, observed=True).size()).to_string(), "\n")
print("all", c[v].mean().round(1).to_dict(), len(c))
