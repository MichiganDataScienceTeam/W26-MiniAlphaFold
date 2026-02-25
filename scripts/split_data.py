
import random
import os

SOURCE = "data/train_5000.txt"
SEED = 1204
SPLITS = {"train": 0.80, "val": 0.10, "test": 0.10}


def main():
    with open(SOURCE) as f:
        paths = [l.strip() for l in f if l.strip()]

    random.seed(SEED)
    random.shuffle(paths)

    n = len(paths)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])

    splits = {
        "train": paths[:n_train],
        "val":   paths[n_train : n_train + n_val],
        "test":  paths[n_train + n_val :],
    }

    for name, subset in splits.items():
        out_path = os.path.join("data", f"{name}.txt")
        with open(out_path, "w") as f:
            f.write("\n".join(subset) + "\n")
        print(f"  data/{name}.txt  -  {len(subset)} proteins")

    print(f"\nTotal: {n} proteins split {int(SPLITS['train']*100)}/"
          f"{int(SPLITS['val']*100)}/{int(SPLITS['test']*100)}")


if __name__ == "__main__":
    main()
