#!/usr/bin/env bash
# Training/eval data: FoldAgent's BrowseComp-Plus split (680 train / 150 test, the split
# FoldGRPO, SUPO-style and ACM papers report on). Download bc_train.parquet and
# bc_test.parquet from the Google Drive link in FoldAgent's README into $DATA_DIR.
source "$(dirname "$0")/common.sh"
for f in bc_train.parquet bc_test.parquet; do
  [[ -f "$DATA_DIR/$f" ]] || die "missing $DATA_DIR/$f: download it from the link in $FOLDAGENT_DIR/README.md"
done
python - "$DATA_DIR" <<'PY'
import sys, pandas as pd
d = sys.argv[1]
for name, n_expected in (("bc_train", 680), ("bc_test", 150)):
    df = pd.read_parquet(f"{d}/{name}.parquet")
    ids = df["extra_info"].apply(lambda e: (e or {}).get("instance_id"))
    print(f"{name}: {len(df)} rows (expected {n_expected}), columns {list(df.columns)}")
    print("  data_source counts:", df["data_source"].value_counts().to_dict() if "data_source" in df else "n/a")
    assert ids.notna().all(), "every row needs extra_info.instance_id"
tr = set(pd.read_parquet(f"{d}/bc_train.parquet")["extra_info"].apply(lambda e: e["instance_id"]))
te = set(pd.read_parquet(f"{d}/bc_test.parquet")["extra_info"].apply(lambda e: e["instance_id"]))
assert not tr & te, f"{len(tr & te)} questions are in both train and test"
print("no train/test overlap")
PY
