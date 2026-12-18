import pandas as pd
import os

def to_fasta(df, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        for _, row in df.iterrows():
            f.write(f">{row['sequence_id']}\n{row['heavy_sequence']}\n")

df_train = pd.read_csv("./data/using_data/train.csv", keep_default_na=False)
df_val   = pd.read_csv("./data/using_data/val.csv",   keep_default_na=False)
df_test  = pd.read_csv("./data/using_data/test.csv",  keep_default_na=False)

df_ref = pd.concat([df_train, df_val]).reset_index(drop=True)

to_fasta(df_ref,  "./experiment/blast/ref.fasta")
to_fasta(df_test, "./experiment/blast/test.fasta")

print(f"ref  : {len(df_ref):,}건")
print(f"test : {len(df_test):,}건")
print("💾 FASTA 변환 완료")
