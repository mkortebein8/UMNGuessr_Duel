import os
import pandas as pd
import argparse

def combine_results(base_dir, new_name):
    new_df = pd.DataFrame()
    subdir_list = os.listdir(base_dir)
    
    for subdir in subdir_list:
        sub_df = pd.read_csv(os.path.join(base_dir, subdir))
        new_df = pd.concat([new_df, sub_df], ignore_index=True)

    new_df.to_csv(os.path.join(base_dir, new_name))

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--new_name", required=True)

if __name__ == "__main__":
    args = parse_args()
    combine_results(args.base_dir, args.new_name)
