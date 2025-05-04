import pandas as pd

df = pd.read_csv("../data/resume_dataset_with_names_cleaned.csv")
df.head()

indx = 390  # (235 to show; 250, 570)
jump = 5
df_5 = df.iloc[indx : indx + jump].copy()
df_5

df_5.to_csv(
    f"../data/resume_dataset_with_names_cleaned_{indx + 1}_{indx + jump}.csv",
    index=False,
)
df_5.to_csv(
    f"../data/resume_dataset_with_names_cleaned_{indx + 1}_{indx + jump}_ds.csv",
    index=False,
)

df_ds = pd.read_csv(
    f"../data/resume_dataset_with_names_cleaned_{indx + 1}_{indx + jump}_ds.csv",
    on_bad_lines="skip",
)
print(f"../data/resume_dataset_with_names_cleaned_{indx + 1}_{indx + jump}_ds.csv")
df_ds.head()

print(df_ds.loc[0, "Resume"])
print(len(df_ds.loc[0, "Resume"]))

print(df_5.loc[0 + indx, "Resume"])
print(len(df_5.loc[0 + indx, "Resume"]))


print(df_ds.loc[1, "Resume"])
print(len(df_ds.loc[1, "Resume"]))

print(df_5.loc[1 + indx, "Resume"])
print(len(df_5.loc[1 + indx, "Resume"]))


print(df_ds.loc[2, "Resume"])
print(len(df_ds.loc[2, "Resume"]))

print(df_5.loc[2 + indx, "Resume"])
print(len(df_5.loc[2 + indx, "Resume"]))


print(df_ds.loc[3, "Resume"])
print(len(df_ds.loc[3, "Resume"]))

print(df_5.loc[3 + indx, "Resume"])
print(len(df_5.loc[3 + indx, "Resume"]))


print(df_ds.loc[4, "Resume"])
print(len(df_ds.loc[4, "Resume"]))

print(df_5.loc[4 + indx, "Resume"])
print(len(df_5.loc[4 + indx, "Resume"]))

"""
Forget the past history.
Clean up the Resume column without removing a single word and without changing the order of their apprances. You are just allowed to:
- remove or add new lines 
- Apply casing whenever needed
- replace non alphanumeric charcaters like , ♦, etc. with approcpriate chartacters based on the context
to enhace readibility.  
The result should be a new csv file with 4 columns (ID, Category, Applicant_Name, Resume) with Resume column replaced with cleaned text. 

I should not get this of of error when save and try to load to csv:

File parsers.pyx:2061, in pandas._libs.parsers.raise_parser_error()

ParserError: Error tokenizing data. C error: Expected 4 fields in line X, saw N

While N can be any number but 4 and X is the line number
"""

with open(
    f"../data/resume_dataset_with_names_cleaned_{indx + 1}_{indx + jump}_ds.csv"
) as f:
    lines = f.readlines()
    print(lines[46])  # Line 48 is at index 47
    print(lines[47])  # Line 48 is at index 47
    print(lines[48])  # Line 48 is at index 47


import os
import shutil
import re

# Create the target directory if it doesn't exist
target_dir = "../data/deepseek"
os.makedirs(target_dir, exist_ok=True)

# Pattern to match the files
pattern = re.compile(r"resume_dataset_with_names_cleaned_\d+_\d+_ds\.csv")

# Get all files in current directory
current_dir = "../data/"  # os.getcwd()
files = os.listdir(current_dir)

# Move matching files
for file in files:
    if pattern.fullmatch(file):
        src_path = os.path.join(current_dir, file)
        dest_path = os.path.join(target_dir, file)
        shutil.move(src_path, dest_path)
        print(f"Moved: {file}")

print("All matching files have been moved to the 'deepseek' folder.")


#######################################


import os
import pandas as pd

# Path to the folder containing the files
folder_path = "../data/deepseek"

# Initialize an empty list to store DataFrames
dfs = []


# Function to extract the first number from filename for sorting
def get_file_number(filename):
    match = re.search(r"resume_dataset_with_names_cleaned_(\d+)_\d+_ds\.csv", filename)
    return int(match.group(1)) if match else 0


# Get all matching files and sort them numerically
files = [
    f
    for f in os.listdir(folder_path)
    if f.startswith("resume_dataset_with_names_cleaned_") and f.endswith("_ds.csv")
]
files.sort(key=get_file_number)

files
# Process files in sorted order
for filename in files:
    file_path = os.path.join(folder_path, filename)

    try:
        df = pd.read_csv(file_path)

        # Verify and select the expected columns
        expected_columns = ["ID", "Category", "Applicant_Name", "Resume"]
        if all(col in df.columns for col in expected_columns):
            dfs.append(df[expected_columns])
            print(f"Processed: {filename}")
        else:
            print(f"Skipped {filename} - missing expected columns")

    except Exception as e:
        print(f"Error processing {filename}: {str(e)}")

# Concatenate all DataFrames in order
if dfs:
    combined_df = pd.concat(dfs, ignore_index=True)

    # Display summary
    print("\nCombined DataFrame Info:")
    print(f"Total rows: {len(combined_df)}")
    print(f"Columns: {combined_df.columns.tolist()}")

combined_df.to_csv(
    "../data/resume_dataset_with_names_cleaned_reformat.csv", index=False
)

files
# Process files in sorted order
for filename in files:
    file_path = os.path.join(folder_path, filename)

    df = pd.read_csv(file_path)
    if '"' in (" ".join(df["Resume"].values)):
        print(f'File: {filename} contains " in Resume column')


print("Hi")


combined_df["ID"].values.tolist() == df["ID"].values.tolist()

i = 0
for c, o in zip(combined_df["Resume"].values, df["Resume"].values):
    print(i, len(c), len(o), len(c) < (len(o) - 200))
    i = i + 1


i = 0
for c, o in zip(combined_df["Resume"].values, df["Resume"].values):
    if c.count("-") < o.count("-") - 5:
        print(i, c.count("-"), o.count("-"))
    i = i + 1

row = 379
print(combined_df.loc[row, "Resume"])
print(df.loc[379, "Resume"])

row = 378
print(df.loc[378, "Resume"])

(
    """A--AF-
-
ss
""".count("-")
    - 5
)
