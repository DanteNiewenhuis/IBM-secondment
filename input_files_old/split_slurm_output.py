# %%
import os
import re
import glob

# %%

input_file = glob.glob("../slurm*")[0]
output_dir = "../benchmarks"

os.makedirs(output_dir, exist_ok=True)

pattern = "Starting experiment with request"

file_index = 0

filename = os.path.join(output_dir, f"benchmark_{file_index}_booting.log")
current_file = open(filename, "w", encoding="utf-8")

with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if pattern in line:
            # Close previous file
            if current_file:
                current_file.close()

            # Create new file
            file_index += 1
            filename = os.path.join(output_dir, f"benchmark_{file_index}.log")
            current_file = open(filename, "w", encoding="utf-8")

        # Write line if a file is open
        if current_file:
            current_file.write(line)

# Close last file
if current_file:
    current_file.close()
