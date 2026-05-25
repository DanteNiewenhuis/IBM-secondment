# %%

import shutil

slurm_file = "slurm-20606346.out"

def get_ado_output_file(slurm_file: str) -> str:
    with open(slurm_file, "r") as rf:
        for line in rf.readlines():
            if "Success!  Output saved as" in line:
                return line.split("Success!  Output saved as ")[1].strip()

ado_output_file = get_ado_output_file(slurm_file)

# %%

with open(ado_output_file, "r") as rf:
    ado_output = rf.read()

# %%

ado_output

# %%
