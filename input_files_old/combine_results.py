# %%

import pandas as pd
from matplotlib import pyplot as plt
import glob

experiment_folder = ""
print(f"Combining results for experiment in folder: {experiment_folder}")

# %%

def fix_gpu_log(file_name = "gpu_log"):
    print(f"Fixing GPU log: {file_name}.csv")

    lines = []

    with open(f"{file_name}.csv", "r") as rf:
        lines = rf.readlines()

    def handle_line(line) -> str:
        splitted_line = line.split()
        
        if "#Entity" in splitted_line or "ID" in splitted_line:
            return ""
        
        splitted_line = [splitted_line[0] + " " + splitted_line[1], splitted_line[2] + " " + splitted_line[3]] + splitted_line[4:]
        
        return ",".join(splitted_line) + "\n"
    
    res = "timestamp,entity,power,energy,powerinst,gputl,mcutl,musam,gusam\n"

    for i, line in enumerate(lines):
        res += handle_line(line)
        
    with open(f"{file_name}_fixed.csv", "w") as wf:
        wf.write(res)
        
fix_gpu_log(f"{experiment_folder}gpu_log")

# %%
## Load GPU

df_gpu = pd.read_csv(f"{experiment_folder}gpu_log_fixed.csv")
df_gpu.timestamp = pd.to_datetime(df_gpu.timestamp, format="%Y-%m-%d %H:%M:%S.%f")
start_time = df_gpu.timestamp.min()
df_gpu["delta_time"] = (df_gpu.timestamp - start_time).dt.total_seconds()

metrics = [x for x in list(df_gpu.columns) if x not in ["timestamp", "entity", "delta_time"]]

# %%
## Load ADO
df_ado = pd.read_csv(glob.glob(f"{experiment_folder}space-*")[0])
df_ado["benchmark_end_ts"] = pd.to_datetime(df_ado.date, format="%Y%m%d-%H%M%S")
df_ado["benchmark_start_ts"] = pd.to_datetime(df_ado.date, format="%Y%m%d-%H%M%S") - pd.to_timedelta(df_ado.duration, unit="s")
df_ado["benchmark_end"] = (df_ado["benchmark_end_ts"] - start_time).dt.total_seconds()
df_ado["benchmark_start"] = (df_ado["benchmark_start_ts"] - start_time).dt.total_seconds()

# %%

gpu_names = list(df_gpu["entity"].unique())
num_gpus = len(gpu_names)
gpu_res = []

metrics = ["mean_power","max_power", "std_power", 
           "mean_powerinst", "max_powerinst", "std_powerinst", 
           "mean_gputl", "max_gputl", "std_gputl", 
           "mean_mcutl", "max_mcutl", "std_mcutl", 
           "mean_musam", "max_musam", "std_musam", 
           "mean_gusam", "max_gusam", "std_gusam",
           "energy_usage",]

def get_gpu_metrics(df_gpu_single, metric, result, totals, aggs=["mean", "max", "std"]):
    
    for agg in aggs:
        if agg == "mean":
            value = df_gpu_single[metric].mean()
        elif agg == "max":
            value = df_gpu_single[metric].max()
        elif agg == "std":
            value = df_gpu_single[metric].std()
        
        result.append(value)
        if f"{agg}_{metric}" not in totals:
            totals[f"{agg}_{metric}"] = 0
        totals[f"{agg}_{metric}"] += value

print("Processing GPU logs...")
for start, end in zip(df_ado["benchmark_start_ts"], df_ado["benchmark_end_ts"]):
    print(f"Processing benchmark from {start} to {end}")
    df_gpu_bench = df_gpu[(df_gpu["timestamp"] >= start) & (df_gpu["timestamp"] <= end)]
    
    single_result = []
    
    totals = {}
    
    for gpu_index, gpu_name in enumerate(gpu_names):
        print(f"Processing GPU {gpu_name}")
        df_gpu_single = df_gpu_bench[df_gpu_bench["entity"] == f"{gpu_name}"]
        
        get_gpu_metrics(df_gpu_single, "power", single_result, totals)
        get_gpu_metrics(df_gpu_single, "powerinst", single_result, totals)
        get_gpu_metrics(df_gpu_single, "gputl", single_result, totals)
        get_gpu_metrics(df_gpu_single, "mcutl", single_result, totals)
        get_gpu_metrics(df_gpu_single, "gusam", single_result, totals)
        get_gpu_metrics(df_gpu_single, "musam", single_result, totals)

        # Energy
        energy = df_gpu_single["energy"].max() - df_gpu_single["energy"].min()
        single_result.append(energy)
        if "energy_usage" not in totals:
            totals["energy_usage"] = 0
        totals["energy_usage"] += energy
    
    for metric in metrics:
        if metric == "energy_usage":
            single_result.append(totals[metric])
        else:
            single_result.append(totals[metric] / num_gpus)
        
    gpu_res.append(single_result)
    
    # break

print("GPU metrics processing completed.")

columns = []
for i in range(num_gpus):
    for metric in metrics:
        columns.append(f"{metric}_{i}")

columns += [f"{metric}_average" for metric in metrics if metric != "energy_usage"] + ["energy_usage_total"]

df_gpu_res = pd.DataFrame(gpu_res, columns=columns)

# %%

df_combined = pd.concat([df_ado, df_gpu_res], axis=1)
df_combined = df_combined.loc[:, ~df_combined.columns.duplicated()]
df_combined.to_csv(f"{experiment_folder}combined_results.csv", index=False)
