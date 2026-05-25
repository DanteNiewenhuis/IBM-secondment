# %%

import shutil

import pandas as pd 

import matplotlib.pyplot as plt
import os
import glob

# %%

experiment_paths = glob.glob("experiments/*Llama-3.1-8B-Instruct*")


# %%

for experiment_path in experiment_paths:
    shutil.copy("input_files/combine_results.py", os.path.join(experiment_path, "input_files/combine_results.py"))

# %%

len(experiment_paths)


# %%

dfs = []

found_counter = 0
missing_counter = 0

for experiment_path in experiment_paths:
    result_path = os.path.join(experiment_path, "combined_results.csv")
    if os.path.exists(result_path):
        found_counter += 1
        dfs.append(pd.read_csv(result_path, index_col=0))
    else:
        print(result_path)
        missing_counter += 1
        
print(f"Found {found_counter} combined results files.")
print(f"Missing {missing_counter} combined results files.")

df = pd.concat(dfs, ignore_index=True)

# %%



# %%

gpu_types = ["gpu_a100", "gpu_h100"]
num_gpus = [1, 2, 4]

workload_index = [0, 1, 2]

dfs = []

counters = {"gpu_a100": 0, "gpu_h100": 0}

for gpu_type in gpu_types:
    for n_gpu in num_gpus:
        for workload in workload_index:
            paths = glob.glob(f"experiments/*Llama-3.1-8B-Instruct*GPU={gpu_type}_NGPUS={n_gpu}_WORKLOAD={workload}")
            if len(paths) > 1:
                print(f"Multiple paths found for {gpu_type} with {n_gpu} GPUs and workload index {workload}: {paths}")
            
            found = False
            for path in paths:
                result_path = os.path.join(path, "combined_results.csv")
                if not os.path.exists(result_path):
                    print(f"Missing combined results for {gpu_type} with {n_gpu} GPUs and workload index {workload}")
                else:
                    found = True
                    break
            
            if found:
                counters[gpu_type] += 1
                dfs.append(pd.read_csv(result_path, index_col=0))

print(counters)

df = pd.concat(dfs, ignore_index=True)
df["model_name"] = df.model.apply(lambda x: x.split("/scratch-shared/dniewenhuis/IBM/.cache/models/")[1])

# %%

df["total_power_average"] = df["mean_power_average"] * df["n_gpus"]

# %%

number_input_tokens_list = [256, 1024, 8192]

# %%


df_a100 = df[df["gpu_type"] == "gpu_a100"]
df_h100 = df[df["gpu_type"] == "gpu_h100"]

df_256 = df[df["number_input_tokens"] == 256]
df_1024 = df[df["number_input_tokens"] == 1024]
df_8192 = df[df["number_input_tokens"] == 8192]

df_a100_256 = df_a100[df_a100["number_input_tokens"] == 256]
df_a100_1024 = df_a100[df_a100["number_input_tokens"] == 1024]
df_a100_8192 = df_a100[df_a100["number_input_tokens"] == 8192] 

df_h100_256 = df_h100[df_h100["number_input_tokens"] == 256]
df_h100_1024 = df_h100[df_h100["number_input_tokens"] == 1024]
df_h100_8192 = df_h100[df_h100["number_input_tokens"] == 8192] 

# %%

print(f"Length of df_a100: {len(df_a100)}")
print(f"Length of df_h100: {len(df_h100)}")

print(f"Length of df_a100_256: {len(df_a100_256)}")
print(f"Length of df_a100_1024: {len(df_a100_1024)}")
print(f"Length of df_a100_8192: {len(df_a100_8192)}")

print(f"Length of df_h100_256: {len(df_h100_256)}")
print(f"Length of df_h100_1024: {len(df_h100_1024)}")
print(f"Length of df_h100_8192: {len(df_h100_8192)}")



# %%

plt.scatter(df_256["total_power_average"], df_256["request_throughput"], label="256 input tokens")

# %%

gpu_type_styles = {"gpu_a100": "o", "gpu_h100": "o"}

n_gpu_color = {1: "#ff0000", 2: "#D10000", 4: "#A30000"}

gpu_name = {"gpu_a100": "A100", "gpu_h100": "H100"}

gpu_color = {"gpu_a100": {1: "#00E300", 2: "#00B200", 4: "#008000"}, 
             "gpu_h100": {1: "#ff0000", 2: "#C80000", 4: "#900000"}}

plt.figure(figsize=(5, 5))

for (gpu_type, n_gpus), s in df_256.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["total_power_average"], s["request_throughput"],
            marker=gpu_type_styles[gpu_type], label=f"{n_gpus}x{gpu_name[gpu_type]}", 
            color=gpu_color.get(gpu_type, {}).get(n_gpus, "black"))

plt.xlabel("Mean Power [W]", fontsize=15)
plt.ylabel("Request Throughput [req/s]", fontsize=15)
# plt.legend(title="GPU Setup", fontsize=11, title_fontsize=12)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.xlim(0, None)
plt.ylim(0, None)

plt.savefig("figures/energy_vs_throughput_256.pdf", dpi=300, bbox_inches="tight")

plt.show()

# %%
#############################################################################################
### Goodput
#############################################################################################

plt.figure(figsize=(5, 5))

for (gpu_type, n_gpus), s in df_256.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["total_power_average"], s["request_goodput"],
            marker=gpu_type_styles[gpu_type], label=f"{n_gpus}x{gpu_name[gpu_type]}", 
            color=gpu_color.get(gpu_type, {}).get(n_gpus, "black"))

plt.xlabel("Mean Power [W]", fontsize=15)
plt.ylabel("Request Goodput [req/s]", fontsize=15)
# plt.legend(title="GPU Setup", fontsize=11, title_fontsize=12)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.xlim(0, None)
plt.ylim(0, None)

plt.savefig("figures/energy_vs_goodput_256.pdf", dpi=300, bbox_inches="tight")

plt.show()

# %%

# %%
#############################################################################################
### 1024
#############################################################################################

plt.figure(figsize=(5, 5))

for (gpu_type, n_gpus), s in df_1024.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["total_power_average"], s["request_throughput"],
            marker=gpu_type_styles[gpu_type], label=f"{n_gpus}x{gpu_name[gpu_type]}", 
            color=gpu_color.get(gpu_type, {}).get(n_gpus, "black"))

plt.xlabel("Mean Power [W]", fontsize=15)
plt.ylabel("Request Throughput [req/s]", fontsize=15)
# plt.legend(title="GPU Setup", fontsize=11, title_fontsize=12)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.xlim(0, None)
plt.ylim(0, None)

plt.savefig("figures/energy_vs_throughput_1024.pdf", dpi=300, bbox_inches="tight")

plt.show()
# %%

#############################################################################################
### Goodput
#############################################################################################

plt.figure(figsize=(5, 5))

for (gpu_type, n_gpus), s in df_1024.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["total_power_average"], s["request_goodput"],
            marker=gpu_type_styles[gpu_type], label=f"{n_gpus}x{gpu_name[gpu_type]}", 
            color=gpu_color.get(gpu_type, {}).get(n_gpus, "black"))

plt.xlabel("Mean Power [W]", fontsize=15)
plt.ylabel("Request Goodput [req/s]", fontsize=15)
# plt.legend(title="GPU Setup", fontsize=11, title_fontsize=12)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.xlim(0, None)
plt.ylim(0, None)

plt.savefig("figures/energy_vs_goodput_1024.pdf", dpi=300, bbox_inches="tight")

plt.show()

# %%

# %%
#############################################################################################
### 8192
#############################################################################################

plt.figure(figsize=(5, 5))

for (gpu_type, n_gpus), s in df_8192.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["total_power_average"], s["request_throughput"],
            marker=gpu_type_styles[gpu_type], label=f"{n_gpus}x{gpu_name[gpu_type]}", 
            color=gpu_color.get(gpu_type, {}).get(n_gpus, "black"))

plt.xlabel("Mean Power [W]", fontsize=15)
plt.ylabel("Request Throughput [req/s]", fontsize=15)
# plt.legend(title="GPU Setup", fontsize=11, title_fontsize=12)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.xlim(0, None)
plt.ylim(0, 1.5)

plt.savefig("figures/energy_vs_throughput_8192.pdf", dpi=300, bbox_inches="tight")

plt.show()
# %%

#############################################################################################
### Goodput
#############################################################################################

plt.figure(figsize=(5, 5))

for (gpu_type, n_gpus), s in df_8192.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["total_power_average"], s["request_goodput"],
            marker=gpu_type_styles[gpu_type], label=f"{n_gpus}x{gpu_name[gpu_type]}", 
            color=gpu_color.get(gpu_type, {}).get(n_gpus, "black"))

plt.xlabel("Mean Power [W]", fontsize=15)
plt.ylabel("Request Goodput [req/s]", fontsize=15)
# plt.legend(title="GPU Setup", fontsize=11, title_fontsize=12)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.xlim(0, None)
plt.ylim(0, 1.5)

plt.savefig("figures/energy_vs_goodput_8192.pdf", dpi=300, bbox_inches="tight")

plt.show()

# %%
