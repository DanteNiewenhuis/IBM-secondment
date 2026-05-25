# %%

import shutil

import pandas as pd 

import matplotlib.pyplot as plt
import os
import glob

# %%

experiment_paths = glob.glob("experiments_old/2026-04-20_23-40*")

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
        missing_counter += 1
        
print(f"Found {found_counter} combined results files.")
print(f"Missing {missing_counter} combined results files.")

df_combined = pd.concat(dfs, ignore_index=True)
df_combined["model_name"] = df_combined.model.apply(lambda x: x.split("/scratch-shared/dniewenhuis/IBM/.cache/models/")[1])

df_combined = df_combined[df_combined["completed"] > 0]
# %%

df_combined["total_power_average"] = df_combined["mean_power_average"] * df_combined["n_gpus"]

# %%

for group, series in df_combined.groupby("gpu_type"):
    print(group)

    plt.scatter(series["mean_power_average"], series["request_throughput"])

plt.show()

# %%

gpu_type_styles = {"gpu_a100": "o", "gpu_h100": "o"}

n_gpu_color = {1: "#ff0000", 2: "#D10000", 4: "#A30000"}

gpu_name = {"gpu_a100": "A100", "gpu_h100": "H100"}

gpu_color = {"gpu_a100": {1: "#00E300", 2: "#00B200", 4: "#008000"}, 
             "gpu_h100": {1: "#ff0000", 2: "#C80000", 4: "#900000"}}

plt.figure(figsize=(5, 5))

for (gpu_type, n_gpus), s in df_combined.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["total_power_average"], s["request_throughput"],
            marker=gpu_type_styles[gpu_type], label=f"{n_gpus}x{gpu_name[gpu_type]}", 
            color=gpu_color.get(gpu_type, {}).get(n_gpus, "black"))


plt.xlabel("Total Power Average [W]", fontsize=15)
plt.ylabel("Request Throughput [req/s]", fontsize=15)
# plt.title("Energy Usage vs Request Throughput by Number of GPUs", fontsize=15)
# plt.legend(title="Number of GPUs", fontsize=12, title_fontsize=12)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.xlim(0, None)
plt.ylim(0, None)

plt.savefig("figures/SLO_throughput.pdf", dpi=300, bbox_inches="tight")

plt.show()

# %%

gpu_type_styles = {"gpu_a100": "o", "gpu_h100": "o"}

n_gpu_color = {1: "#ff0000", 2: "#D10000", 4: "#A30000"}

gpu_name = {"gpu_a100": "A100", "gpu_h100": "H100"}

gpu_color = {"gpu_a100": {1: "#00E300", 2: "#00B200", 4: "#008000"}, 
             "gpu_h100": {1: "#ff0000", 2: "#C80000", 4: "#900000"}}

plt.figure(figsize=(5, 5))

for (gpu_type, n_gpus), s in df_combined.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["total_power_average"], s["request_goodput"],
            marker=gpu_type_styles[gpu_type], label=f"{n_gpus}x{gpu_name[gpu_type]}", 
            color=gpu_color.get(gpu_type, {}).get(n_gpus, "black"))


plt.xlabel("Total Power Average [W]", fontsize=15)
plt.ylabel("Request Goodput [req/s]", fontsize=15)
plt.title("Energy Usage vs Request Goodput by Number of GPUs", fontsize=15)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.xlim(0, None)
plt.ylim(0, None)

plt.savefig("figures/SLO_goodput.pdf", dpi=300, bbox_inches="tight")

plt.show()


# %%

# %%

plt.scatter(df_combined["mean_power_average"], df_combined["request_goodput"])


# %%
##########################################################################
# PREFILL
##########################################################################

df_sub = df_combined[df_combined["gpu_type"] == "gpu_a100"]

df_sub = df_sub[df_sub["max_output_tokens"] == 128]

# df_sub = df_sub[df_sub["number_input_tokens"] == 8192]

# df_sub = df_sub[df_sub["model_name"] == "Qwen3-0.6B"]

df_sub = df_sub[df_sub["request_rate"] == 1]

df_sub[["model_name", "mean_ttft_ms"]]

# %%

for g, df_sub_g in df_sub.groupby("model_name"):
    plt.scatter(df_sub_g["number_input_tokens"], df_sub_g["mean_ttft_ms"], label=g)

plt.xlabel("Number of input tokens")
plt.ylabel("TTFT (ms)")
plt.legend()
plt.show()

# %%

for g, df_sub_g in df_sub.groupby("model_name"):
    plt.scatter(df_sub_g["number_input_tokens"], df_sub_g["mean_power_average"], label=g)

plt.xlabel("Number of input tokens")
plt.ylabel("Power [W]")
plt.legend()
plt.show()

# %%

df_h100_1 = df_combined[df_combined["gpu_type"] == "gpu_h100"]
df_h100_1 = df_h100_1[df_h100_1["n_gpus"] == 1]


# %%

plt.scatter(df_h100_1["number_input_tokens"], df_h100_1["mean_power_average"])

# %%

plt.scatter(df_h100_1["max_output_tokens"], df_h100_1["mean_power_average"])


# %%

df_h100_1[["model_name", "request_rate","number_input_tokens", "max_output_tokens", "mean_power_average"]]



# %%
##########################################################################
# DECODE
##########################################################################

df_sub = df_combined[df_combined["gpu_type"] == "gpu_h100"]

df_sub = df_sub[df_sub["number_input_tokens"] == 256]

# df_sub = df_sub[df_sub["model_name"] == "Qwen3-0.6B"]

df_sub = df_sub[df_sub["max_output_tokens"] == 512]

df_sub = df_sub[df_sub["request_rate"] == 1]

df_sub[["model_name", "mean_tpot_ms"]]

# %%

for g, df_sub_g in df_sub.groupby("model_name"):
    print(g)
    plt.scatter(df_sub_g["max_output_tokens"], df_sub_g["mean_tpot_ms"], label=g)

plt.xlabel("Max output tokens")
plt.ylabel("tpot (ms)")
plt.legend()
plt.show()


# %%

##########################################################################
# Mapping
##########################################################################

hidden_sizes = {"Qwen3-0.6B": 1024, "Qwen3.5-9B": 4096, "Llama-3.1-8B-Instruct": 4096, "gemma-3-12b-it": 3840}

number_of_heads = {"Qwen3-0.6B": 16, "Qwen3.5-9B": 16, "Llama-3.1-8B-Instruct": 32, "gemma-3-12b-it": 16}

head_sizes = {}

for model in hidden_sizes.keys():
    head_sizes[model] = hidden_sizes[model] / number_of_heads[model]

intermediate_sizes = {"Qwen3-0.6B": 3072, "Qwen3.5-9B": 12288, "Llama-3.1-8B-Instruct": 14336, "gemma-3-12b-it": 15360}

# %%

df_tpot = df_sub[["model_name","mean_tpot_ms"]]
# %%

df_tpot["hidden_size"] = df_tpot["model_name"].map(hidden_sizes)


df_tpot["intermediate_size"] = df_tpot["model_name"].map(intermediate_sizes)

# %%

plt.scatter(df_tpot["hidden_size"], df_tpot["mean_tpot_ms"])

plt.xlim(0, None)
plt.ylim(0, None)


# %%


plt.scatter(df_tpot["intermediate_size"], df_tpot["mean_tpot_ms"])

plt.xlim(0, None)
plt.ylim(0, None)

# %%

df_tpot["t3"] = 4*df_tpot["hidden_size"]**2 + 2*df_tpot["hidden_size"]*df_tpot["intermediate_size"]
# %%

plt.scatter(df_tpot["t3"], df_tpot["mean_tpot_ms"])

plt.xlim(0, None)
plt.ylim(0, None)
# %%
