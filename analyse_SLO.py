# %%

import shutil

import pandas as pd 
import matplotlib.pyplot as plt
import os
import glob

# %%

experiment_paths = glob.glob("experiments_old/*SLO*")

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
        missing_counter += 1
        
print(f"Found {found_counter} combined results files.")
print(f"Missing {missing_counter} combined results files.")

df_combined = pd.concat(dfs, ignore_index=True)
df_combined["model_name"] = df_combined.model.apply(lambda x: x.split("/scratch-shared/dniewenhuis/IBM/.cache/models/")[1])


# %%

df_combined["max_output_tokens"].value_counts()


# %%
##########################################################################
# PREFILL
##########################################################################

df_sub = df_combined[df_combined["max_output_tokens"] == 128]

# df_sub = df_sub[df_sub["number_input_tokens"] == 8192]

# df_sub = df_sub[df_sub["model_name"] == "Qwen3-0.6B"]

df_sub = df_sub[df_sub["request_rate"] == 1]

df_sub_a100 = df_sub[df_sub["gpu_type"] == "gpu_a100"]
df_sub_h100 = df_sub[df_sub["gpu_type"] == "gpu_h100"]

# df_sub[["model_name", "mean_ttft_ms"]]

# %%

for g, df_sub_g in df_sub_a100.groupby("model_name"):
    plt.scatter(df_sub_g["number_input_tokens"], df_sub_g["mean_ttft_ms"], 
                label=g, s=75)


plt.xlabel("Number of input tokens", fontsize=15)
plt.ylabel("TTFT [ms]", fontsize=15)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=12)

plt.savefig("figures/ttft_vs_input_tokens_a100.pdf", dpi=300, bbox_inches="tight")
plt.show()

# %%

for g, df_sub_g in df_sub_h100.groupby("model_name"):
    plt.scatter(df_sub_g["number_input_tokens"], df_sub_g["mean_ttft_ms"], 
                label=g, s=75)


plt.xlabel("Number of input tokens", fontsize=15)
plt.ylabel("TTFT [ms]", fontsize=15)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=12)

plt.savefig("figures/ttft_vs_input_tokens_h100.pdf", dpi=300, bbox_inches="tight")

plt.show()


# %%

for g, df_sub_g in df_sub.groupby("model_name"):
    plt.scatter(df_sub_g["number_input_tokens"], df_sub_g["mean_power_average"], label=g)

plt.xlabel("Number of input tokens")
plt.ylabel("Power [W]")
plt.legend()
plt.show()


# %%
##########################################################################
# DECODE
##########################################################################

df_sub = df_combined[df_combined["number_input_tokens"] == 256]

# df_sub = df_sub[df_sub["model_name"] == "Qwen3-0.6B"]

# df_sub = df_sub[df_sub["max_output_tokens"] == 512]

df_sub = df_sub[df_sub["request_rate"] == 1]

df_sub_a100 = df_sub[df_sub["gpu_type"] == "gpu_a100"]
df_sub_h100 = df_sub[df_sub["gpu_type"] == "gpu_h100"]

df_sub[["model_name", "mean_tpot_ms"]]

# %%

for g, df_sub_g in df_sub_a100.groupby("model_name"):
    print(g)
    plt.scatter(df_sub_g["max_output_tokens"], df_sub_g["mean_tpot_ms"], 
                label=g, s=75)

plt.xlabel("Max Output Tokens", fontsize=15)
plt.ylabel("TPOT [ms]", fontsize=15)

plt.ylim(0, None)
plt.xlim(0, None)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=12, loc='upper right', bbox_to_anchor=(0.96, 0.98))

plt.savefig("figures/tpot_vs_output_tokens_a100.pdf", dpi=300, bbox_inches="tight")

plt.show()

# %%

for g, df_sub_g in df_sub_h100.groupby("model_name"):
    print(g)
    plt.scatter(df_sub_g["max_output_tokens"], df_sub_g["mean_tpot_ms"], 
                label=g, s=75)

plt.xlabel("Max Output Tokens", fontsize=15)
plt.ylabel("TPOT [ms]", fontsize=15)

plt.ylim(0, None)
plt.xlim(0, None)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=12, loc='upper right', bbox_to_anchor=(0.96, 0.98))

plt.savefig("figures/tpot_vs_output_tokens_h100.pdf", dpi=300, bbox_inches="tight")
plt.show()


# %%

# %%

df_qwen3_0_6b = df_sub_h100[df_sub_h100["model_name"] == "Qwen3-0.6B"]

plt.scatter(df_qwen3_0_6b["max_output_tokens"], df_qwen3_0_6b["mean_tpot_ms"], label="Qwen3-0.6B", s=75)

plt.xlabel("Max Output Tokens", fontsize=15)
plt.ylabel("TPOT [ms]", fontsize=15)

# plt.ylim(0, None)
# plt.xlim(0, None)

plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
# plt.legend(fontsize=12, loc='upper right', bbox_to_anchor=(0.92, 0.98))

plt.savefig("figures/tpot_vs_output_tokens_qwen3_0_6b.pdf", dpi=300, bbox_inches="tight")

plt.show()


    
# %%

for c in df_combined.columns:
    print(c)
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

plt.xlabel("Hidden Size")
plt.ylabel("TPOT [ms]")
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
