# %%

import shutil

import pandas as pd 

import matplotlib.pyplot as plt
import os
import glob

# %%

experiment_paths = glob.glob("experiments/2026-04-22_22-3*")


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
        missing_counter += 1
        
print(f"Found {found_counter} combined results files.")
print(f"Missing {missing_counter} combined results files.")

df = pd.concat(dfs, ignore_index=True)

# %%

columns = df.columns

# %%

energy_columns = [x for x in columns if "energy" in x]

print("Energy columns:")
print(energy_columns)
# %%

df["energy_usage_total"]/1000

# %%

plt.scatter(df["request_goodput"], df["energy_usage_total"]/1000)
plt.xlabel("Request Goodput [req/s]")
plt.ylabel("Energy Usage [J]")
plt.title("Energy Usage vs Request Goodput")
plt.show()

# %%

n_gpu_styles = {1: "o", 2: "s", 4: "^", 8: "D"}
gpu_type_color = {"gpu_a100": "blue", "gpu_h100": "red"}

gpu_name = {"gpu_a100": "A100", "gpu_h100": "H100"}

for (gpu_type, n_gpus), s in df.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["request_goodput"], s["energy_usage_total"], 
                marker=n_gpu_styles[n_gpus], label=f"{n_gpus} {gpu_name[gpu_type]}", 
                color=gpu_type_color.get(gpu_type, "black"))

plt.xlabel("Request Goodput [req/s]")
plt.ylabel("Energy Usage [J]")
plt.title("Energy Usage vs Request Goodput by Number of GPUs")
plt.legend(title="Number of GPUs")

plt.show()

# %%

for (gpu_type, n_gpus), s in df.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["request_throughput"], s["energy_usage_total"], 
                marker=n_gpu_styles[n_gpus], label=f"{n_gpus} {gpu_name[gpu_type]}", 
                color=gpu_type_color.get(gpu_type, "black"))

plt.xlabel("Request Throughput [req/s]")
plt.ylabel("Energy Usage [J]")
plt.title("Energy Usage vs Request Throughput by Number of GPUs")
plt.legend(title="Number of GPUs")

plt.show()
# %%

df["mean_power_sum"] = df["mean_power_average"] * df["n_gpus"]

# %%

df

# %%
for (gpu_type, n_gpus), s in df.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["mean_power_sum"], s["request_goodput"],
                marker=n_gpu_styles[n_gpus], label=f"{n_gpus} {gpu_name[gpu_type]}", 
                color=gpu_type_color.get(gpu_type, "black"))

plt.xlabel("Request Throughput [req/s]")
plt.ylabel("Mean Power Draw [W]")
plt.title("Mean Power Draw vs Request Goodput by Number of GPUs")
plt.legend(title="Number of GPUs")

plt.show()

# %%
for (gpu_type, n_gpus), s in df.groupby(["gpu_type", "n_gpus"]):
    plt.scatter(s["mean_power_sum"], s["request_throughput"],
                marker=n_gpu_styles[n_gpus], label=f"{n_gpus} {gpu_name[gpu_type]}", 
                color=gpu_type_color.get(gpu_type, "black"))

plt.xlabel("Request Throughput [req/s]")
plt.ylabel("Mean Power Draw [W]")
plt.title("Mean Power Draw vs Request Throughput by Number of GPUs")
plt.legend(title="Number of GPUs")

plt.show()


# %%

model_columns = ["gpu_type", "n_gpus", "max_model_len", "max_num_batched_tokens", "max_num_seqs"]
df.sort_values(by="request_goodput", ascending=False)[model_columns + ["request_goodput", "request_throughput", "energy_usage_total"]]

# %%

df_a100 = df[df["gpu_type"] == "gpu_a100"].sort_values(by="request_goodput", ascending=False)

plt.scatter(df_a100["request_goodput"], df_a100["mean_power_average"])

plt.xlabel("Request Goodput [req/s]")
plt.ylabel("Energy Usage [J]")
plt.title("Energy Usage vs Request Goodput for A100")
plt.show()

# %%

df_a100.sort_values(by="request_goodput", ascending=False)[model_columns + ["request_goodput", "request_throughput", "max_power_average", "energy_usage_total"]]
# %%

df_small = df[df["number_input_tokens"] == 256].sort_values(by="request_goodput", ascending=False)

# %%

df_small = df_small[df_small["completed"] == 1024]

# %%

df_small


# %%

for c in df.columns:
    print(c)
# %%

df_small.sort_values(by="request_goodput", ascending=False)[model_columns + ["request_goodput", "request_throughput", "max_power_average", "energy_usage_total"]]
# %%

plt.scatter(df_small["max_num_batched_tokens"], df_small["mean_power_sum"])
plt.xlabel("Max Number of Batched Tokens")
plt.ylabel("Mean Power Draw [W]")

# %%

df_small.sort_values(by="energy_usage_total", ascending=False)[model_columns + ["request_goodput", "request_throughput", "mean_power_sum", "energy_usage_total"]]


# %%

df_small["n_gpus"].value_counts()
# %%

##########################################################################################################################
##########################################################################################################################
##########################################################################################################################
##########################################################################################################################

# %%

experiment_name = "2026-04-22_22-31-46_model=Llama-3.1-8B-Instruct_GPU=gpu_h100_NGPUS=1_INP=256_OUT=100"

experiment_path = f"/scratch-shared/dniewenhuis/IBM/experiments/{experiment_name}"

df_combined = pd.read_csv(f"{experiment_path}/combined_results.csv")

df_gpu = pd.read_csv(f"{experiment_path}/gpu_log_fixed.csv")

df_combined["model_name"] = df_combined.model.apply(lambda x: x.split("/scratch-shared/dniewenhuis/IBM/.cache/models/")[1])


df_combined = df_combined[df_combined["completed"] > 0]

print(len(df_combined))
print(df_combined["request_rate"].unique())

# %%

benchmark = df_combined[df_combined["number_input_tokens"] == 8190]

# benchmark = benchmark[benchmark["model_name"] == "Qwen3-0.6B"]
benchmark = benchmark[benchmark["model_name"] == "Qwen3.5-9B"]

benchmark = benchmark.iloc[0]

# %%

print(f"request_rate: {benchmark['request_rate']}")
print(f"number_input_tokens: {benchmark['number_input_tokens']}")
print(f"max_output_tokens: {benchmark['max_output_tokens']}")

print(f"duration: {benchmark['duration']}")

# df_gpu_benchmark = df_gpu[(df_gpu["timestamp"] >= benchmark["benchmark_start_ts"]) & (df_gpu["timestamp"] <= benchmark["benchmark_end_ts"])]

df_gpu_benchmark = df_gpu[(df_gpu["timestamp"] >= benchmark["benchmark_start_ts"]) & (df_gpu["timestamp"] <= benchmark["benchmark_end_ts"])]


df_gpu_benchmark["power"].plot()

# %%

benchmark[["model_name", "mean_power_average", "max_power_average", "energy_usage_total"]]

# %%

first_benchmark = df_combined.iloc[0]

df_gpu[df_gpu["timestamp"] <= first_benchmark["benchmark_start_ts"]][["timestamp", "power"]].plot(x="timestamp", y="power")

# %%

df_combined["request_rate"]

# %%

model_style = {"Qwen3-0.6B": "o", "Qwen3.5-9B": "^", "Llama-3.1-8B-Instruct": "*"}

for model, s in df_combined.groupby("model_name"):
    print(model)
    plt.scatter(s["number_input_tokens"], s["mean_power_average"],
                marker=model_style[model], label=f"{model}")


plt.xlabel("number input tokens")
plt.ylabel("mean power [W]")

plt.legend()

# plt.scatter(df_combined["number_input_tokens"], df_combined["mean_power_average"])

plt.show()

# %%

model_columns = ["gpu_type", "n_gpus", "max_model_len", "max_num_seqs"]


df_combined[df_combined["number_input_tokens"] == 510][model_columns + ["model_name", "mean_power_average", "max_power_average"]]

# %%

model_style = {"Qwen3-0.6B": "o", "Qwen3.5-9B": "^"}

for model, s in df_combined.groupby("model_name"):
    print(model)
    plt.scatter(s["number_input_tokens"], s["mean_power_average"],
                marker=model_style[model], label=f"{model}"
                , color="blue")

for model, s in df_combined_2.groupby("model_name"):
    print(model)
    plt.scatter(s["number_input_tokens"], s["mean_power_average"],
                marker=model_style[model], label=f"{model}",
                color="orange")

plt.xlabel("number input tokens")
plt.ylabel("mean power [W]")

plt.legend()

# plt.scatter(df_combined["number_input_tokens"], df_combined["mean_power_average"])

plt.show()
# %%


df_combined["duration"].describe()

# %%

df_combined_2["duration"].describe()


# %%

for c in df_combined.columns:
    print(c)
# %%


plt.scatter(df_combined["number_input_tokens"], df_combined["mean_ttft_ms"])


# %%

df_combined[df_combined["mean_ttft_ms"] == 0]
# %%
