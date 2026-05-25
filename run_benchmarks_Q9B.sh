# Loading necessary modules

# python input_files/remove_ado_config.py

echo -e "Starting Bash Scripts\n"

LLM_MODEL="Qwen/Qwen3-0.6B"

export LLM_MODELS="/scratch-shared/dniewenhuis/IBM/.cache/models/Qwen3.5-9B"
MODEL_NAME="${LLM_MODELS##*/}"
ADO_SPACE="input_files/vllm_request_rate_space_baremetal.yaml"

BASE_FOLDER="/scratch-shared/dniewenhuis/IBM"

REQUEST_RATES=(32 8 1)
INPUT_SIZES=(256 1024 8192)
OUTPUT_SIZES=(100 256 512)
SLOS=("ttft:500 tpot:100" "ttft:1000 tpot:100" "ttft:4000 tpot:100")

for i in 0 1 2; do
    for GPU_TYPE in "gpu_a100" "gpu_h100"; do
        echo -e "Running experiment with gpu_type=${GPU_TYPE}\n"
        for NGPUS in 1 2 4; do
            echo -e "Running experiment with n_gpus=${NGPUS}\n"

            cd $BASE_FOLDER
            OUTPUT_FOLDER="${BASE_FOLDER}/experiments/$(date '+%Y-%m-%d_%H-%M-%S')_BENCH_MODEL=${MODEL_NAME}_GPU=${GPU_TYPE}_NGPUS=${NGPUS}_WORKLOAD=${i}"
            mkdir -p $OUTPUT_FOLDER
            cp -r input_files $OUTPUT_FOLDER/input_files
            cd $OUTPUT_FOLDER

            yq -i "(.entitySpace[] | select(.identifier == \"gpu_type\") | .propertyDomain.values) = [\"$GPU_TYPE\"]" $ADO_SPACE

            yq -i "(.entitySpace[] | select(.identifier == \"n_gpus\") | .propertyDomain.values) = [$NGPUS]" $ADO_SPACE
            yq -i "(.entitySpace[] | select(.identifier == \"tensor_parallel_size\") | .propertyDomain.values) = [$NGPUS]" $ADO_SPACE
            yq -i '(.entitySpace[] | select(.identifier == "model") | .propertyDomain.values) = (env(LLM_MODELS) | split(","))' "$ADO_SPACE"

            yq -i "(.entitySpace[] | select(.identifier == \"number_input_tokens\") | .propertyDomain.values) = [${INPUT_SIZES[$i]}]" $ADO_SPACE
            yq -i "(.entitySpace[] | select(.identifier == \"max_output_tokens\") | .propertyDomain.values) = [${OUTPUT_SIZES[$i]}]" $ADO_SPACE
            yq -i "(.entitySpace[] | select(.identifier == \"request_rate\") | .propertyDomain.values) = [${REQUEST_RATES[$i]}]" $ADO_SPACE
            
            yq -i "(.entitySpace[] | select(.identifier == \"goodput\") | .propertyDomain.values) = [\"${SLOS[$i]}\"]" $ADO_SPACE

            NUM_PROMPTS=$(($((30*${REQUEST_RATES[$i]}))))
            yq -i "(.entitySpace[] | select(.identifier == \"num_prompts\") | .propertyDomain.values) = [$NUM_PROMPTS]" $ADO_SPACE

            JOB_NAME=BENCH.Q9B.$i.$GPU_TYPE.$NGPUS
            
            sbatch --gpus=$NGPUS --partition=$GPU_TYPE --job-name=$JOB_NAME input_files/endpoint_throughput_experiment.job
            sleep 1
        done
    done
done