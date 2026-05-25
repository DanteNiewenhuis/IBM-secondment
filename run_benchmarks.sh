# Loading necessary modules

# python input_files/remove_ado_config.py

echo -e "Starting Bash Scripts\n"

LLM_MODEL="Qwen/Qwen3-0.6B"
# LLM_MODEL="meta-llama/Llama-4-Scout-17B-16E-Instruct"
# LLM_MODEL="meta-llama/Llama-3.3-70B-Instruct"

# LLM_MODEL="Qwen/Qwen3.5-122B-A10B"

# LLM_MODEL="Qwen/Qwen3.5-27B"

# LLM_MODEL="/scratch-shared/dniewenhuis/IBM/.cache/models/Llama-3.1-8B-Instruct"
export LLM_MODELS="/scratch-shared/dniewenhuis/IBM/.cache/models/Qwen3-0.6B,\
/scratch-shared/dniewenhuis/IBM/.cache/models/Qwen3.5-9B,\
/scratch-shared/dniewenhuis/IBM/.cache/models/Llama-3.1-8B-Instruct,\
/scratch-shared/dniewenhuis/IBM/.cache/models/gemma-3-12b-it"
MODEL_NAME="${LLM_MODELS##*/}"
ADO_SPACE="input_files/vllm_request_rate_space_baremetal.yaml"

BASE_FOLDER="/scratch-shared/dniewenhuis/IBM"

REQUEST_RATES=(64 32 16)
INPUT_SIZES=(256 1024 8192)
OUTPUT_SIZES=(100 256 512)
SLOS=("ttft:250 tpot:100" "ttft:400 tpot:100" "ttft:2000 tpot:100")

for NUM_SEQS in 1 4 8 16 32 64 128; do
    for GPU_TYPE in "gpu_a100" "gpu_h100"; do
        echo -e "Running experiment with gpu_type=${GPU_TYPE}\n"
        for NGPUS in 1; do
            echo -e "Running experiment with n_gpus=${NGPUS}\n"

            cd $BASE_FOLDER
            OUTPUT_FOLDER="${BASE_FOLDER}/experiments/$(date '+%Y-%m-%d_%H-%M-%S')_SLO_GPU=${GPU_TYPE}_NGPUS=${NGPUS}_SEQS=${NUM_SEQS}"
            mkdir -p $OUTPUT_FOLDER
            cp -r input_files $OUTPUT_FOLDER/input_files
            cd $OUTPUT_FOLDER

            yq -i "(.entitySpace[] | select(.identifier == \"n_gpus\") | .propertyDomain.values) = [$NGPUS]" $ADO_SPACE
            yq -i "(.entitySpace[] | select(.identifier == \"tensor_parallel_size\") | .propertyDomain.values) = [$NGPUS]" $ADO_SPACE
            yq -i '(.entitySpace[] | select(.identifier == "model") | .propertyDomain.values) = (env(LLM_MODELS) | split(","))' "$ADO_SPACE"

            # yq -i "(.entitySpace[] | select(.identifier == \"number_input_tokens\") | .propertyDomain.values) = [${INPUT_SIZES[$i]}]" $ADO_SPACE
            # yq -i "(.entitySpace[] | select(.identifier == \"max_output_tokens\") | .propertyDomain.values) = [${OUTPUT_SIZES[$i]}]" $ADO_SPACE
            # yq -i "(.entitySpace[] | select(.identifier == \"request_rate\") | .propertyDomain.values) = [${REQUEST_RATES[$i]}]" $ADO_SPACE
            
            # yq -i "(.entitySpace[] | select(.identifier == \"goodput\") | .propertyDomain.values) = [\"${SLOS[$i]}\"]" $ADO_SPACE

            yq -i "(.entitySpace[] | select(.identifier == \"max_num_seqs\") | .propertyDomain.values) = [$NUM_SEQS]" $ADO_SPACE
            yq -i "(.entitySpace[] | select(.identifier == \"request_rate\") | .propertyDomain.values) = [$NUM_SEQS]" $ADO_SPACE

            # NUM_PROMPTS=$(($((60*$NUM_SEQS))+1))
            NUM_PROMPTS=1
            yq -i "(.entitySpace[] | select(.identifier == \"num_prompts\") | .propertyDomain.values) = [$NUM_PROMPTS]" $ADO_SPACE


            yq -i "(.entitySpace[] | select(.identifier == \"gpu_type\") | .propertyDomain.values) = [\"$GPU_TYPE\"]" $ADO_SPACE

            JOB_NAME=SLO.$NUM_SEQS.$GPU_TYPE.$NGPUS
            # JOB_NAME="${JOB_NAME/_/}"

            # sbatch \
            # --output=slurm-endpoint_throughput_experiment.out \
            # --partition=$GPU_TYPE \
            # --gpus=$NGPUS \
            # input_files/endpoint_throughput_experiment.job  
            sbatch --output=slurm-endpoint_throughput_experiment.out --gpus=$NGPUS --partition=$GPU_TYPE --job-name=$JOB_NAME input_files/endpoint_throughput_experiment.job
            sleep 1
        done
    done
done