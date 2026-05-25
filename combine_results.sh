

experiment_paths=('experiments/2026-04-19_22-44-01_model=Qwen3-0.6B_GPU=gpu_a100_NGPUS=2' \
'experiments/2026-04-19_22-44-02_model=Qwen3-0.6B_GPU=gpu_h100_NGPUS=1' \
'experiments/2026-04-19_22-44-03_model=Qwen3-0.6B_GPU=gpu_h100_NGPUS=2' \
'experiments/2026-04-19_22-44-03_model=Qwen3-0.6B_GPU=gpu_h100_NGPUS=4' \
'experiments/2026-04-19_22-44-00_model=Qwen3-0.6B_GPU=gpu_a100_NGPUS=1' \
'experiments/2026-04-19_22-44-02_model=Qwen3-0.6B_GPU=gpu_a100_NGPUS=4')

for str in ${experiment_paths[@]}; do
  echo $str
  cd $str
  python3 input_files/combine_results.py
  cd ../../
done