VLLM_DISABLE_COMPILE=1

uv run -- vllm serve Qwen/Qwen3-0.6B --host 0.0.0.0 --port 8000 & VLLM_PID=$! # Add "--tensor_parallel_size n" when using multiple GPUs

# uv run -- vllm serve Qwen/Qwen3.5-35B-A3B --host 0.0.0.0 --port 8000 \
#        --tensor_parallel_size 1 \
#        --max-model-len 3072 \
#        --max-num-batched-tokens 98304 \
#        --max-num-seqs 32 \
#        --no-enable-chunked-prefill \
#        & VLLM_PID=$! # Add "--tensor_parallel_size n" when using multiple GPUs

echo -e "$(date '+%Y-%m-%d %H:%M:%S.%3N'): ⏳ Waiting for vLLM to be ready... \n"

until curl -s "http://localhost:8000/v1/models" > /dev/null 2>&1; do
  if !kill -0 "$VLLM_PID" 2>/dev/null; then
    echo -e "$(date '+%Y-%m-%d %H:%M:%S.%3N'): ❌ vLLM crashed. Check logs:"
    tail -n 50 "$LOG_DIR/vllm.log"
    exit 1
  fi
  sleep 2
done

echo -e "$(date '+%Y-%m-%d %H:%M:%S.%3N'): vLLM is ready!\n"