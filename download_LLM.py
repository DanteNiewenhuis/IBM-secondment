from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen3.5-35B-A3B",
    local_dir="/scratch-shared/dniewenhuis/IBM/.cache/models/Qwen3.5-35B-A3B",
    local_dir_use_symlinks=False
)