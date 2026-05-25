import subprocess
import requests
import uuid

base_url = "http://localhost:8000"
model_name = "Qwen/Qwen3-0.6B"

def check_vllm_available(base_url, model_name):
    print(f"Checking if vLLM server is available at {base_url}...")
    
    try:
        r = requests.get(f"{base_url}/v1/models", timeout=2)
        
        print(r.json())
        
        if r.status_code == 200:
            print("Server is ready!")
            return True
    except requests.RequestException:
        return False    
    
    return False

def serve_llm(base_url=base_url, model_name=model_name):
    print(f"Start loading the LLM")
    
    log_file = open("vllm_serve.log", "w")

    print("Starting vLLM server...")

    command = ["vllm", "serve", model_name, "--host", "0.0.0.0", "--port", "8000"]
    proc = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT,)

    print(f"Waiting for the server to be ready...")

    while True:
        try:
            r = requests.get(f"{base_url}/v1/models", timeout=2)
            
            if r.status_code == 200:
                print("Server is ready!")
                break
        except requests.RequestException:
            pass  # still not ready    
        
        if proc.poll() is not None: # Check if the process is still running: None -> still running
            print(f"Serving vLLM crashed. Check logs:")
    
    log_file.close()
    
    
print(f"Start Script")

# is_available = check_vllm_available(base_url, model_name)

# if not is_available:
#     print(f"vLLM server is not available. Starting the server...")
#     serve_llm(base_url=base_url, model_name=model_name)

f_name = f"{uuid.uuid4().hex}.json"

command = [
    "vllm",
    "bench",
    "serve",
    "--backend",
    "vllm",
    "--base-url",
    base_url,
    "--dataset-name",
    "random",
    "--model",
    model_name,
    "--seed",
    "12345",
    "--num-prompts",
    f"{10!s}",
    "--save-result",
    "--metric-percentiles",
    "25,50,75,99",
    "--percentile-metrics",
    "ttft,tpot,itl,e2el",
    "--result-dir",
    ".",
    "--result-filename",
    f_name
]

print(f"Running benchmark with command: {' '.join(command)}")

subprocess.check_call(command)