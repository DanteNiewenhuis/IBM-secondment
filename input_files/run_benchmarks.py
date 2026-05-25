from dataclasses import dataclass, asdict
import logging
import time
import os
import subprocess
import signal
import socket
import requests
import yaml
from itertools import product
import json

import glob
import pandas as pd

loglevel = os.getenv("LOGLEVEL", "INFO").upper()

logging.basicConfig(
    level=loglevel,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

logger = logging.getLogger(__name__)

hf_token = "hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXx"

host_ip = socket.gethostbyname(socket.gethostname())


@dataclass 
class LLMConfiguration:
    model: str
    max_model_len: int
    max_num_batched_tokens: int
    max_num_seqs: int
    tensor_parallel_size: int
    
    @property
    def identifier(self) -> str:
        return f"{self.model}_{self.max_model_len}_{self.max_num_batched_tokens}_{self.max_num_seqs}_{self.tensor_parallel_size}"
        
@dataclass 
class LLMModel:
    configuration: LLMConfiguration
    pid: int = None
    proc: subprocess.Popen = None
    port: int = 8000

    def __post_init__(self):
        logger.debug(f"Starting model with {self.configuration = }")
        
    def serve_LLM(self):
        logger.debug(f"Start serving LLM with {self.configuration = }")
        
        now = time.strftime("%Y-%m-%d_%H:%M:%S")
        
        if not os.path.isdir("vllm_logs"):
            os.makedirs("vllm_logs")
        
        log_file_name = f"vllm_logs/vllm_serve-{now}.log"
        err_file_name = f"vllm_logs/vllm_serve-{now}.err"
        log_file = open(log_file_name, "w")
        err_file = open(err_file_name, "w")

        logger.debug(f"Starting vLLM server and logging to {log_file_name}...")
        
        exec_env = dict(os.environ)
        exec_env["VLLM_BENCH_LOGLEVEL"] = "DEBUG"

        exec_env["HF_TOKEN"] = hf_token
        
        exec_env["PYTHONUNBUFFERED"] = "1"

        command = ["vllm", 
                "serve", 
                self.configuration.model, 
                "--tensor-parallel-size",
                str(self.configuration.tensor_parallel_size),
                "--max-num-seqs",
                str(self.configuration.max_num_seqs),
                "--host", 
                "0.0.0.0", 
                "--port", 
                "8000"]
        
        if self.configuration.max_model_len > 0:
            command += ["--max-model-len", str(self.configuration.max_model_len)]
        if self.configuration.max_num_batched_tokens > 0:
            command += ["--max-num-batched-tokens", str(self.configuration.max_num_batched_tokens)]
            
        logger.debug(f"Starting a vllm server with command: {' '.join(command)}")
        
        proc = subprocess.Popen(
            command,
            stdout=log_file,
            stderr=err_file,
            env=exec_env,
            text=True,
            preexec_fn=os.setsid   # 👈 THIS LINE FIXES IT
        )
        
        self.proc = proc
        self.pid = proc.pid
        
        logger.debug(f"Waiting for the server to be ready...")
        
        payload = {
            "model": self.configuration.model,
            "messages": [
                {"role": "user", "content": "hello"}
            ],
            "max_tokens": 1
        }

        session = requests.Session()
        
        while True:
            try:
                r = session.post(
                    "http://localhost:8000/v1/chat/completions",
                    json=payload,
                    timeout=5
                )
                if r.status_code == 200:
                    break
            except Exception:
                logger.debug("Server is not ready yet...")
                pass

            poll = proc.poll()
            logger.debug(f"process poll: {poll}")
            
            if poll is not None: # Check if the process is still running: None -> still running
                logger.error(f"Serving vLLM crashed. Check logs: {log_file_name}")
                
                raise Exception(f"Serving vLLM crashed. Check logs: {log_file_name}")
                
            time.sleep(5) # wait a second before retrying, so we don't spam the server with requests and give it some time to start up
        
        
        # while True:
        #     try:
        #         r = session.get(f"http://localhost:8000/v1/models", timeout=(2,5))
                
        #         logger.debug(f"Received response from server: {r}")
                
        #         if r.status_code == 200 and r.json():
        #             logger.debug("Server is ready!")
        #             break
        #     except requests.RequestException:
        #         logger.debug("Server is not ready yet...")
        #         pass  # still not ready    
            
        #     poll = proc.poll()
        #     logger.debug(f"process poll: {poll}")
            
        #     if poll is not None: # Check if the process is still running: None -> still running
        #         logger.error(f"Serving vLLM crashed. Check logs: {log_file_name}")
                
        #         raise Exception(f"Serving vLLM crashed. Check logs: {log_file_name}")
                
        #     time.sleep(5) # wait a second before retrying, so we don't spam the server with requests and give it some time to start up
        
        log_file.close()
        err_file.close()
        
        return True
        
    def is_available(self):
    
        logger.debug(f"Checking if vLLM server is available at http://localhost:8000/v1/models')...")
        
        try:
            r = requests.get(f"http://localhost:8000/v1/models", timeout=(2,5))
            
            if r.status_code == 200:
                logger.debug("Server is ready!")
                return True
        except requests.RequestException:
            logger.debug("Failed to connect to vLLM server.")
            return False
        
        return False
    

    def stopLLM(self):
        logger.debug(f"Stopping LLM with pid {self.pid}")

        if self.proc is None:
            logger.debug(f"Process is None, cannot kill process.")
            return
        
        try:
            pgid = os.getpgid(self.proc.pid)
        except:
            return
        
        if pgid is None:
            logger.debug(f"Process group ID is None, cannot kill process group.")
            return

        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return

        for _ in range(10):
            if self.proc.poll() is not None:
                return
            time.sleep(1)

        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return

        for _ in range(5):
            if self.proc.poll() is not None:
                return
            time.sleep(1)

        logger.debug(f"Did not kill the process")
        # Don't get stuck forever
        return
        

@dataclass
class LLMManager:
    activeLLM: LLMModel = None
    
    def getLLMModel(self, configuration: LLMConfiguration) -> bool:
        
        logger.debug(f"Getting LLM Model: {configuration}")
        
        if self.activeLLM == None:
            logger.debug(f"Active model is None")
            return self.serveLLMModel(configuration)
        
        if self.activeLLM.configuration == configuration:
            logger.debug(f"Model is already being served")
            
            if self.activeLLM.is_available():
                return True
        
        self.activeLLM.stopLLM()
        self.activeLLM = None
        
        return self.serveLLMModel(configuration)
        
    def serveLLMModel(self, configuration):
        logger.debug(f"Starting serving: {configuration}")
        
        self.activeLLM = LLMModel(configuration)
        
        try:
            self.activeLLM.serve_LLM()
        except Exception as e:
            logger.error(f"Failed to serve LLM model: {e}")
            self.activeLLM.stopLLM()
            self.activeLLM = None
            
            return False

        return True
    
    def stop(self):
        
        if self.activeLLM is not None:
            self.activeLLM.stopLLM()
            
    
@dataclass
class Workload:
    request_rate: int
    num_prompts: int
    number_input_tokens: int
    max_output_tokens: int
    model: str
    
    index: int = -1
    
    goodput: str = None
    dataset: str = "random"
    
    backend: str = "openai"
    base_url: str = f"http://localhost:8000"
    burstiness: float = 1
    
    dataset_path: str = None
    max_concurrency: int = None
    
    def run_benchmark(self):
        logger.debug(f"Starting benchmark of workload: {self}")
        
        # Copy over the environment and add required variables for the benchmark
        env = dict(os.environ)
        env["VLLM_BENCH_LOGLEVEL"] = logging.getLevelName(logger.getEffectiveLevel())

        if hf_token is not None:
            env["HF_TOKEN"] = hf_token

        if not os.path.isdir("results"):
            os.makedirs("results")

        # Output to a random file name
        f_name = f"results/benchmark_result_{self.index}.json"

        # Build the vllm bench serve command
        command = [
            "vllm",
            "bench",
            "serve",
            "--backend",
            self.backend,
            "--base-url",
            self.base_url,
            "--dataset-name",
            self.dataset,
            "--model",
            self.model,
            "--seed",
            "12345",
            "--num-prompts",
            f"{self.num_prompts!s}",
            "--save-result",
            "--metric-percentiles",
            "25,50,75,99",
            "--percentile-metrics",
            "ttft,tpot,itl,e2el",
            "--result-dir",
            ".",
            "--result-filename",
            f_name,
            "--burstiness",
            f"{self.burstiness!s}",
            "--num_warmups",
            "20",
        ]

        if self.dataset_path is not None:
            command.extend(["--dataset-path", self.dataset_path])
        if self.request_rate is not None:
            command.extend(["--request-rate", f"{self.request_rate!s}"])
        if self.max_concurrency is not None:
            command.extend(["--max-concurrency", f"{self.max_concurrency!s}"])
        if self.goodput is not None and len(self.goodput) > 0:
            command.extend(["--goodput"])
            command.extend(self.goodput.split())    

        benchmark_retries = 3
        timeout = 5
        
        for i in range(benchmark_retries):
            try:
                subprocess.check_call(command, env=env)  # noqa: S603
                break
            except subprocess.CalledProcessError as e:
                logger.warning(f"Command failed with return code {e.returncode}")
                if i < benchmark_retries - 1:
                    logger.warning(
                        f"Will try again after {timeout} seconds. {benchmark_retries - 1 - i} retries remaining"
                    )
                    time.sleep(timeout)
                    timeout *= 2
                else:
                    logger.error(
                        f"Failed to execute benchmark after {benchmark_retries} attempts"
                    )
                    raise Exception(f"Failed to execute benchmark {e}") from e
                
        return f_name

@dataclass
class ExperimentConfigurationSet:
    gpu_type: list[str]
    n_gpus: list[int]
    model: list[str]
    max_model_len: list[int]
    max_num_batched_tokens: list[int]
    max_num_seqs: list[int]
    tensor_parallel_size: list[int]
    
    request_rate: list[int]
    num_prompts: list[int]
    number_input_tokens: list[int]
    max_output_tokens: list[int]
    
    goodput: list[str] = None    
    # def get_goodput(self):
        
    #     if self.model == "/scratch-shared/dniewenhuis/IBM/.cache/models/Qwen3-0.6B":
    #         if self.number_input_tokens == 256:
    #             return "ttft:500 tpot:100"
    #         if self.number_input_tokens == 1024:
    #             return "ttft:1000 tpot:100"
    #         if self.number_input_tokens == 8192:
    #             return "ttft:4000 tpot:100"
        
    #     if self.model == "/scratch-shared/dniewenhuis/IBM/.cache/models/Qwen3.5-9B":
    #         if self.number_input_tokens == 256:
    #             return "ttft:500 tpot:100"
    #         if self.number_input_tokens == 1024:
    #             return "ttft:1000 tpot:100"
    #         if self.number_input_tokens == 8192:
    #             return "ttft:4000 tpot:100"
        
    #     if self.model == "/scratch-shared/dniewenhuis/IBM/.cache/models/Llama-3.1-8B-Instruct":
    #         if self.number_input_tokens == 256:
    #             return "ttft:500 tpot:100"
    #         if self.number_input_tokens == 1024:
    #             return "ttft:1000 tpot:100"
    #         if self.number_input_tokens == 8192:
    #             return "ttft:4000 tpot:100"
            
    #     if self.model == "/scratch-shared/dniewenhuis/IBM/.cache/models/gemma-3-12b-it":
    #         if self.number_input_tokens == 256:
    #             return "ttft:500 tpot:100"
    #         if self.number_input_tokens == 1024:
    #             return "ttft:1000 tpot:100"
    #         if self.number_input_tokens == 8192:
    #             return "ttft:4000 tpot:100"
            
                
@dataclass
class ExperimentConfiguration:
    gpu_type: str
    n_gpus: int
    
    model: str
    max_model_len: int
    max_num_batched_tokens: int
    max_num_seqs: int
    tensor_parallel_size: int
    
    request_rate: int
    num_prompts: int
    number_input_tokens: int
    max_output_tokens: int
    goodput: str = None
    
    @property
    def llm_model(self) -> LLMConfiguration:
        return LLMConfiguration(
            model=self.model,
            max_model_len = self.max_model_len,
            max_num_batched_tokens = self.max_num_batched_tokens,
            max_num_seqs = self.max_num_seqs,
            tensor_parallel_size = self.tensor_parallel_size
        )
    
    @property
    def workload(self) -> Workload:
        return Workload(
            model = self.model,
            request_rate = self.request_rate,
            num_prompts = self.num_prompts,
            number_input_tokens = self.number_input_tokens,
            max_output_tokens = self.max_output_tokens,
            goodput = self.goodput
        )
        
    def is_correct(self) -> bool:
        if self.number_input_tokens >= self.max_model_len:
            return False
        
        return True

llm_manager = LLMManager()

def run_benchmark(index, configuration: ExperimentConfiguration):
    logger.debug(f"Running benchmark {index} with config {configuration}")
    
    if not configuration.is_correct():
        logger.warning(f"Configuration for benchmark {index} is incorrect.")
        return
    
    llm_model = configuration.llm_model
    
    workload = configuration.workload
    workload.index = index
    
    print(f"index: {workload}")
    
    is_available = llm_manager.getLLMModel(llm_model)
    
    logger.debug(f"LLM model availability: {is_available}")
    
    if not is_available:
        logger.error(f"Failed to serve model for benchmark {index}")
        raise Exception(f"Failed to serve model for benchmark {index}")
    
    return workload.run_benchmark()

def run_benchmarks(config_set: ExperimentConfigurationSet):
    fields = asdict(config_set)
    
    # Handle optional field
    if fields["goodput"] is None:
        fields["goodput"] = [None]

    keys = fields.keys()
    values = fields.values()
    
    logger.info(f"Starting benchmarks with {len(list(product(*values)))} configurations...")

    for i, val in enumerate(product(*values)):
        logger.info(f"Running benchmark {i+1}/{len(list(product(*values)))}")
        
        combo = dict(zip(keys, val))
        logger.debug(f"{combo =}")
        
        config = ExperimentConfiguration(
            gpu_type = combo["gpu_type"],
            n_gpus = combo["n_gpus"],
            model = combo["model"],
            max_model_len = combo["max_model_len"],
            max_num_batched_tokens= combo["max_num_batched_tokens"],
            max_num_seqs = combo["max_num_seqs"],
            tensor_parallel_size = combo["tensor_parallel_size"],
            request_rate = combo["request_rate"],
            num_prompts = combo["num_prompts"],
            number_input_tokens = combo["number_input_tokens"],
            max_output_tokens = combo["max_output_tokens"],
            goodput = combo["goodput"]
        )
        
        try:
            f_name = run_benchmark(i, config)
        except Exception as e:
            logger.error(f"Failed to run benchmark {i} because of error: {e}")
            continue
        
        if f_name == None or not os.path.isfile(f_name):
            logger.warning(f"Result file not found for benchmark {i}")
            continue

        with open(f_name, "r") as f:
            result = json.load(f)
            logger.debug(f"Benchmark result: {result}")
            
        result["gpu_type"] = combo["gpu_type"]
        result["n_gpus"] = combo["n_gpus"]
        result["model"] = combo["model"]
        result["max_model_len"] = combo["max_model_len"]
        result["max_num_batched_tokens"] = combo["max_num_batched_tokens"]
        result["max_num_seqs"] = combo["max_num_seqs"]
        result["tensor_parallel_size"] = combo["tensor_parallel_size"]
        result["request_rate"] = combo["request_rate"]
        result["num_prompts"] = combo["num_prompts"]
        result["number_input_tokens"] = combo["number_input_tokens"]
        result["max_output_tokens"] = combo["max_output_tokens"]
        result["goodput"] = combo["goodput"]
        
        json.dump(result, open(f_name, "w"))
        
        time.sleep(2) # wait a bit between benchmarks to let the system stabilize

    logger.debug("All benchmarks completed. Stopping LLM server.")
    llm_manager.stop()
    
    logger.debug("LLM server stopped. Combining results...")
    combine_vllm_results()    
    
def load_yaml(path):
    with open(path) as stream:
        try:
            yaml_file = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            print(exc)
            
    input_dict = {x["identifier"]: x["propertyDomain"]["values"] for x in yaml_file["entitySpace"]}
            
    return ExperimentConfigurationSet(
        gpu_type = input_dict["gpu_type"],
        n_gpus = input_dict["n_gpus"],
        model=input_dict["model"],
        max_model_len = input_dict["max_model_len"],
        max_num_batched_tokens = input_dict["max_num_batched_tokens"],
        max_num_seqs = input_dict["max_num_seqs"],
        tensor_parallel_size = input_dict["tensor_parallel_size"],
        request_rate = input_dict["request_rate"],
        num_prompts = input_dict["num_prompts"],
        number_input_tokens = input_dict["number_input_tokens"],
        max_output_tokens = input_dict["max_output_tokens"],
        goodput = input_dict["goodput"]
    )
    
def combine_vllm_results():
    logger.debug("Combining results...")
    
    result_files = glob.glob("results/*.json")
    
    logger.debug(f"Found {len(result_files)} result files")
    
    all_results = []
    
    for f in result_files:
        with open(f) as json_file:
            data = json.load(json_file)
            all_results.append(data)
            
    df = pd.DataFrame(all_results)
    
    df = df.sort_values(by=["model", "max_model_len", "max_num_batched_tokens", "max_num_seqs", "request_rate", "number_input_tokens", "max_output_tokens"]).reset_index(drop=True)
    
    df.to_csv("vllm_combined_results.csv", index=False)
    
if __name__ == "__main__":
    logger.debug("Starting Experiment")
    
    config_set = load_yaml("input_files/vllm_request_rate_space_baremetal.yaml")
    
    run_benchmarks(config_set)
