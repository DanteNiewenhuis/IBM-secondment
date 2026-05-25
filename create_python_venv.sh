# Install uv
echo -e "Installing uv\n"
# curl -LsSf https://astral.sh/uv/install.sh | sh

# Create a virtual environment with Python 3.12 and install dependencies
echo -e "Creating virtual environment\n"
uv venv .test --python 3.12 --seed --clear
source .test/bin/activate

# Install vLLM with the appropriate torch backend
# echo -e "Installing vLLM\n"
# uv pip install vllm --torch-backend=auto

# Install ADO dependencies for vLLM
echo -e "Installing ADO dependencies for vLLM\n"
uv pip install hyperopt # Parameter optimization

# Install ADO
echo -e "Installing ADO\n"

uv pip install -e ado
uv pip install -e ado/plugins/actuators/vllm_performance
uv pip install -e ado/plugins/operators/ray_tune