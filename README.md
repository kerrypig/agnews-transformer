# News Topic Classification with a Small Transformer Encoder

CSC413 project: AG News classification using a small Transformer encoder and a TF-IDF logistic regression baseline.

Project initialized. Implementation and experiment documentation will be added.

## Local environment (Windows / PowerShell)

Use Python 3.12 and the project-local `.venv`. The environment includes PyTorch
for the Transformer, Hugging Face Datasets for AG News, scikit-learn for the
TF-IDF/logistic regression baseline, and NumPy, Matplotlib, and tqdm for experiments.

From the project directory, create the environment if it does not already exist:

```powershell
py -3.12 -m venv .venv
```

Install the GPU build first, then the pinned project dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The GPU configuration targets the local NVIDIA RTX 4060 Laptop GPU using the
[official PyTorch CUDA 12.8 wheel](https://pytorch.org/get-started/previous-versions/#v2110).
The wheel includes the CUDA runtime; a separate CUDA Toolkit installation is not
needed for this project. Keep an NVIDIA driver compatible with CUDA 12.8 installed.

For a machine without an NVIDIA GPU, replace the PyTorch installation command with:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

### Verify and run

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
.\.venv\Scripts\python.exe data\data.py
```

The data script downloads [AG News](https://huggingface.co/datasets/fancyzhx/ag_news)
on its first run and prints the text and label features. Hugging Face stores the
download in `%USERPROFILE%\.cache\huggingface` by default and reuses it on later runs.

In PyCharm, select the existing interpreter at `.venv\Scripts\python.exe`.
The commands above work without activating the environment. To use `python`
directly in a PowerShell terminal, activate it with `.\.venv\Scripts\Activate.ps1`;
run `deactivate` when finished.
