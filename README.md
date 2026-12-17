# <img src="logo_small.png" width="48" align="center"> IntelGuard

**CAN AI CHALLENGE 2025 — SILVER WINNER**

IntelGuard is a **Silver-winning project** in the [CAN AI Innovation Challenge 2025](https://www.ioai-canada.org/can-ai-rules-submission), selected for **Silver in the Junior Division** and **Silver in AI for Business & Finance**.

Built by **Y. Mok** and **O. Yu** as **Team Medjays**, IntelGuard is an all-in-one desktop cybersecurity toolkit for vulnerability discovery, executable suspiciousness analysis, SQL injection testing, command generation, and AI-assisted reporting.

> Official result: [CAN AI 2025 Results](https://www.ioai-canada.org/can-ai-2025-results) — **Medjays / Intel Guard / Y. Mok / O. Yu / Silver / AI for Business & Finance / Silver**

<p align="center">
  <img src="logo_small.png" alt="IntelGuard logo" width="180">
</p>

---

## Why IntelGuard

Security teams and developers often need several separate tools to identify targets, collect open-port information, run vulnerability checks, test web parameters for SQL injection, inspect suspicious executables, and generate readable reports.

IntelGuard combines these workflows in a dark, tabbed desktop interface backed by Nmap, bundled SQLMap, PyTorch, ONNX Runtime, scikit-learn, and a DeepSeek language model.

## Features

### Vulnerability scanning
- Add named targets from the GUI.
- Accept IPv4 addresses, domains, and URLs.
- Detect whether a target is reachable.
- Gather open TCP ports and available OS information with Nmap.
- Generate and run service-aware Nmap NSE commands.
- Run SQLMap automatically when a URL contains query parameters.
- Save generated vulnerability reports to a configurable location.

### Executable suspiciousness analysis
- Select a portable executable (`.exe`) through a file picker.
- Extract file size, section count, entry-point RVA, import count, and whole-file entropy with `pefile`.
- Apply a feature selector and scaler.
- Return a suspiciousness score through an ONNX linear-regression model.
- Present Low, Medium, or High threat guidance in the GUI.

### Integrated command and report generation
- A custom PyTorch transformer predicts Nmap-style commands from target data.
- Syntax-aware token embeddings distinguish commands, flags, values, and special tokens.
- DeepSeek generates a human-readable description and remediation guidance from raw scan output.
- An in-app command prompt supports Command Prompt or PowerShell.

---

## Screenshots

The repository includes generated training and evaluation assets:

| Asset | Purpose |
|---|---|
| `logo_small.png` | IntelGuard application logo |
| `training_curves.png` | Model training curves |
| `training_history.png` | Training history visualization |
| `regression_results.png` | Suspiciousness regression scatter plot |

---

## System Requirements

- Windows 10/11 is recommended.
- Python 3.12.
- Nmap installed and available on `PATH`.
- Internet access for Hugging Face model downloads and SQLMap operation.
- A CUDA-capable GPU is optional; CPU execution is supported.
- At least 16 GB RAM is recommended for the DeepSeek 7B report model.

## Installation

### 1. Clone the repository

Install [Git LFS](https://git-lfs.com/) before cloning if model binaries are needed:

```bash
git lfs install
git clone https://github.com/orangetheorange/IntelGuard.git
cd IntelGuard
git lfs pull
```

### 2. Create a Python environment

The supplied Conda environment captures the Windows development environment used by the project:

```bash
conda env create -f enviroments_conda.yml
conda activate <environment-name>
```

Because the supplied YAML is a full Anaconda export, a smaller environment may be easier to reproduce:

```bash
conda create -n intelguard python=3.12
conda activate intelguard
pip install customtkinter pillow torch transformers pefile numpy pandas \
  onnxruntime joblib scikit-learn matplotlib skl2onnx evaluate tqdm
```

### 3. Install Nmap

Download Nmap from [nmap.org](https://nmap.org/download.html) and ensure `nmap` is available on `PATH`.

Windows installs commonly use:

```text
C:\Program Files (x86)\Nmap
```

The scanner also checks this location automatically.

### 4. Launch IntelGuard

```bash
python main.py
```

---

## Quick Start

1. Start the application with `python main.py`.
2. Open **Vulnerabilities** and choose **+ New Target**.
3. Enter a name and an IP address, domain, or URL.
4. Start the scan.
5. Open **Virus Scan** to analyze a local executable.
6. Configure the report directory and preferred shell under **Settings**.

Before scanning another system, obtain explicit authorization. IntelGuard can run active network and SQL injection tests.

---

## How It Works

```text
Target → reachability/type detection → Nmap scan
                                      ├→ ML command generation
                                      ├→ SQLMap for parameterized URLs
                                      └→ DeepSeek AI report generation

PE executable → PE metadata + entropy → feature selection/scaling
                                      → ONNX suspiciousness model

Desktop GUI → CustomTkinter interface → scan threads + report settings
```

### Vulnerability pipeline

1. `main.py` manages the GUI and target lifecycle.
2. `socket_processes.py` identifies IP/domain/URL input, checks reachability, and runs Nmap.
3. `commandgen.py` selects relevant Nmap NSE scripts for discovered services.
4. `SQLscan.py` builds a SQLMap command for URLs containing parameters.
5. `VulnScan.py` orchestrates the scan and invokes report generation.
6. `report.py` sends the raw result to the DeepSeek chat model.
7. Reports are written to the location configured in `intelguard_config.json`.

### Executable pipeline

1. `virusscan.py` opens a local executable selection dialog.
2. `pefile` extracts structural features and entropy.
3. `selector.pkl` selects the model features.
4. `scaler.pkl` normalizes them.
5. `linear_regression.onnx` predicts a suspiciousness level.

### Command-generation pipeline

`IntelGaurdScannerTraining.py` trains `IntelGuardNet` on target, status, port, and OS records. `IntelGuardNet.py` is a syntax-aware transformer encoder-decoder with command, flag, value, and special-token embeddings. `scanner_load.py` loads the trained weights for standalone command generation.

---

## Project Structure

```text
main.py                             CustomTkinter desktop application
VulnScan.py                         Vulnerability scan coordinator
socket_processes.py                 Target identification and Nmap scanning
commandgen.py                       Service-aware Nmap command generation
SQLscan.py                          SQLMap command construction
report.py                           DeepSeek-generated report text
virusscan.py                        PE feature extraction and ONNX inference
generate-virus-dataset.py           Synthetic executable dataset generator
virus.py                            Suspiciousness model training script
IntelGuardNet.py                    Syntax-aware transformer model
IntelGaurdScannerTraining.py        Command model training pipeline
scanner_load.py                     Standalone command-model loader
sqlmap/                             Bundled SQLMap source
logo_small.png                      Application logo
linear_regression.onnx              Executable suspiciousness model
selector.pkl                        Feature selector
scaler.pkl                          Feature scaler
final_model.pth                     Final command-model weights
training_curves.png                 Training visualization
training_history.png                Training visualization
regression_results.png              Regression evaluation visualization
```

---

## Configuration

Settings are stored in `intelguard_config.json`:

```json
{
  "auto_save_reports": true,
  "report_location": ""
}
```

The GUI also saves:

- the report output directory;
- the preferred shell (`cmd` or PowerShell).

When `report_location` is empty or does not exist, choose a destination in **Settings** before saving a report.

---

## Model and Training Assets

Training data and scripts are included for both model components:

- `synthetic_malware_suspiciousness_dataset.csv` — suspiciousness regression data;
- `generate-virus-dataset.py` — synthetic data generation;
- `virus.py` — scikit-learn training and ONNX conversion;
- `generated_dataset_100000_lines.csv` — command-generation data;
- `IntelGaurdScannerTraining.py` — transformer training;
- `IntelGuardNet.py` — model architecture.

The repository uses Git LFS for `.pth` files. Run `git lfs pull` after cloning to retrieve the command-model weights. Some example or legacy `.pth` files may be Git LFS placeholders rather than usable model artifacts.

The executable scanner expects:

```text
linear_regression.onnx
selector.pkl
scaler.pkl
```

The standalone command generator expects `final_model.pth` and must download `t5-small` from Hugging Face the first time it runs.

---

## Ethical and Legal Use

IntelGuard is intended for authorized penetration testing, educational security labs, defensive vulnerability discovery, malware analysis in an isolated environment, and systems owned or explicitly approved for testing.

Do not use Nmap, SQLMap, or the integrated console against systems without permission. The repository cannot control where or how a user chooses to run active security scans.

---

## Limitations

- Scan quality depends on Nmap availability and network visibility.
- OS fingerprinting may be incomplete or inaccurate.
- Machine-learning suspiciousness scores are screening indicators, not antivirus determinations.
- Synthetic model datasets may not represent every real-world executable.
- The DeepSeek 7B report model requires substantial memory and a separate model download.
- SQLMap behavior is delegated to the bundled third-party implementation.
- The GUI and shell console are primarily designed for Windows.

## Contributing

Contributions are welcome. Good areas for improvement include:

- cross-platform process handling;
- tests for target classification and report generation;
- safer, explicit confirmation for active scans;
- signed and versioned model artifacts;
- real-world dataset provenance and validation;
- packaging as a desktop installer.

Please open an issue before proposing substantial architectural changes.

## Team

**Team Medjays**

- Y. Mok
- O. Yu

IntelGuard earned **Silver** in the Junior Division and **Silver** for AI for Business & Finance at the CAN AI Innovation Challenge 2025.

## License

This project is distributed as a challenge implementation. SQLMap remains subject to its included upstream license in `sqlmap/LICENSE`.
