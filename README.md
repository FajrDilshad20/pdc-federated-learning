# Federated Learning via MPI

**PDC Lab Project** — Distributed CNN training on MNIST using MPI

## Stack
- Python 3.12
- mpi4py + Microsoft MPI
- PyTorch (CPU)
- MNIST dataset (auto-downloads)

## Setup — Har machine pe yeh karo

### Step 1: Microsoft MPI install karo
Download from: https://github.com/microsoft/Microsoft-MPI/releases/latest
- `msmpisetup.exe` (Runtime)
- `msmpisdk.msi` (SDK)
Dono install karo.

### Step 2: Python packages install karo
```
pip install mpi4py torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib numpy seaborn
```

### Step 3: Run karo (single machine)
```
mpiexec -n 5 python federated_learning.py
```

### Step 4: Results dekho
```
results/dashboard.html   <- browser mein open karo
```

## Project Structure
```
pdc lab/
├── federated_learning.py   <- Main MPI code
├── run_mpi.bat             <- Windows one-click run
├── results/
│   ├── dashboard.html      <- Results dashboard
│   ├── 01_global.png
│   ├── 02_clients.png
│   ├── 03_heatmap.png
│   ├── 04_comm.png
│   ├── 05_times.png
│   └── 06_dist.png
└── data/                   <- Auto-downloaded MNIST
```

## Architecture
- **Rank 0** = Server (FedAvg aggregation)
- **Rank 1-4** = Clients (local CNN training)
- **Algorithm** = Weighted FedAvg + Differential Privacy
- **Data** = Non-IID MNIST split
