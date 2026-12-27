"""
Federated Learning Server
Run on MacBook: python3 server.py
Waits for 4 clients, aggregates weights via FedAvg
"""
import socket, pickle, struct, threading, time
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os, json

HOST = '0.0.0.0'
PORT = 9999
NUM_CLIENTS = 4
ROUNDS = 3
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DATA_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ── CNN Model ────────────────────────────────────────────────────────────────
class FedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Flatten(),
            nn.Linear(64*14*14,128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128,10)
        )
    def forward(self, x): return self.net(x)

def get_weights(model):
    return [p.data.cpu().numpy().copy() for p in model.parameters()]

def set_weights(model, weights):
    with torch.no_grad():
        for p, w in zip(model.parameters(), weights):
            p.data.copy_(torch.tensor(w))

def fedavg(weight_list, sample_counts):
    total = sum(sample_counts)
    agg   = [np.zeros_like(w) for w in weight_list[0]]
    for weights, n in zip(weight_list, sample_counts):
        for i, w in enumerate(weights):
            agg[i] += w * (n / total)
    return agg

def evaluate(model, loader):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            loss_sum += criterion(out, y).item()
            correct  += (out.argmax(1) == y).sum().item()
            total    += y.size(0)
    return correct / total, loss_sum / len(loader)

# ── Socket helpers ────────────────────────────────────────────────────────────
def send_msg(sock, data):
    msg = pickle.dumps(data)
    sock.sendall(struct.pack('>I', len(msg)) + msg)

def recv_msg(sock):
    raw = recvall(sock, 4)
    if not raw: return None
    length = struct.unpack('>I', raw)[0]
    return pickle.loads(recvall(sock, length))

def recvall(sock, n):
    data = b''
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk: return None
        data += chunk
    return data

# ── Main Server ───────────────────────────────────────────────────────────────
def main():
    print("=" * 55, flush=True)
    print("  FEDERATED LEARNING SERVER", flush=True)
    print(f"  Listening on {HOST}:{PORT}", flush=True)
    print(f"  Waiting for {NUM_CLIENTS} clients...", flush=True)
    print("=" * 55, flush=True)

    # Load test data
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_ds  = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tfm)
    test_ld  = DataLoader(test_ds, batch_size=256)

    # Init global model
    model = FedCNN()
    gw    = get_weights(model)

    # Metrics
    global_acc  = []
    global_loss = []
    client_accs = {i:[] for i in range(1, NUM_CLIENTS+1)}
    round_times = []

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind((HOST, PORT))
    server_sock.listen(NUM_CLIENTS)

    # Accept all client connections first
    clients = {}
    print(f"\nWaiting for {NUM_CLIENTS} clients to connect...", flush=True)
    while len(clients) < NUM_CLIENTS:
        conn, addr = server_sock.accept()
        cid = recv_msg(conn)  # client sends its ID
        clients[cid] = conn
        print(f"  Client {cid} connected from {addr[0]}", flush=True)

    print(f"\nAll {NUM_CLIENTS} clients connected! Starting training...\n", flush=True)

    # Federation rounds
    for rnd in range(1, ROUNDS + 1):
        t0 = time.time()
        print(f"--- Round {rnd}/{ROUNDS} ---", flush=True)

        # Send global weights to all clients
        for cid, conn in clients.items():
            send_msg(conn, {'round': rnd, 'weights': gw})

        # Receive from all clients
        all_weights = []
        all_counts  = []
        for cid, conn in clients.items():
            payload = recv_msg(conn)
            all_weights.append(payload['weights'])
            all_counts.append(payload['num_samples'])
            client_accs[cid].append(payload['acc'])
            print(f"  Client {cid}: acc={payload['acc']:.4f}  loss={payload['loss']:.4f}  samples={payload['num_samples']}", flush=True)

        # FedAvg
        gw = fedavg(all_weights, all_counts)
        set_weights(model, gw)
        ga, gl = evaluate(model, test_ld)
        global_acc.append(ga)
        global_loss.append(gl)
        t1 = time.time()
        round_times.append(t1 - t0)
        print(f"  >>> Global acc={ga:.4f}  loss={gl:.4f}  time={t1-t0:.1f}s", flush=True)

    # Signal stop
    for conn in clients.values():
        send_msg(conn, {'round': -1, 'weights': None})
        conn.close()
    server_sock.close()

    print("\n" + "=" * 55, flush=True)
    print(f"  Training complete!", flush=True)
    print(f"  Best accuracy: {max(global_acc):.4f} (Round {global_acc.index(max(global_acc))+1})", flush=True)
    print("=" * 55, flush=True)

    # Save metrics
    metrics = {
        'global_acc':  global_acc,
        'global_loss': global_loss,
        'client_accs': client_accs,
        'round_times': round_times,
        'num_clients': NUM_CLIENTS,
        'rounds':      ROUNDS
    }
    with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    # Generate plots
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set_theme(style='whitegrid')
        rx = list(range(1, ROUNDS+1))
        co = sns.color_palette('tab10', NUM_CLIENTS)

        fig, ax = plt.subplots(1,2,figsize=(12,5))
        fig.suptitle('Federated Learning - Global Model', fontweight='bold')
        ax[0].plot(rx, [a*100 for a in global_acc], marker='o', lw=2.5, color='#2196F3')
        ax[0].fill_between(rx, [a*100 for a in global_acc], alpha=0.15, color='#2196F3')
        ax[0].set(xlabel='Round', ylabel='Accuracy (%)', title='Global Accuracy', ylim=(0,100))
        ax[1].plot(rx, global_loss, marker='s', lw=2.5, color='#F44336')
        ax[1].fill_between(rx, global_loss, alpha=0.15, color='#F44336')
        ax[1].set(xlabel='Round', ylabel='Loss', title='Global Loss')
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR,'01_global_performance.png'), dpi=150)
        plt.close()
        print('  Saved: 01_global_performance.png', flush=True)

        fig, ax = plt.subplots(figsize=(11,5))
        for c in range(1, NUM_CLIENTS+1):
            if client_accs[c]:
                ax.plot(rx, [a*100 for a in client_accs[c]], marker='o', lw=2, color=co[c-1], label=f'Client {c}')
        ax.plot(rx, [a*100 for a in global_acc], marker='*', lw=3, ls='--', color='black', label='Global', zorder=5)
        ax.set(xlabel='Round', ylabel='Accuracy (%)', title='Per-Client vs Global Accuracy', ylim=(0,100))
        ax.legend(); ax.set_xticks(rx)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR,'02_client_vs_global.png'), dpi=150)
        plt.close()
        print('  Saved: 02_client_vs_global.png', flush=True)
        print(f'\n  All results in: {RESULTS_DIR}', flush=True)
    except Exception as e:
        print(f'  Plot error: {e}', flush=True)

if __name__ == '__main__':
    main()
