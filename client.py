"""
Federated Learning Client
Run on Windows: python client.py --server 192.168.1.12 --id 1
"""
import socket, pickle, struct, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import os

DATA_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

NUM_CLIENTS  = 4
BATCH_SIZE   = 64
LR           = 0.01
LOCAL_EPOCHS = 1
DP_NOISE     = 0.001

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

def add_dp_noise(weights, std=DP_NOISE):
    return [w + np.random.normal(0, std, w.shape).astype(w.dtype) for w in weights]

def non_iid_split(dataset, num_clients, shards_per_client=2):
    labels     = np.array(dataset.targets, dtype=np.int64)
    sorted_idx = np.argsort(labels)
    num_shards = num_clients * shards_per_client
    shard_size = len(sorted_idx) // num_shards
    shards     = [sorted_idx[i*shard_size:(i+1)*shard_size] for i in range(num_shards)]
    np.random.shuffle(shards)
    return [np.concatenate(shards[c*shards_per_client:(c+1)*shards_per_client]).tolist()
            for c in range(num_clients)]

def train(model, loader):
    model.train()
    opt  = optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    crit = nn.CrossEntropyLoss()
    loss_sum = 0
    for _ in range(LOCAL_EPOCHS):
        for x, y in loader:
            opt.zero_grad()
            l = crit(model(x), y)
            l.backward(); opt.step()
            loss_sum += l.item()
    return loss_sum / (LOCAL_EPOCHS * len(loader))

def evaluate(model, loader):
    model.eval(); c = t = 0; ls = 0
    crit = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            o  = model(x); ls += crit(o, y).item()
            c += (o.argmax(1)==y).sum().item(); t += y.size(0)
    return c/t, ls/len(loader)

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

# ── Main Client ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server', default='192.168.1.12', help='Server IP')
    parser.add_argument('--id',     type=int, required=True, help='Client ID (1-4)')
    parser.add_argument('--port',   type=int, default=9999)
    args = parser.parse_args()

    print(f"[Client {args.id}] Starting — Server: {args.server}:{args.port}", flush=True)

    # Load data
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tfm)
    splits   = non_iid_split(train_ds, NUM_CLIENTS)
    my_idx   = splits[args.id - 1]
    loader   = DataLoader(Subset(train_ds, my_idx), batch_size=BATCH_SIZE, shuffle=True)
    model    = FedCNN()

    print(f"[Client {args.id}] Data loaded — {len(my_idx)} samples (Non-IID)", flush=True)

    # Connect to server
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args.server, args.port))
    send_msg(sock, args.id)  # send client ID
    print(f"[Client {args.id}] Connected to server!", flush=True)

    # Training loop
    while True:
        payload = recv_msg(sock)
        if payload is None or payload['round'] == -1:
            print(f"[Client {args.id}] Training complete — bye!", flush=True)
            break

        rnd = payload['round']
        gw  = payload['weights']
        set_weights(model, gw)

        # Local train
        loss = train(model, loader)

        # DP noise
        noisy_w = add_dp_noise(get_weights(model))

        # Evaluate
        acc, _ = evaluate(model, loader)

        # Send back
        send_msg(sock, {
            'weights':     noisy_w,
            'num_samples': len(my_idx),
            'acc':         acc,
            'loss':        loss
        })
        print(f"[Client {args.id}] Round {rnd} done — acc={acc:.4f}  loss={loss:.4f}", flush=True)

    sock.close()

if __name__ == '__main__':
    main()
