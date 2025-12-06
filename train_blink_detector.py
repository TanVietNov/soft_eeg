# train_blink_detector.py
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Simple synthetic dataset: windows of length W with/without blink
class BlinkDataset(Dataset):
    def __init__(self, n_samples=2000, fs=400, win_s=1.0, blink_prob=0.5, seed=0):
        np.random.seed(seed)
        self.fs = fs
        self.win = int(win_s * fs)
        X = []
        y = []
        for i in range(n_samples):
            baseline = 5e-6 * np.random.randn(self.win)
            if np.random.rand() < blink_prob:
                center = np.random.randint(self.win // 4, 3 * self.win // 4)
                width = int(0.06 * fs)
                window = np.arange(-width, width)
                gauss = np.exp(-0.5 * (window / (0.02 * fs))**2)
                blink = 80e-6 * gauss
                i0 = max(0, center - width)
                i1 = min(self.win, center + width)
                p0 = i0 - (center - width)
                p1 = p0 + (i1 - i0)
                baseline[i0:i1] += blink[p0:p1]
                X.append(baseline.astype(np.float32))
                y.append(1)
            else:
                X.append(baseline.astype(np.float32))
                y.append(0)
        self.X = np.stack(X)
        self.y = np.array(y).astype(np.int64)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx][None, :], self.y[idx]

class SimpleCNN(nn.Module):
    def __init__(self, fs=400, win_s=1.0):
        super().__init__()
        win = int(win_s * fs)
        down = 16  # pooling total downsample factor
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Flatten(),
            nn.Linear(32 * (win // down), 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
    def forward(self, x):
        return self.net(x)

def train(args):
    ds = BlinkDataset(n_samples=args.n_samples, fs=args.fs, win_s=args.win_s)
    nval = int(0.1 * len(ds))
    train_ds = torch.utils.data.Subset(ds, list(range(len(ds)-nval)))
    val_ds = torch.utils.data.Subset(ds, list(range(len(ds)-nval, len(ds))))
    tr = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    va = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN(fs=args.fs, win_s=args.win_s).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(args.epochs):
        model.train()
        total = 0; correct = 0; loss_sum = 0.0
        for xb, yb in tr:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += float(loss.item())
            preds = logits.argmax(axis=1)
            total += yb.size(0)
            correct += (preds == yb).sum().item()
        acc = correct/total
        model.eval()
        vtotal=0; vcorrect=0
        with torch.no_grad():
            for xb, yb in va:
                xb = xb.to(device); yb = yb.to(device)
                logits = model(xb)
                preds = logits.argmax(axis=1)
                vtotal += yb.size(0); vcorrect += (preds==yb).sum().item()
        vacc = vcorrect / vtotal
        print(f'Epoch {epoch+1}/{args.epochs} loss={loss_sum/len(tr):.4f} tr_acc={acc:.3f} val_acc={vacc:.3f}')

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({'model_state': model.state_dict(), 'fs': args.fs, 'win_s': args.win_s},
               os.path.join(args.out_dir, 'blink_cnn.pth'))
    print('Saved model to', args.out_dir)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--n_samples', type=int, default=4000)
    p.add_argument('--fs', type=int, default=400)
    p.add_argument('--win_s', type=float, default=1.0)
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--out_dir', type=str, default='blink_model')
    args = p.parse_args()
    train(args)