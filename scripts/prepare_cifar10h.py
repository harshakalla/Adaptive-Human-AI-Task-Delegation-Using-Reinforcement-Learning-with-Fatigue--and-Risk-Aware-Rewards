"""Build data/cifar10h_features.npz for DelegationEnv(mode='cifar10h').

Trains a small ResNet-18 on CIFAR-10, temperature-scales its softmax (Guo et al. 2017) and joins it with
per-image human accuracy from CIFAR-10H (Peterson et al. 2019). Requires network access + torchvision.
Output arrays: conf (calibrated max-softmax on test images), human_acc (fraction of annotators correct), cls.
NOT executed in the original build environment.
"""
import os, urllib.request, numpy as np, torch, torch.nn as nn, torchvision, torchvision.transforms as T

os.makedirs("data", exist_ok=True)
URL = "https://github.com/jcpeterson/cifar-10h/raw/master/data/cifar10h-counts.npy"
counts_path = "data/cifar10h-counts.npy"
if not os.path.exists(counts_path): urllib.request.urlretrieve(URL, counts_path)
counts = np.load(counts_path)                                   # (10000, 10) annotator votes on the CIFAR-10 test set
dev = "cuda" if torch.cuda.is_available() else "cpu"
tf = T.Compose([T.ToTensor(), T.Normalize((0.49, 0.48, 0.45), (0.25, 0.24, 0.26))])
train = torchvision.datasets.CIFAR10("data", True, tf, download=True); test = torchvision.datasets.CIFAR10("data", False, tf, download=True)
net = torchvision.models.resnet18(num_classes=10).to(dev)
opt = torch.optim.SGD(net.parameters(), 0.05, momentum=0.9, weight_decay=5e-4)
dl = torch.utils.data.DataLoader(train, 256, shuffle=True)
for ep in range(10):
    net.train()
    for x, y in dl:
        opt.zero_grad(); nn.functional.cross_entropy(net(x.to(dev)), y.to(dev)).backward(); opt.step()
net.eval(); logits, ys = [], []
with torch.no_grad():
    for x, y in torch.utils.data.DataLoader(test, 500): logits.append(net(x.to(dev)).cpu()); ys.append(y)
L, y = torch.cat(logits), torch.cat(ys)
Tt = torch.ones(1, requires_grad=True); o = torch.optim.LBFGS([Tt], lr=0.1, max_iter=50)
def closure(): o.zero_grad(); l = nn.functional.cross_entropy(L / Tt, y); l.backward(); return l
o.step(closure)
conf = torch.softmax(L / Tt.detach(), 1).max(1).values.numpy()
human_acc = counts[np.arange(10000), y.numpy()] / counts.sum(1)
np.savez("data/cifar10h_features.npz", conf=conf, human_acc=human_acc, cls=y.numpy())
print("saved data/cifar10h_features.npz; temperature =", float(Tt))
