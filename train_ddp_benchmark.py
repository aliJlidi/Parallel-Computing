# train_ddp_benchmark.py
import argparse, os, time, csv, socket, random
import atexit
from datetime import datetime
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms, models
from tqdm.auto import tqdm

try:
    import pynvml

    pynvml.nvmlInit()
    _NVML_HANDLES = {}
    atexit.register(pynvml.nvmlShutdown)
    _NVML_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    pynvml = None
    _NVML_HANDLES = {}
    _NVML_AVAILABLE = False


def get_gpu_utilization(device):
    """Return current GPU utilization percentage for the given device when available."""
    if not torch.cuda.is_available():
        return None

    index = device.index if isinstance(device, torch.device) else device
    if index is None:
        index = torch.cuda.current_device()

    if hasattr(torch.cuda, "utilization"):
        try:
            return torch.cuda.utilization(index)
        except Exception:
            pass

    if _NVML_AVAILABLE and pynvml is not None:
        try:
            handle = _NVML_HANDLES.get(index)
            if handle is None:
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                _NVML_HANDLES[index] = handle
            return pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
        except pynvml.NVMLError:
            return None

    return None

def setup_ddp(backend="nccl"):
    dist.init_process_group(backend=backend, timeout=timedelta(seconds=1800))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_rank(), dist.get_world_size()

def is_main():
    return (not dist.is_initialized()) or (dist.get_rank() == 0)

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_dataloaders(batch_size, num_workers, world_size, rank):
    # Standard CIFAR-10
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465),
                                     (0.2470, 0.2435, 0.2616))
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    # Download only on rank 0, then synchronize
    download = rank == 0
    train_ds = datasets.CIFAR10(root="./data", train=True, transform=train_tf, download=download)
    test_ds  = datasets.CIFAR10(root="./data", train=False, transform=test_tf,  download=download)
    if dist.is_initialized():
        dist.barrier()

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if dist.is_initialized() else None
    test_sampler  = DistributedSampler(test_ds,  num_replicas=world_size, rank=rank, shuffle=False) if dist.is_initialized() else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler,
                              shuffle=(train_sampler is None), num_workers=num_workers,
                              pin_memory=True, persistent_workers=(num_workers>0))
    test_loader = DataLoader(test_ds,  batch_size=256, sampler=test_sampler, shuffle=False,
                             num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers>0))
    return train_loader, test_loader, train_sampler

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    # If distributed, reduce across ranks
    if dist.is_initialized():
        t = torch.tensor([correct, total, loss_sum], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        correct, total, loss_sum = int(t[0].item()), int(t[1].item()), float(t[2].item())
    acc = correct / total if total > 0 else 0.0
    avg_loss = loss_sum / total if total > 0 else 0.0
    return avg_loss, acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet18","resnet34","resnet50","mobilenet_v3_small"])
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--outfile", type=str, default="")
    args = parser.parse_args()

    # Performance-friendly CuDNN
    torch.backends.cudnn.benchmark = True
    set_seed(42)

    local_rank, rank, world = setup_ddp(backend="nccl")
    device = torch.device(f"cuda:{local_rank}")

    # Model
    if args.model == "resnet18":
        net = models.resnet18(num_classes=10)
    elif args.model == "resnet34":
        net = models.resnet34(num_classes=10)
    elif args.model == "resnet50":
        net = models.resnet50(num_classes=10)
    else:
        net = models.mobilenet_v3_small(num_classes=10)

    net = net.to(device)
    net = DDP(net, device_ids=[local_rank])

    # Data
    train_loader, test_loader, train_sampler = get_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers, world_size=world, rank=rank
    )

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    # CSV out
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    host = socket.gethostname()
    if args.outfile:
        out_csv = args.outfile
    else:
        out_csv = f"results_cifar10_{args.model}_nodes{world}_{stamp}.csv"

    if is_main():
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp","host","world_size","epochs","epoch","epoch_time_sec","total_time_sec",
                        "train_loss","val_loss","val_acc","batch_size","amp","model"])

    # Train
    total_start = time.time()
    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        net.train()
        start = time.time()
        running_loss = 0.0
        use_progress = is_main() and len(train_loader) > 0
        if use_progress:
            progress_bar = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{args.epochs}",
                leave=False,
                dynamic_ncols=True,
            )
            iterator = progress_bar
        else:
            progress_bar = None
            iterator = train_loader
        for x, y in iterator:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = net(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * x.size(0)

            if use_progress:
                gpu_util = get_gpu_utilization(device)
                postfix = {"loss": f"{loss.item():.4f}"}
                if gpu_util is not None:
                    postfix["gpu%"] = f"{gpu_util:3.0f}"
                progress_bar.set_postfix(postfix, refresh=False)

        if progress_bar is not None:
            progress_bar.close()

        # Reduce train loss
        if dist.is_initialized():
            t = torch.tensor([running_loss, len(train_loader.dataset)], dtype=torch.float64, device=device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            running_loss = float(t[0].item())
            train_total = int(t[1].item())
        else:
            train_total = len(train_loader.dataset)
        train_loss = running_loss / train_total

        epoch_time = time.time() - start
        val_loss, val_acc = evaluate(net, test_loader, device)

        # Log only on rank0
        if is_main():
            total_time = time.time() - total_start
            with open(out_csv, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow([datetime.now().isoformat(timespec="seconds"),
                            host, world, args.epochs, epoch+1, round(epoch_time,3),
                            round(total_time,3), round(train_loss,4), round(val_loss,4),
                            round(val_acc,4), args.batch_size, int(args.amp), args.model])

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
