"""Time training updates of the U-Net, to rescale the Compute table in the plan.

This measures speed only. The data is random and the loss is a plain squared
error against a random target, not the EDM loss; one update costs the same
either way, because the time goes into the U-Net's forward and backward pass.

    python -m wm.tools.time_updates                      # 15 input channels: noisy frame + 4 past frames
    python -m wm.tools.time_updates --in-channels 3      # the single-frame input of session 2
"""

import argparse
import time

import torch
import torch.nn.functional as F

from wm.unet import UNet


def time_updates(device: str, in_channels: int, batch_size: int, updates: int, amp: bool) -> float:
    """Seconds for `updates` optimizer steps, after 10 warm-up steps that are not counted."""
    torch.manual_seed(0)
    unet = UNet(in_channels, 3, 64, 256).to(device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device, enabled=amp)

    x = torch.randn(batch_size, in_channels, 64, 64, device=device)
    c_noise = torch.randn(batch_size, device=device)
    actions = torch.randint(0, 4, (batch_size, 4), device=device)
    target = torch.randn(batch_size, 3, 64, 64, device=device)

    def one_update() -> None:
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            loss = F.mse_loss(unet(x, c_noise, actions), target)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    def wait_for_gpu() -> None:
        # GPU calls return before the work is done; without this the clock stops early.
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(10):
        one_update()
    wait_for_gpu()
    start = time.perf_counter()
    for _ in range(updates):
        one_update()
    wait_for_gpu()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in-channels", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--updates", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    weights = sum(p.numel() for p in UNet(args.in_channels, 3, 64, 256).parameters())
    print(f"{name}, batch {args.batch_size}, {args.in_channels} input channels, {weights:,} weights")

    for amp in (False, True):
        if amp and device != "cuda":
            continue
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        seconds = time_updates(device, args.in_channels, args.batch_size, args.updates, amp)
        per_update = seconds / args.updates
        memory = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:,.0f} MiB" if device == "cuda" else ""
        print(f"\n{'mixed precision' if amp else 'full precision'}: "
              f"{seconds:.1f} s for {args.updates} updates ({per_update * 1000:.0f} ms each){memory}")
        for total in (10_000, 50_000, 100_000):
            print(f"  {total:>7,} updates: {total * per_update / 60:5.0f} min")


if __name__ == "__main__":
    main()
