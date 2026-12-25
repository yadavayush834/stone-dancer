"""Train the four-arm pose reader on computer-made pictures.

    .venv\\Scripts\\python train_reader.py --data output/pictures --out output/reader

Run the same command again to continue after an interruption. The version kept
is chosen on computer-made pictures only; the real bronzes are never used here.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from reader.data import JOINTS, disguise, move, pack, to_tensor
from reader.model import PoseReader, loss_function, read

TORSO, PELVIS = JOINTS.index("torso"), JOINTS.index("pelvis")


def check(model, images, joints, index, device, batch):
    """Share of joints within 20% of the neck-to-pelvis distance, the same rule as for the bronzes."""
    model.eval()
    right = []
    for i in range(0, len(index), batch):
        part = index[i:i + batch]
        places = read(model, to_tensor(images[part], device))[0].cpu().numpy()
        true = joints[part]
        limit = .2 * np.linalg.norm(true[:, TORSO, :2] - true[:, PELVIS, :2], axis=1)
        right.append(np.linalg.norm(places - true[..., :2], axis=2) <= limit[:, None])
    right, visible = np.concatenate(right), joints[index][..., 2] > 0
    return float(right[visible].mean()), float(right[~visible].mean()) if (~visible).any() else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("output/pictures"))
    parser.add_argument("--out", type=Path, default=Path("output/reader"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--gpu-memory", type=float, default=3.0, help="most GPU memory to use, in GB")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1, args.gpu_memory * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    torch.manual_seed(0)
    images, joints = pack(args.data)
    held = max(8, len(images) // 10)
    training, unseen = np.arange(len(images) - held), np.arange(len(images) - held, len(images))
    steps = len(training) // args.batch
    if not steps:
        raise SystemExit(f"{len(training)} training pictures are fewer than one batch of {args.batch}")
    total = steps * args.epochs
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "latest.pt"
    settings = {"pictures": len(images), "epochs": args.epochs, "batch": args.batch, "rate": args.rate}
    saved = torch.load(latest, map_location=device, weights_only=True) if latest.exists() else None
    if saved and saved["settings"] != settings:
        raise SystemExit(f"{args.out} holds a run with other settings {saved['settings']}; choose another --out")
    model = PoseReader(pretrained=not args.no_pretrained and not saved).to(device)
    ready = [p for part in (model.stem, model.stages) for p in part.parameters()]
    new = [p for part in (model.side, model.merge, model.maps, model.seen) for p in part.parameters()]
    # The layers that already know photos are changed more gently.
    optimiser = torch.optim.AdamW([{"params": ready, "lr": args.rate * .3}, {"params": new, "lr": args.rate}],
                                  weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min(1, (s + 1) / 200) * (.01 + .99 * (1 + math.cos(math.pi * min(1, s / total))) / 2))
    first, best = 0, -1.0
    if saved:
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        schedule.load_state_dict(saved["schedule"])
        first, best = saved["epoch"], saved["best"]
        print(f"continuing after pass {first}", flush=True)
    print(f"{len(training)} training pictures, {held} held back, {device}", flush=True)
    for epoch in range(first, args.epochs):
        started, losses = time.time(), []
        order = np.random.default_rng([epoch, 11]).permutation(training)
        model.train()
        for step in range(steps):
            part = np.sort(order[step * args.batch:(step + 1) * args.batch])
            x, y = move(to_tensor(images[part], device), torch.from_numpy(joints[part]).to(device))
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                maps, seen = model(disguise(x))
            loss = loss_function(maps, seen, y)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimiser.step()
            schedule.step()
            losses.append(loss.detach())
        seen_right, hidden_right = check(model, images, joints, unseen, device, args.batch)
        if seen_right > best:
            best = seen_right
            torch.save(model.state_dict(), args.out / "best.pt")
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(),
                    "epoch": epoch + 1, "best": best, "settings": settings}, args.out / "latest.tmp")
        (args.out / "latest.tmp").replace(latest)
        print(f"pass {epoch + 1}/{args.epochs}  loss {torch.stack(losses).mean():.3f}  unseen pictures: visible joints "
              f"{seen_right:.1%} right, hidden {hidden_right:.1%}  {time.time() - started:.0f}s", flush=True)
    (args.out / "result.json").write_text(json.dumps(settings | {"best visible joints right": best}, indent=1))
    print(f"READER OK: best {best:.1%} of visible joints on unseen computer-made pictures")


if __name__ == "__main__":
    main()
