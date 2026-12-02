import torch
from torch import nn
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler


def _forward_batch(model: nn.Module, batch: dict, device: torch.device) -> torch.Tensor:
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    lengths = batch["lengths"]
    if "subword_ids" in batch:
        subword_ids = batch["subword_ids"].to(device, non_blocking=True)
        return model(input_ids, lengths, subword_ids)
    return model(input_ids, lengths)


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float | None = 1.0,
    scheduler=None,
    use_amp: bool = False,
) -> float:
    model.train()
    amp_enabled = use_amp and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp_enabled)

    total_loss = 0.0
    total_samples = 0

    for batch in dataloader:
        labels = batch["labels"].to(device, non_blocking=True)
        optimizer.zero_grad()

        with autocast("cuda", enabled=amp_enabled):
            logits = _forward_batch(model, batch, device)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()

        if max_grad_norm is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None and scaler.get_scale() >= scale_before:
            scheduler.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def evaluate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> float:
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].to(device, non_blocking=True)
            with autocast("cuda", enabled=amp_enabled):
                logits = _forward_batch(model, batch, device)
                loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def predict(
    model: nn.Module,
    dataloader,
    device: torch.device,
    use_amp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            with autocast("cuda", enabled=amp_enabled):
                logits = _forward_batch(model, batch, device)
            all_labels.append(batch["labels"].cpu())
            all_probs.append(torch.sigmoid(logits.float()).cpu())

    return torch.cat(all_labels, dim=0), torch.cat(all_probs, dim=0)
