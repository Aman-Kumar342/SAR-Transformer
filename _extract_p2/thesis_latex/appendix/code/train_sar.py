"""
ST-SARFormer Training Pipeline on SpaceNet6 SAR Data
Run: python train_sar.py
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import segmentation_models_pytorch as smp
from src.data.dataset import get_dataloaders
from src.data.preprocessing import SARGPUPreprocessor
from src.data.task_targets import derive_task_target
from src.models.student_model import SARStudentModel
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger("train_sar")

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "data/sar_chips"
EPOCHS_TEACHER = 20
EPOCHS_STUDENT = 40
BATCH_SIZE = 8
LR = 3e-4

def train_teachers():
    device = torch.device(DEVICE)
    logger.info(f"Device: {device}")

    preprocessor = SARGPUPreprocessor('sar_norm_params.pt').to(device)
    ce_weights = torch.tensor([0.3, 0.7]).to(device)
    criterion = nn.CrossEntropyLoss(weight=ce_weights)

    train_loader, val_loader = get_dataloaders(DATA_DIR, batch_size=BATCH_SIZE, return_sequence=False, num_workers=0)
    logger.info(f"Train: {len(train_loader)} batches, Val: {len(val_loader) if val_loader else 0} batches")

    if len(train_loader) == 0:
        logger.error("No training data found")
        return

    os.makedirs('checkpoints', exist_ok=True)

    for task in ['construction', 'demolition', 'vegetation', 'roads']:
        logger.info(f"\n{'='*50}")
        logger.info(f"Training Teacher: {task}")
        logger.info(f"{'='*50}")

        model = smp.Unet(encoder_name="resnet18", encoder_weights="imagenet", in_channels=1, classes=2)
        model.to(device)

        optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_TEACHER)
        best_loss = float('inf')

        for epoch in range(EPOCHS_TEACHER):
            model.train()
            running = 0.0
            for images, masks in train_loader:
                if images.ndim == 3:
                    images = images.unsqueeze(1)
                images, masks = images.to(device), masks.to(device)
                with torch.no_grad():
                    images = torch.clamp(preprocessor(images), -10, 10)
                    task_masks = derive_task_target(images, masks, task)
                optimizer.zero_grad()
                out = model(images)
                loss = criterion(out, task_masks)
                loss.backward()
                optimizer.step()
                running += loss.item()

            scheduler.step()
            epoch_loss = running / len(train_loader)

            if epoch % 5 == 0 or epoch == EPOCHS_TEACHER - 1:
                logger.info(f"  Epoch {epoch+1}/{EPOCHS_TEACHER} | Loss: {epoch_loss:.4f}")

            if epoch_loss < best_loss:
                best_loss = epoch_loss
                torch.save(model.state_dict(), f'checkpoints/teacher_{task}_weights.pth')

        logger.info(f"  {task} best loss: {best_loss:.4f}")


def train_student():
    device = torch.device(DEVICE)
    preprocessor = SARGPUPreprocessor('sar_norm_params.pt').to(device)
    ce_weights = torch.tensor([0.2, 0.8]).to(device)
    criterion = nn.CrossEntropyLoss(weight=ce_weights)

    train_loader, val_loader = get_dataloaders(DATA_DIR, batch_size=4, return_sequence=True, num_frames=3, num_workers=0)

    if len(train_loader) == 0:
        logger.error("No training data found")
        return

    # Load trained teachers
    teachers = []
    for task in ['construction', 'demolition', 'vegetation', 'roads']:
        m = smp.Unet(encoder_name="resnet18", in_channels=1, classes=2).to(device)
        m.load_state_dict(torch.load(f'checkpoints/teacher_{task}_weights.pth', map_location=device, weights_only=True))
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        teachers.append(m)

    student = SARStudentModel(in_channels=1, num_classes=2, num_teachers=4).to(device)
    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_STUDENT)

    best_f1 = 0
    for epoch in range(EPOCHS_STUDENT):
        student.train()
        running = 0.0

        for seqs, masks in train_loader:
            if seqs.ndim == 4:
                seqs = seqs.unsqueeze(2)
            seqs, masks = seqs.to(device), masks.to(device)
            B, T, C, H, W = seqs.size()

            with torch.no_grad():
                flat = torch.clamp(preprocessor(seqs.view(B*T, C, H, W)), -10, 10)
                seqs = flat.view(B, T, C, H, W)

            optimizer.zero_grad()
            logits, attn = student(seqs)
            if torch.isnan(attn).any():
                continue

            with torch.no_grad():
                stacked = torch.stack([t(seqs[:, -1]) for t in teachers], dim=1)
                blended = (stacked * attn.view(B, 4, 1, 1, 1)).sum(dim=1)

            ce = criterion(logits, masks)
            soft_s = F.log_softmax(logits / 4.0, dim=1)
            soft_t = F.softmax(blended / 4.0, dim=1)
            kl = nn.KLDivLoss(reduction='batchmean')(soft_s, soft_t) * 16.0
            loss = 0.7 * ce + 0.3 * kl

            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            optimizer.step()
            running += loss.item()

        scheduler.step()

        # Validate every 5 epochs
        if epoch % 5 == 0 or epoch == EPOCHS_STUDENT - 1:
            student.eval()
            tp = fp = fn = 0
            with torch.no_grad():
                if val_loader:
                    for seqs, masks in val_loader:
                        if seqs.ndim == 4:
                            seqs = seqs.unsqueeze(2)
                        seqs = seqs.to(device)
                        B, T, C, H, W = seqs.size()
                        flat = torch.clamp(preprocessor(seqs.view(B*T, C, H, W)), -10, 10)
                        logits, _ = student(flat.view(B, T, C, H, W))
                        preds = logits.argmax(dim=1)
                        p, l = preds.view(-1), masks.view(-1)
                        tp += ((p == 1) & (l == 1)).sum().item()
                        fp += ((p == 1) & (l == 0)).sum().item()
                        fn += ((p == 0) & (l == 1)).sum().item()

            eps = 1e-6
            prec = tp / (tp + fp + eps)
            rec = tp / (tp + fn + eps)
            f1 = 2 * prec * rec / (prec + rec + eps)

            logger.info(f"  Epoch {epoch+1}/{EPOCHS_STUDENT} | Loss: {running/len(train_loader):.2f} | F1: {f1*100:.1f}%")

            if f1 > best_f1:
                best_f1 = f1
                torch.save(student.state_dict(), 'checkpoints/student_model_distilled.pth')
                logger.info(f"    Saved best (F1={f1*100:.1f}%)")

            student.train()

    logger.info(f"\nBest Student F1: {best_f1*100:.1f}%")


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("ST-SARFormer Training Pipeline")
    logger.info("Dataset: SpaceNet6 SAR-Intensity (Capella X-band, Rotterdam)")
    logger.info("=" * 60)

    logger.info("\n[Phase 1] Training 4 Teacher Models...")
    train_teachers()

    logger.info("\n[Phase 2] Knowledge Distillation -> Student Model...")
    train_student()

    logger.info("\nTraining complete. Run `streamlit run app.py` to test.")
