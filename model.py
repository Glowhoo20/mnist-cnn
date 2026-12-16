import base64
import io
import json
import os
import random
import time
from typing import Dict, Generator, List, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "mnist_cnn.pth")
HISTORY_PATH = os.path.join(BASE_DIR, "training_history.json")
MLP_COMPARE_PATH = os.path.join(BASE_DIR, "mlp_comparison.json")
EVAL_CACHE_PATH = os.path.join(BASE_DIR, "eval_cache.json")
OVERFIT_DEMO_PATH = os.path.join(BASE_DIR, "overfit_history.json")

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class MNIST_CNN(nn.Module):
    """MNIST el yazısı rakamları için Evrişimli Sinir Ağı (CNN)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

    def forward_with_features(self, x: torch.Tensor):
        f1 = self.pool(F.relu(self.conv1(x)))   # (B, 32, 14, 14)
        f2 = self.pool(F.relu(self.conv2(f1)))  # (B, 64, 7, 7)
        flat = torch.flatten(f2, 1)
        logits = self.fc2(F.relu(self.fc1(flat)))
        return logits, f1, f2


class SimpleMLP(nn.Module):
    """Karşılaştırma için klasik Çok Katmanlı Algılayıcı (MLP / YSA)."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class OverfitCNN(nn.Module):
    """Overfitting etkisini göstermek için Dropout'suz, sadece deney amaçlı CNN (aktif modeli etkilemez)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class MNISTManager:
    """MNIST veri seti, model eğitimi, değerlendirme ve görselleştirme yöneticisi."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MNIST_CNN().to(self.device)
        self.is_trained = False
        self.history: List[Dict] = []
        self._train_dataset = None
        self._test_dataset = None
        self._eval_cache: Optional[Dict] = None
        self._mlp_cache: Optional[Dict] = None
        self._overfit_cache: Optional[Dict] = None
        self._last_drawn_28x28: Optional[np.ndarray] = None
        self._load_saved_state()

    def _load_saved_state(self):
        if os.path.exists(MODEL_PATH):
            try:
                state = torch.load(MODEL_PATH, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state)
                self.model.eval()
                self.is_trained = True
            except Exception:
                self.is_trained = False
        if os.path.exists(HISTORY_PATH):
            try:
                with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                    self.history = json.load(f)
            except Exception:
                self.history = []
        if os.path.exists(MLP_COMPARE_PATH):
            try:
                with open(MLP_COMPARE_PATH, "r", encoding="utf-8") as f:
                    self._mlp_cache = json.load(f)
            except Exception:
                self._mlp_cache = None
        if os.path.exists(EVAL_CACHE_PATH) and self.is_trained:
            try:
                with open(EVAL_CACHE_PATH, "r", encoding="utf-8") as f:
                    self._eval_cache = json.load(f)
            except Exception:
                self._eval_cache = None
        if os.path.exists(OVERFIT_DEMO_PATH):
            try:
                with open(OVERFIT_DEMO_PATH, "r", encoding="utf-8") as f:
                    self._overfit_cache = json.load(f)
            except Exception:
                self._overfit_cache = None

    def ensure_datasets(self):
        if self._train_dataset is None or self._test_dataset is None:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
            ])
            os.makedirs(DATA_DIR, exist_ok=True)
            self._train_dataset = datasets.MNIST(
                root=DATA_DIR, train=True, download=True, transform=transform
            )
            self._test_dataset = datasets.MNIST(
                root=DATA_DIR, train=False, download=True, transform=transform
            )

    def get_class_distribution(self) -> List[Dict]:
        self.ensure_datasets()
        targets = self._train_dataset.targets.numpy()
        counts = np.bincount(targets, minlength=10)
        total = int(counts.sum())
        return [
            {
                "digit": d,
                "count": int(counts[d]),
                "percent": round(float(counts[d]) / total * 100.0, 2),
            }
            for d in range(10)
        ]

    def get_random_samples(self, count: int = 12) -> List[Dict]:
        self.ensure_datasets()
        count = max(1, min(count, 24))
        total = len(self._train_dataset)
        indices = random.sample(range(total), count)
        samples = []
        for idx in indices:
            img_tensor = self._train_dataset.data[idx]
            label = int(self._train_dataset.targets[idx].item())
            arr = img_tensor.numpy().astype(np.uint8)
            pil_img = Image.fromarray(arr, mode="L")
            samples.append({
                "index": idx,
                "label": label,
                "image": pil_to_base64(pil_img),
                "pixels": arr.tolist(),
            })
        return samples

    def train_stream(
        self, epochs: int = 5, lr: float = 0.001, batch_size: int = 64
    ) -> Generator[Dict, None, None]:
        self.ensure_datasets()
        epochs = max(1, min(epochs, 15))
        batch_size = max(16, min(batch_size, 256))

        self.model = MNIST_CNN().to(self.device)
        self._eval_cache = None
        if os.path.exists(EVAL_CACHE_PATH):
            try:
                os.remove(EVAL_CACHE_PATH)
            except OSError:
                pass
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        train_loader = DataLoader(self._train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(self._test_dataset, batch_size=256, shuffle=False)

        self.history = []
        yield {
            "type": "start",
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "device": str(self.device),
            "total_batches": len(train_loader),
        }

        total_batches = len(train_loader)
        report_every = max(1, total_batches // 12)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for batch_idx, (data, target) in enumerate(train_loader, start=1):
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * data.size(0)
                preds = output.argmax(dim=1)
                correct += (preds == target).sum().item()
                total += data.size(0)

                if batch_idx % report_every == 0 or batch_idx == total_batches:
                    yield {
                        "type": "batch",
                        "epoch": epoch,
                        "epochs": epochs,
                        "batch": batch_idx,
                        "total_batches": total_batches,
                        "progress": round(batch_idx / total_batches * 100, 1),
                        "train_loss": round(running_loss / total, 4),
                        "train_acc": round(correct / total * 100, 2),
                    }

            train_loss = running_loss / total
            train_acc = correct / total * 100.0

            self.model.eval()
            test_loss = 0.0
            test_correct = 0
            test_total = 0
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = self.model(data)
                    test_loss += criterion(output, target).item() * data.size(0)
                    preds = output.argmax(dim=1)
                    test_correct += (preds == target).sum().item()
                    test_total += data.size(0)

            test_loss /= test_total
            test_acc = test_correct / test_total * 100.0
            elapsed = round(time.time() - t0, 2)

            epoch_record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 2),
                "test_loss": round(test_loss, 4),
                "test_acc": round(test_acc, 2),
                "duration": elapsed,
            }
            self.history.append(epoch_record)

            yield {"type": "epoch_end", **epoch_record}

        torch.save(self.model.state_dict(), MODEL_PATH)
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
        self.is_trained = True

        yield {
            "type": "done",
            "history": self.history,
            "best_test_acc": max(h["test_acc"] for h in self.history),
        }

    def compare_with_mlp(self, force: bool = False) -> Dict:
        """Aynı veri setinde hızlı bir MLP eğitip mevcut CNN ile kıyaslar."""
        self.ensure_datasets()
        cnn_params = sum(p.numel() for p in self.model.parameters())
        cnn_acc = (
            max(h["test_acc"] for h in self.history)
            if self.history
            else None
        )
        cnn_loss = self.history[-1]["test_loss"] if self.history else None

        if self._mlp_cache and not force:
            result = dict(self._mlp_cache)
            result["cnn"]["params"] = cnn_params
            result["cnn"]["test_acc"] = cnn_acc
            result["cnn"]["test_loss"] = cnn_loss
            result["cnn"]["epochs"] = len(self.history)
            return result

        mlp = SimpleMLP().to(self.device)
        mlp_params = sum(p.numel() for p in mlp.parameters())
        optimizer = torch.optim.Adam(mlp.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        train_loader = DataLoader(self._train_dataset, batch_size=128, shuffle=True)
        test_loader = DataLoader(self._test_dataset, batch_size=256, shuffle=False)

        t0 = time.time()
        mlp_epochs = 2
        for _ in range(mlp_epochs):
            mlp.train()
            for data, target in train_loader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                loss = criterion(mlp(data), target)
                loss.backward()
                optimizer.step()

        mlp.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                out = mlp(data)
                test_loss += criterion(out, target).item() * data.size(0)
                correct += (out.argmax(dim=1) == target).sum().item()
                total += data.size(0)

        mlp_acc = round(correct / total * 100.0, 2)
        mlp_loss = round(test_loss / total, 4)
        mlp_duration = round(time.time() - t0, 2)

        comparison = {
            "mlp": {
                "name": "Klasik YSA (MLP)",
                "architecture": "784 → 128 → 64 → 10",
                "params": mlp_params,
                "epochs": mlp_epochs,
                "test_acc": mlp_acc,
                "test_loss": mlp_loss,
                "duration": mlp_duration,
                "spatial_awareness": "Yok (Görüntüyü düz vektöre çevirir)",
            },
            "cnn": {
                "name": "Evrişimli Sinir Ağı (CNN)",
                "architecture": "Conv32 → Pool → Conv64 → Pool → FC128 → 10",
                "params": cnn_params,
                "epochs": len(self.history),
                "test_acc": cnn_acc,
                "test_loss": cnn_loss,
                "spatial_awareness": "Yüksek (Kenar, kıvrım ve konum ilişkilerini korur)",
            },
        }
        self._mlp_cache = comparison
        with open(MLP_COMPARE_PATH, "w", encoding="utf-8") as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)
        return comparison

    def get_overfit_demo(self, force: bool = False, epochs: int = 50, train_subset: int = 2000) -> Dict:
        """
        50 Epoch aşırı öğrenme (overfitting) deneyini izole bir modelde çalıştırır.
        Aktif self.model veya mnist_cnn.pth dosyasına KESİNLİKLE dokunmaz.
        """
        if self._overfit_cache is not None and not force:
            return self._overfit_cache

        self.ensure_datasets()
        from torch.utils.data import Subset

        rng = np.random.default_rng(42)
        subset_indices = rng.choice(len(self._train_dataset), size=train_subset, replace=False).tolist()
        sub_train = Subset(self._train_dataset, subset_indices)
        train_loader = DataLoader(sub_train, batch_size=64, shuffle=True)
        test_loader = DataLoader(self._test_dataset, batch_size=512, shuffle=False)

        torch.manual_seed(42)
        demo_model = OverfitCNN().to(self.device)
        optimizer = torch.optim.Adam(demo_model.parameters(), lr=0.002)
        criterion = nn.CrossEntropyLoss()

        history = []
        t_start = time.time()
        for epoch in range(1, epochs + 1):
            demo_model.train()
            tr_loss = 0.0
            tr_correct = 0
            tr_total = 0
            for data, target in train_loader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                out = demo_model(data)
                loss = criterion(out, target)
                loss.backward()
                optimizer.step()
                tr_loss += loss.item() * data.size(0)
                tr_correct += (out.argmax(dim=1) == target).sum().item()
                tr_total += data.size(0)

            demo_model.eval()
            te_loss = 0.0
            te_correct = 0
            te_total = 0
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    out = demo_model(data)
                    te_loss += criterion(out, target).item() * data.size(0)
                    te_correct += (out.argmax(dim=1) == target).sum().item()
                    te_total += data.size(0)

            history.append({
                "epoch": epoch,
                "train_loss": round(tr_loss / tr_total, 4),
                "train_acc": round(tr_correct / tr_total * 100.0, 2),
                "test_loss": round(te_loss / te_total, 4),
                "test_acc": round(te_correct / te_total * 100.0, 2),
            })

        best_loss_rec = min(history, key=lambda h: h["test_loss"])
        best_acc_rec = max(history, key=lambda h: h["test_acc"])
        final_rec = history[-1]

        result = {
            "epochs": epochs,
            "train_samples": train_subset,
            "test_samples": len(self._test_dataset),
            "duration": round(time.time() - t_start, 2),
            "best_loss_epoch": best_loss_rec["epoch"],
            "best_test_loss": best_loss_rec["test_loss"],
            "best_acc_epoch": best_acc_rec["epoch"],
            "best_test_acc": best_acc_rec["test_acc"],
            "final_train_acc": final_rec["train_acc"],
            "final_test_acc": final_rec["test_acc"],
            "final_test_loss": final_rec["test_loss"],
            "history": history,
        }
        self._overfit_cache = result
        with open(OVERFIT_DEMO_PATH, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        return result

    def evaluate_model(self) -> Dict:
        """10.000 test görüntüsü üzerinde Confusion Matrix, F1 ve hatalı tahminleri hesaplar."""
        if not self.is_trained:
            raise RuntimeError("Model henüz eğitilmedi. Önce 2. adımda modeli eğitin.")

        if self._eval_cache is not None:
            return self._eval_cache

        self.ensure_datasets()
        test_loader = DataLoader(self._test_dataset, batch_size=256, shuffle=False)

        cm = np.zeros((10, 10), dtype=np.int64)
        misclassified = []
        offset = 0

        self.model.eval()
        with torch.no_grad():
            for data, target in test_loader:
                batch_n = data.size(0)
                data_dev = data.to(self.device)
                logits = self.model(data_dev)
                probs = F.softmax(logits, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                trues = target.numpy()

                for i in range(batch_n):
                    t_lbl = int(trues[i])
                    p_lbl = int(preds[i])
                    cm[t_lbl, p_lbl] += 1
                    if t_lbl != p_lbl and len(misclassified) < 12:
                        idx = offset + i
                        raw_arr = self._test_dataset.data[idx].numpy().astype(np.uint8)
                        misclassified.append({
                            "index": idx,
                            "true_label": t_lbl,
                            "pred_label": p_lbl,
                            "confidence": round(float(probs[i, p_lbl] * 100.0), 2),
                            "image": pil_to_base64(Image.fromarray(raw_arr, mode="L")),
                        })
                offset += batch_n

        total = int(cm.sum())
        correct = int(np.trace(cm))
        overall_acc = round(correct / total * 100.0, 2)

        per_class = []
        for d in range(10):
            tp = int(cm[d, d])
            fp = int(cm[:, d].sum() - tp)
            fn = int(cm[d, :].sum() - tp)
            support = int(cm[d, :].sum())
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )
            per_class.append({
                "digit": d,
                "precision": round(precision * 100.0, 2),
                "recall": round(recall * 100.0, 2),
                "f1": round(f1 * 100.0, 2),
                "support": support,
                "errors": fn,
            })

        # En sık karıştırılan çiftleri bul
        confusions = []
        for r in range(10):
            for c in range(10):
                if r != c and cm[r, c] > 0:
                    confusions.append({
                        "true_label": r,
                        "pred_label": c,
                        "count": int(cm[r, c]),
                    })
        confusions.sort(key=lambda x: x["count"], reverse=True)

        self._eval_cache = {
            "total_test": total,
            "correct": correct,
            "errors": total - correct,
            "overall_acc": overall_acc,
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
            "top_confusions": confusions[:5],
            "misclassified": misclassified,
        }
        try:
            with open(EVAL_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(self._eval_cache, f, ensure_ascii=False)
        except Exception:
            pass
        return self._eval_cache

    def _preprocess_canvas_to_28x28(self, image_data_url: str) -> Dict:
        if "," in image_data_url:
            image_data_url = image_data_url.split(",", 1)[1]
        raw_bytes = base64.b64decode(image_data_url)
        rgba_img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")

        white_bg = Image.new("RGBA", rgba_img.size, (255, 255, 255, 255))
        rgb_img = Image.alpha_composite(white_bg, rgba_img).convert("RGB")
        orig_w, orig_h = rgb_img.size

        rgb_arr = np.array(rgb_img, dtype=np.float32)
        dist_from_white = np.sqrt(np.sum((255.0 - rgb_arr) ** 2, axis=2))
        bw_arr = np.clip(dist_from_white * 1.45, 0, 255)
        bw_arr[bw_arr < 18] = 0
        bw_uint8 = bw_arr.astype(np.uint8)
        bw_img = Image.fromarray(bw_uint8, mode="L")

        ys, xs = np.where(bw_uint8 > 20)
        if len(xs) == 0 or len(ys) == 0:
            return {"empty": True}

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        crop_w = x_max - x_min + 1
        crop_h = y_max - y_min + 1

        cropped = bw_img.crop((x_min, y_min, x_max + 1, y_max + 1))

        max_side = max(crop_w, crop_h)
        scale = 20.0 / max_side
        new_w = max(1, int(round(crop_w * scale)))
        new_h = max(1, int(round(crop_h * scale)))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas_28 = Image.new("L", (28, 28), 0)
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        canvas_28.paste(resized, (paste_x, paste_y))

        arr_28 = np.array(canvas_28, dtype=np.float32)
        total_mass = arr_28.sum()
        if total_mass > 0:
            y_indices, x_indices = np.indices(arr_28.shape)
            com_y = (y_indices * arr_28).sum() / total_mass
            com_x = (x_indices * arr_28).sum() / total_mass
            shift_x = int(round(13.5 - com_x))
            shift_y = int(round(13.5 - com_y))
            arr_28 = shift_image(arr_28, shift_x, shift_y)

        max_val = arr_28.max()
        if max_val > 0:
            arr_28 = np.clip(arr_28 * (255.0 / max_val), 0, 255)

        centered_uint8 = arr_28.astype(np.uint8)
        return {
            "empty": False,
            "original_size": [orig_w, orig_h],
            "bbox": {"x": x_min, "y": y_min, "w": crop_w, "h": crop_h},
            "bw_img": bw_img,
            "arr_28": arr_28,
            "centered_uint8": centered_uint8,
        }

    def preprocess_and_predict(self, image_data_url: str) -> Dict:
        if not self.is_trained:
            raise RuntimeError(
                "Model henüz eğitilmedi. Lütfen önce 2. adımda modeli eğitin."
            )

        prep = self._preprocess_canvas_to_28x28(image_data_url)
        if prep["empty"]:
            return {
                "empty": True,
                "message": "Kanvas boş görünüyor. Lütfen bir rakam çizin.",
            }

        arr_28 = prep["arr_28"]
        centered_uint8 = prep["centered_uint8"]
        self._last_drawn_28x28 = arr_28.copy()

        tensor = torch.from_numpy(arr_28 / 255.0).unsqueeze(0).unsqueeze(0)
        tensor = (tensor - MNIST_MEAN) / MNIST_STD
        tensor = tensor.to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        probs_pct = [round(float(p * 100.0), 2) for p in probs]
        predicted_digit = int(np.argmax(probs))
        confidence = probs_pct[predicted_digit]

        return {
            "empty": False,
            "original_size": prep["original_size"],
            "bbox": prep["bbox"],
            "grayscale_image": pil_to_base64(prep["bw_img"]),
            "centered_image": pil_to_base64(Image.fromarray(centered_uint8, mode="L")),
            "pixels_28x28": centered_uint8.tolist(),
            "prediction": predicted_digit,
            "confidence": confidence,
            "probabilities": probs_pct,
        }

    def extract_feature_maps(self, source: str = "last") -> Dict:
        """Conv1 (32 filtre) ve Conv2 (64 filtre) özellik haritalarını çıkarır."""
        if not self.is_trained:
            raise RuntimeError("Model henüz eğitilmedi. Önce 2. adımda modeli eğitin.")

        self.ensure_datasets()
        source_label = "Canlı Kanvas Çizimi"
        true_label = None

        if source == "last" and self._last_drawn_28x28 is not None:
            arr_28 = self._last_drawn_28x28.copy()
        else:
            idx = random.randrange(len(self._test_dataset))
            arr_28 = self._test_dataset.data[idx].numpy().astype(np.float32)
            true_label = int(self._test_dataset.targets[idx].item())
            source_label = f"MNIST Test Örneği #{idx} (Gerçek: {true_label})"

        tensor = torch.from_numpy(arr_28 / 255.0).unsqueeze(0).unsqueeze(0)
        tensor = (tensor - MNIST_MEAN) / MNIST_STD
        tensor = tensor.to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits, f1, f2 = self.model.forward_with_features(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_digit = int(np.argmax(probs))
        confidence = round(float(probs[pred_digit] * 100.0), 2)

        f1_np = f1.squeeze(0).cpu().numpy()  # (32, 14, 14)
        f2_np = f2.squeeze(0).cpu().numpy()  # (64, 7, 7)

        conv1_maps = [feature_map_to_base64(f1_np[i]) for i in range(f1_np.shape[0])]
        conv2_maps = [feature_map_to_base64(f2_np[i]) for i in range(f2_np.shape[0])]

        # Filtre ağırlıklarından hangi deseni aradığını çıkar
        w1 = self.model.conv1.weight.detach().cpu()  # (32, 1, 3, 3)
        w2 = self.model.conv2.weight.detach().cpu()  # (64, 32, 3, 3)

        conv1_meta = []
        f1_global_max = float(f1_np.max()) + 1e-6
        for i in range(w1.shape[0]):
            k3 = w1[i, 0].numpy()
            pattern_name, pattern_desc = describe_kernel_pattern(k3, is_conv2=False)
            act_strength = round(float(f1_np[i].max()) / f1_global_max * 100.0, 1)
            conv1_meta.append({
                "index": i + 1,
                "pattern": pattern_name,
                "description": pattern_desc,
                "kernel_image": kernel_to_base64(k3),
                "weights": [[round(float(v), 2) for v in row] for row in k3],
                "activation": act_strength,
            })

        # Conv2 için etkin 5x5 alıcı alan deseni (linear receptive field)
        eff_w2 = F.conv_transpose2d(w2, w1).squeeze(1).numpy()  # (64, 5, 5)
        w2_np = w2.numpy()
        conv2_meta = []
        f2_global_max = float(f2_np.max()) + 1e-6
        for i in range(w2.shape[0]):
            k5 = eff_w2[i]
            pattern_name, pattern_desc = describe_kernel_pattern(k5, is_conv2=True)
            # En çok beslendiği ilk 2 Conv1 filtresi
            c1_importance = np.abs(w2_np[i]).sum(axis=(1, 2))
            top2 = np.argsort(c1_importance)[::-1][:2]
            src_str = f"Conv1 #{int(top2[0]) + 1} + #{int(top2[1]) + 1} birleşimi"
            act_strength = round(float(f2_np[i].max()) / f2_global_max * 100.0, 1)
            conv2_meta.append({
                "index": i + 1,
                "pattern": pattern_name,
                "description": f"{pattern_desc} ({src_str})",
                "kernel_image": kernel_to_base64(k5),
                "activation": act_strength,
            })

        return {
            "source_label": source_label,
            "true_label": true_label,
            "input_image": pil_to_base64(Image.fromarray(arr_28.astype(np.uint8), mode="L")),
            "prediction": pred_digit,
            "confidence": confidence,
            "conv1_count": len(conv1_maps),
            "conv1_shape": "14×14",
            "conv1_maps": conv1_maps,
            "conv1_meta": conv1_meta,
            "conv2_count": len(conv2_maps),
            "conv2_shape": "7×7",
            "conv2_maps": conv2_maps,
            "conv2_meta": conv2_meta,
        }


def describe_kernel_pattern(kernel: np.ndarray, is_conv2: bool = False) -> tuple:
    """3x3 veya 5x5 filtre ağırlıklarını analiz edip aradığı görsel deseni Türkçe adlandırır."""
    k = kernel.astype(np.float64)
    k_centered = k - k.mean()
    norm = np.linalg.norm(k_centered)
    if norm < 1e-6:
        return ("Düz / Sabit Filtre", "Genel parlaklık yoğunluğuna tepki verir.")
    kn = k_centered / norm

    h, w = k.shape
    ys, xs = np.mgrid[0:h, 0:w]
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    ny = (ys - cy) / max(1.0, cy)
    nx = (xs - cx) / max(1.0, cx)

    templates = {
        "Yatay Kenar (Üst → Alt)": -ny,
        "Yatay Kenar (Alt → Üst)": ny,
        "Dikey Kenar (Sol → Sağ)": -nx,
        "Dikey Kenar (Sağ → Sol)": nx,
        "Sağa Eğik Kenar (/)": -(nx + ny),
        "Sola Eğik Kenar (\\)": -(nx - ny),
        "Merkez / Çizgi Vurgusu": 1.0 - (nx ** 2 + ny ** 2),
        "Dış Çerçeve / Kontrast": (nx ** 2 + ny ** 2) - 1.0,
    }

    best_name = "Karmaşık Desen"
    best_score = -1.0
    for name, tmpl in templates.items():
        t = tmpl - tmpl.mean()
        tn = np.linalg.norm(t)
        if tn > 1e-6:
            score = float(np.sum(kn * (t / tn)))
            if score > best_score:
                best_score = score
                best_name = name

    if is_conv2:
        if best_score < 0.32:
            return ("Kıvrım / Köşe Birleşimi", "Birden fazla kenarı birleştirerek halka, köşe veya kıvrım arar.")
        return (f"Soyut {best_name}", "Alt katman kenarlarını birleştirip bu yöndeki şekil parçalarını yakalar.")

    desc_map = {
        "Yatay Kenar (Üst → Alt)": "Üstü parlak, altı koyu yatay çizgi geçişlerini yakalar.",
        "Yatay Kenar (Alt → Üst)": "Altı parlak, üstü koyu yatay çizgi geçişlerini yakalar.",
        "Dikey Kenar (Sol → Sağ)": "Solu parlak, sağı koyu dikey çizgi kenarlarını yakalar.",
        "Dikey Kenar (Sağ → Sol)": "Sağı parlak, solu koyu dikey çizgi kenarlarını yakalar.",
        "Sağa Eğik Kenar (/)": "Çapraz (/) yönlü eğik çizgi ve kenarlara tepki verir.",
        "Sola Eğik Kenar (\\)": "Ters çapraz (\\) yönlü eğik çizgi ve kenarlara tepki verir.",
        "Merkez / Çizgi Vurgusu": "Rakamın dolgun çizgi gövdesini ve merkez noktalarını vurgular.",
        "Dış Çerçeve / Kontrast": "Rakamın dış sınırlarını ve arka plan geçişini ayırt eder.",
    }
    if best_score < 0.35:
        return ("Köşe / Karma Kenar", "Birden fazla yöndeki keskin geçiş ve köşelere tepki verir.")
    return (best_name, desc_map.get(best_name, "Belirli bir kenar desenini arar."))


def kernel_to_base64(kernel: np.ndarray) -> str:
    """Filtre ağırlık matrisini yüksek kontrastlı (kırmızı=negatif, siyah=0, parlak sarı/turkuaz=pozitif) PNG yapar."""
    k = kernel.astype(np.float64)
    max_abs = max(float(np.max(np.abs(k))), 1e-6)
    norm = np.clip(k / max_abs, -1.0, 1.0)  # [-1, +1]

    pos = np.clip(norm, 0.0, 1.0)
    neg = np.clip(-norm, 0.0, 1.0)

    r = np.clip(neg * 240 + pos * 245, 0, 255)
    g = np.clip(neg * 55 + pos * 225, 0, 255)
    b = np.clip(neg * 90 + pos * 95, 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB").resize((60, 60), Image.Resampling.NEAREST)
    return pil_to_base64(img)


def feature_map_to_base64(fmap: np.ndarray) -> str:
    """Aktivasyon haritasını koyu-lacivert -> turkuaz -> parlak sarı renk haritasıyla PNG yapar."""
    fmin, fmax = float(fmap.min()), float(fmap.max())
    if fmax - fmin > 1e-6:
        norm = (fmap - fmin) / (fmax - fmin)
    else:
        norm = np.zeros_like(fmap)

    # Şık yüksek kontrastlı renk haritası (Indigo -> Cyan -> Emerald -> Yellow)
    r = np.clip(norm * 1.6 - 0.55, 0, 1) * 255
    g = np.clip(norm * 1.35 - 0.1, 0, 1) * 255
    b = np.clip(0.18 + (1.0 - np.abs(norm - 0.45) * 1.8) * 0.82, 0, 1) * 255 * (norm > 0.02)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return pil_to_base64(Image.fromarray(rgb, mode="RGB"))


def shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w = img.shape
    shifted = np.zeros_like(img)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)

    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    if src_x1 > src_x0 and src_y1 > src_y0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
    return shifted


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
