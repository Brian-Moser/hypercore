import heapq
import pickle
from pathlib import Path
from typing import TypedDict
import shutil

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models


class InOutDataset(Dataset):
    def __init__(self, main_dataset, indices, label):
        self.main_dataset = main_dataset
        self.indices = indices
        self.label = label

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        x, _ = self.main_dataset[real_idx]
        return x, self.label, real_idx


def create_loaders_for_class(c, main_dataset, batch_size, shuffle=True):
    in_class_indices  = np.where(np.array(main_dataset.targets) == c)[0]
    out_class_indices = np.where(np.array(main_dataset.targets) != c)[0]
    print(f"Class {c}: {len(in_class_indices)} in-class samples, {len(out_class_indices)} out-class samples")

    dataset_in  = InOutDataset(main_dataset, in_class_indices, 0)
    dataset_out = InOutDataset(main_dataset, out_class_indices, 1)

    half_bs = batch_size // 2

    loader_in_train  = DataLoader(dataset_in,  batch_size=half_bs, shuffle=shuffle, pin_memory=True, num_workers=10)
    loader_out_train = DataLoader(dataset_out, batch_size=half_bs, shuffle=shuffle, pin_memory=True, num_workers=10)
    loader_in_test  = DataLoader(dataset_in,  batch_size=1, shuffle=False, pin_memory=True, num_workers=10)
    loader_out_test = DataLoader(dataset_out, batch_size=1, shuffle=False, pin_memory=True, num_workers=10)

    return loader_in_train, loader_out_train, loader_in_test, loader_out_test


class HyperCoreLoss(nn.Module):
    def __init__(self):
        super(HyperCoreLoss, self).__init__()

    def forward(self, output, target):
        loss = (torch.norm(output, dim=-1)**2 + 1).sqrt() - 1
        loss = loss.reshape(target.size(0), -1)
        loss[(1-target).nonzero().squeeze()] = loss[target == 0]
        loss[target.nonzero().squeeze()] = (-(((1 - (-loss[target == 1]).exp()) + 1e-16).log()))
        return loss.mean()


class MobileNetHypersphere(nn.Module):
    def __init__(self, channel, out_channels):
        super(MobileNetHypersphere, self).__init__()
        self.model = models.mobilenet_v3_large(pretrained=True)

        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(in_features, out_channels)

        nn.init.normal_(self.model.classifier[-1].weight, 0, 0.01)
        nn.init.constant_(self.model.classifier[-1].bias, 0)

    def forward(self, x):
        return self.model(x)


class HyperCore():
    def __init__(
        self,
        dst_train,
        fraction=0.5,
        im_channels=3,
        random_seed=None,
        out_channels=8,
        epochs=10,
        batch_size=128,
        pretrain_only=False,
        device='cuda:0',
        cache_path=Path('cache'),
    ):
        """
        Initialize HyperCore coreset selection method.

        Args:
            dst_train: PyTorch dataset containing the training data
            fraction: Fraction of data to select (0.0 < fraction <= 1.0)
            im_channels: Number of channels in the input images (e.g., 3 for RGB)
            random_seed: Random seed for reproducibility
            out_channels: Number of output channels for the hypersphere embedding
            epochs: Number of training epochs for the hypersphere model
            batch_size: Batch size for selection (default: 128)
            pretrain_only: If True, only pretrain the models without selection
            device: PyTorch device to use for computation
            cache_path: Path to store intermediate results
        """
        if fraction <= 0.0 or fraction > 1.0:
            raise ValueError("Illegal Coreset Size.")
        self.epochs = epochs
        self.dst_train = dst_train
        self.num_classes = len(dst_train.classes)
        self.out_channels = out_channels
        self.device = device
        self.batch_size = batch_size
        self.lr = 1e-4
        self.models = [MobileNetHypersphere(im_channels, self.out_channels) for _ in range(self.num_classes)]
        self.model_optimizers = [torch.optim.Adam(model.parameters(), lr=self.lr) for model in self.models]
        self.fraction = fraction
        self.random_seed = random_seed
        self.index = []
        self.criterion = HyperCoreLoss()
        self.pretrain_only = pretrain_only
        self.cache_path = Path(cache_path)

        self.n_train = len(dst_train)
        self.coreset_size = round(self.n_train * fraction)

        self.loader_in_train = []
        self.loader_out_train = []
        self.loader_in_test = []
        self.loader_out_test = []

        for class_idx in range(self.num_classes):
            loader_in_train, loader_out_train, loader_in_test, loader_out_test = create_loaders_for_class(
                class_idx, self.dst_train, batch_size=self.batch_size, shuffle=True
            )
            self.loader_in_train.append(loader_in_train)
            self.loader_out_train.append(loader_out_train)
            self.loader_in_test.append(loader_in_test)
            self.loader_out_test.append(loader_out_test)

    def train_or_load(self, model_dir: Path):
        for class_idx, model in enumerate(self.models):

            model_path = model_dir / f"hypercore_model_class_{class_idx}.pt"

            if model_path.exists():
                print(f"Model file exists for class {class_idx}, loading from {model_path}")
                state_dict = torch.load(model_path, map_location='cpu')
                model.load_state_dict(state_dict)
                continue

            print(f"Existing model not found. Training hypersphere for class {class_idx}")
            # Move model to GPU only during training
            model = model.to(self.device)
            optimizer = self.model_optimizers[class_idx]

            best_model_states = None
            best_in_class_losses = float('inf')
            for epoch in range(self.epochs):
                total_loss = 0.0
                counter = 0
                for (batch_in, batch_out) in zip(self.loader_in_train[class_idx], self.loader_out_train[class_idx]):
                    inputs_in,  labels_in, _  = batch_in
                    inputs_out, labels_out, _ = batch_out

                    inputs  = torch.cat([inputs_in, inputs_out], dim=0).to(self.device)
                    targets = torch.cat([labels_in, labels_out], dim=0)

                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = self.criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    counter += 1
                avg_total = total_loss / counter
                print(f"Epoch {epoch + 1}/{self.epochs} - Loss: {avg_total:.4f}")

                if avg_total < best_in_class_losses:
                    best_in_class_losses = avg_total
                    best_model_states = model.state_dict()

            if model_path.exists():
                print(f"Model file exists for class {class_idx}, loading from {model_path}")
                state_dict = torch.load(model_path, map_location=self.device)
                model.load_state_dict(state_dict)
            else:
                model.load_state_dict(best_model_states)
                torch.save(model.cpu().state_dict(), model_path)
                model.to(self.device)
                print(f"Saved best model for class {class_idx} to {model_path}")

            model = model.cpu()
            self.models[class_idx] = model

    def get_in_out_distances(self, class_dix, exp_folder):
        cache_dir = self.cache_path / exp_folder / "in_out_data"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"in_out_data_class_{class_dix}.pkl"
        if cache_file.exists():
            print(f"Loading cached in/out data for class {class_dix} from {cache_file}")
            with open(cache_file, "rb") as f:
                in_data, out_data = pickle.load(f)
            return in_data, out_data

        with torch.no_grad():
            model = self.models[class_dix].to(self.device)
            model.eval()
            in_data = []
            out_data = []

            for input_sample, _, idx in self.loader_in_test[class_dix]:
                input_sample = input_sample.to(self.device)
                distance = torch.norm(model(input_sample), dim=-1).cpu().numpy()
                in_data.append((idx[0], distance[0]))

            for input_sample, _, idx in self.loader_out_test[class_dix]:
                input_sample = input_sample.to(self.device)
                distance = torch.norm(model(input_sample), dim=-1).cpu().numpy()
                out_data.append((idx[0], distance[0]))

            # Move model back to CPU
            model = model.cpu()
            self.models[class_dix] = model

            in_data.sort(key=lambda x: x[1])
            out_data.sort(key=lambda x: x[1])

        with open(cache_file, "wb") as f:
            pickle.dump((in_data, out_data), f)

        return in_data, out_data

    def run(self):
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        exp_folder = f"hypercore_{self.out_channels}_{self.lr}_{self.batch_size}"
        model_dir = self.cache_path / exp_folder / 'models'
        model_dir.mkdir(parents=True, exist_ok=True)

        self.train_indx = np.arange(self.n_train)
        self.train_or_load(model_dir)

        if self.pretrain_only:
            return None

        lowest_loss_samples = {class_idx: [] for class_idx in range(self.num_classes)}
        k_per_class = {class_idx: max(1, int(np.sum(np.array(self.dst_train.targets) == class_idx) * self.fraction))
                    for class_idx in range(self.num_classes)}

        with torch.no_grad():
            for idx in range(self.n_train):
                input_sample, label = self.dst_train[idx]
                if isinstance(label, torch.Tensor):
                    label = label.item()

                input_sample = input_sample.unsqueeze(0).to(self.device)
                # Move model to GPU for inference
                model = self.models[label].to(self.device)
                model.eval()
                output = model(input_sample)
                target = torch.tensor([0]).to(self.device)
                loss = self.criterion(output, target).item()

                # Move model back to CPU
                model = model.cpu()
                self.models[label] = model

                # Push into a min-heap of size k_per_class[label]
                heap = lowest_loss_samples[label]
                if len(heap) < k_per_class[label]:
                    heapq.heappush(heap, (-loss, idx))  # Use -loss for max-heap behavior
                else:
                    heapq.heappushpop(heap, (-loss, idx))

        selected_indices = []
        for _, heap in lowest_loss_samples.items():
            selected_indices.extend([idx for (_, idx) in heap])
        return selected_indices

    def select(self, **kwargs):
        selection_result = self.run()
        return {
            "indices": selection_result
        }


class HyperCoreYouden():
    def __init__(
        self,
        dst_train,
        im_channels=3,
        random_seed=None,
        out_channels=8,
        epochs=10,
        batch_size=128,
        pretrain_only=False,
        device='cuda:0',
        cache_path=Path('cache'),
    ):
        """
        Initialize HyperCoreYouden coreset selection method with adaptive
        threshold selection.
        It uses Youden's J statistic, which maximizes the difference between
        true positive rate and false positive rate.

        Args:
            dst_train: PyTorch dataset containing the training data
            im_channels: Number of channels in the input images (e.g., 3 for RGB)
            random_seed: Random seed for reproducibility
            out_channels: Number of output channels for the hypersphere embedding
            epochs: Number of training epochs for the hypersphere model
            batch_size: Batch size for selection (default: 128)
            pretrain_only: If True, only pretrain the models without selection
            device: PyTorch device to use for computation
            cache_path: Path to store intermediate results
        """
        self.epochs = epochs
        self.dst_train = dst_train
        self.num_classes = len(dst_train.classes)
        self.out_channels = out_channels
        self.device = device
        self.lr = 1e-4
        self.batch_size = batch_size
        self.models = [MobileNetHypersphere(im_channels, self.out_channels) for _ in range(self.num_classes)]
        self.model_optimizers = [torch.optim.Adam(model.parameters(), lr=self.lr) for model in self.models]
        self.random_seed = random_seed
        self.index = []
        self.criterion = HyperCoreLoss()
        self.pretrain_only = pretrain_only
        self.cache_path = Path(cache_path)

        self.n_train = len(dst_train)

        self.loader_in_train = []
        self.loader_out_train = []
        self.loader_in_test = []
        self.loader_out_test = []

        for class_idx in range(self.num_classes):
            loader_in_train, loader_out_train, loader_in_test, loader_out_test = create_loaders_for_class(
                class_idx, self.dst_train, batch_size=self.batch_size, shuffle=True
            )
            self.loader_in_train.append(loader_in_train)
            self.loader_out_train.append(loader_out_train)
            self.loader_in_test.append(loader_in_test)
            self.loader_out_test.append(loader_out_test)

    def train_or_load(self, model_dir: Path):
        for class_idx, model in enumerate(self.models):
            model_path = model_dir / f"hypercore_model_class_{class_idx}.pt"

            if model_path.exists():
                print(f"Model file exists for class {class_idx}, loading from {model_path}")
                state_dict = torch.load(model_path, map_location='cpu')
                model.load_state_dict(state_dict)
                continue

            print(f"Existing model not found. Training hypersphere for class {class_idx}")
            # Move model to GPU only during training
            model = model.to(self.device)
            optimizer = self.model_optimizers[class_idx]

            best_model_states = None
            best_in_class_losses = float('inf')
            for epoch in range(self.epochs):
                total_loss = 0.0
                counter = 0
                for (batch_in, batch_out) in zip(self.loader_in_train[class_idx], self.loader_out_train[class_idx]):
                    inputs_in,  labels_in, _  = batch_in
                    inputs_out, labels_out, _ = batch_out

                    inputs  = torch.cat([inputs_in, inputs_out], dim=0).to(self.device)
                    targets = torch.cat([labels_in, labels_out], dim=0)

                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = self.criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    counter += 1
                avg_total = total_loss / counter
                print(f"Epoch {epoch + 1}/{self.epochs} - Loss: {avg_total:.4f}")

                if avg_total < best_in_class_losses:
                    best_in_class_losses = avg_total
                    best_model_states = model.state_dict()

            if model_path.exists():
                print(f"Model file exists for class {class_idx}, loading from {model_path}")
                state_dict = torch.load(model_path, map_location=self.device)
                model.load_state_dict(state_dict)
            else:
                model.load_state_dict(best_model_states)
                torch.save(model.cpu().state_dict(), model_path)
                model.to(self.device)
                print(f"Saved best model for class {class_idx} to {model_path}")

            model = model.cpu()
            self.models[class_idx] = model

    def get_in_out_distances(self, class_dix):
        with torch.no_grad():
            model = self.models[class_dix].to(self.device)
            model.eval()
            in_data = []
            out_data = []

            for input_sample, _, idx in self.loader_in_test[class_dix]:
                input_sample = input_sample.to(self.device)
                distance = torch.norm(model(input_sample), dim=-1).cpu().numpy()
                in_data.append((idx[0], distance[0]))

            for input_sample, _, idx in self.loader_out_test[class_dix]:
                input_sample = input_sample.to(self.device)
                distance = torch.norm(model(input_sample), dim=-1).cpu().numpy()
                out_data.append((idx[0], distance[0]))

            # Move model back to CPU
            model = model.cpu()
            self.models[class_dix] = model

            in_data.sort(key=lambda x: x[1])
            out_data.sort(key=lambda x: x[1])

        return in_data, out_data

    def run(self):
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        exp_folder = f"hypercore_{self.out_channels}_{self.lr}_{self.batch_size}"
        model_dir = self.cache_path / exp_folder / 'models'
        model_dir.mkdir(parents=True, exist_ok=True)

        self.train_indx = np.arange(self.n_train)
        self.train_or_load(model_dir)

        if self.pretrain_only:
            return None

        all_selected_indices = []

        for class_idx in range(self.num_classes):
            in_data, out_data = self.get_in_out_distances(class_idx)

            in_distances = np.array([d for (_, d) in in_data])
            out_distances = np.array([d for (_, d) in out_data])

            best_j = -np.inf
            best_threshold = None

            for threshold in in_distances:
                count_in = np.searchsorted(in_distances, threshold, side='right')
                count_out = np.searchsorted(out_distances, threshold, side='right')

                tpr = count_in / len(in_distances)
                fpr = count_out / len(out_distances)
                j_stat = tpr - fpr

                if j_stat > best_j:
                    best_j = j_stat
                    best_threshold = threshold

            filtered_in_data = [entry for entry in in_data if entry[1] <= best_threshold]
            selected_indices_in = [idx for (idx, _) in filtered_in_data]

            pruning_ratio = len(selected_indices_in) / len(in_data)

            print(f"[Youden] Class {class_idx}: Best threshold = {best_threshold:.4f} (J = {best_j:.4f})")
            print(f"Selected {len(selected_indices_in)} / {len(in_data)} samples (ratio = {pruning_ratio:.4f})")

            all_selected_indices.extend(selected_indices_in)

        return all_selected_indices

    def select(self, **kwargs):
        selection_result = self.run()
        return {
            "indices": selection_result
        }


IndicesDict = TypedDict('IndicesDict', {'indices': list[int]})


def hypercore(
    dst_train: Dataset,
    fraction: float = 0.5,
    im_channels: int = 3,
    random_seed: int = None,
    out_channels: int = 8,
    epochs: int = 10,
    batch_size: int = 128,
    pretrain_only: bool = False,
    device='cuda:0',
    cache_path: Path = Path('cache'),
    delete_cache: bool = True,
) -> IndicesDict:
    """
    Factory function for HyperCore coreset selection method.

    Args:
        dst_train: PyTorch dataset containing the training data
        fraction: Fraction of data to select (0.0 < fraction <= 1.0)
        im_channels: Number of channels in the input images (e.g., 3 for RGB)
        random_seed: Random seed for reproducibility
        out_channels: Number of output channels for the hypersphere embedding
        epochs: Number of training epochs for the hypersphere model
        batch_size: Batch size for selection (default: 128)
        pretrain_only: If True, only pretrain the models without selection
        device: PyTorch device to use for computation
        cache_path: Path to store intermediate results
        delete_cache: If true, delete cached files when done

    Returns:
        Dictionary containing selected indices `{'indices': list[int]}`
    """
    cache_path = Path(cache_path) / "hypercore_cache"
    selector = HyperCore(
        dst_train,
        fraction=fraction,
        im_channels=im_channels,
        random_seed=random_seed,
        out_channels=out_channels,
        epochs=epochs,
        batch_size=batch_size,
        pretrain_only=pretrain_only,
        device=device,
        cache_path=cache_path,
    )
    selection = selector.select()
    if delete_cache:
        shutil.rmtree(cache_path, ignore_errors=True)
    return selection


def hypercore_youden(
    dst_train: Dataset,
    im_channels: int = 3,
    random_seed: int = None,
    out_channels: int = 8,
    epochs: int = 10,
    batch_size: int = 128,
    pretrain_only: bool = False,
    device='cuda:0',
    cache_path: Path = Path('cache'),
    delete_cache: bool = True,
) -> IndicesDict:
    """
    Factory function for HyperCoreYouden coreset selection with adaptive
    threshold selection.
    It uses Youden's J statistic, which maximizes the difference between true
    positive rate and false positive rate.

    Args:
        dst_train: PyTorch dataset containing the training data
        im_channels: Number of channels in the input images (e.g., 3 for RGB)
        random_seed: Random seed for reproducibility
        out_channels: Number of output channels for the hypersphere embedding
        epochs: Number of training epochs for the hypersphere model
        batch_size: Batch size for selection (default: 128)
        pretrain_only: If True, only pretrain the models without selection
        device: PyTorch device to use for computation
        cache_path: Path to store intermediate results
        delete_cache: If true, delete cached files when done

    Returns:
        Dictionary containing selected indices `{'indices': list[int]}`
    """
    cache_path = Path(cache_path) / "hypercore_youden_cache"
    selector = HyperCoreYouden(
        dst_train,
        im_channels=im_channels,
        random_seed=random_seed,
        out_channels=out_channels,
        epochs=epochs,
        batch_size=batch_size,
        pretrain_only=pretrain_only,
        device=device,
        cache_path=cache_path,
    )
    selection = selector.select()
    if delete_cache:
        shutil.rmtree(cache_path, ignore_errors=True)
    return selection
