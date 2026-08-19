from .coresetmethod import CoresetMethod
from torch import nn
import torch.nn.functional as F
import numpy as np
import torch
import pickle
import os
import json

from torch.utils.data import Dataset, DataLoader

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

class MLP(nn.Module):
    def __init__(self, channel, out_channels, im_size):
        super(MLP, self).__init__()
        self.fc_1 = nn.Linear(im_size[0] * im_size[1] * channel, 128)
        self.fc_2 = nn.Linear(128, 128)
        self.fc_3 = nn.Linear(128, out_channels)

    def forward(self, x):
        out = x.view(x.size(0), -1)
        out = F.relu(self.fc_1(out))
        out = F.relu(self.fc_2(out))
        out = self.fc_3(out)
        return out
    
class HyperCoreLoss(nn.Module):
    def __init__(self):
        super(HyperCoreLoss, self).__init__()

    def forward(self, output, target):
        loss = (torch.norm(output, dim=-1)**2 + 1).sqrt() - 1
        loss = loss.reshape(target.size(0), -1)
        loss[(1-target).nonzero().squeeze()] = loss[target == 0]
        loss[target.nonzero().squeeze()] = (-(((1 - (-loss[target == 1]).exp()) + 1e-16).log()))
        return loss.mean()

class HyperCoreYouden(CoresetMethod):
    def __init__(self, dst_train, args, fraction=0.5, random_seed=None, out_channels=8, epochs=10, pretrain_only=True, relabel=0, original_targets=None, **kwargs):
        super().__init__(dst_train, args, fraction, random_seed)
        if fraction <= 0.0 or fraction > 1.0:
            raise ValueError("Illegal Coreset Size.")
        self.original_targets = original_targets
        self.epochs = epochs
        self.dst_train = dst_train
        self.num_classes = len(dst_train.classes)
        self.out_channels = out_channels
        self.lr = 1e-4
        self.models = [MLP(args.channel, self.out_channels, args.im_size).to(args.device) for _ in range(self.num_classes)]
        self.model_optimizers = [torch.optim.Adam(model.parameters(), lr=self.lr) for model in self.models]
        self.fraction = args.fraction
        self.random_seed = random_seed
        self.index = []
        self.args = args
        self.criterion = HyperCoreLoss()
        self.pretrain_only = pretrain_only
        self.relabel = relabel

        self.n_train = len(dst_train)
        self.coreset_size = round(self.n_train * fraction)

        self.loader_in_train = []
        self.loader_out_train = []
        self.loader_in_test = []
        self.loader_out_test = []

        for class_idx in range(self.num_classes):
            loader_in_train, loader_out_train, loader_in_test, loader_out_test = create_loaders_for_class(
                class_idx, self.dst_train, batch_size=self.args.selection_batch, shuffle=True
            )
            self.loader_in_train.append(loader_in_train)
            self.loader_out_train.append(loader_out_train)
            self.loader_in_test.append(loader_in_test)
            self.loader_out_test.append(loader_out_test)
        

    def train_or_load(self, save_path, relabel=0):
        for class_idx, model in enumerate(self.models):
            model_path = f"{save_path}/hypercore_model_class_{class_idx}_relabel_{relabel}.pt"

            if os.path.exists(model_path):
                print(f"Model file exists for class {class_idx}, loading from {model_path}")
                state_dict = torch.load(model_path, map_location=self.args.device)
                model.load_state_dict(state_dict)
                continue

            print(f"Existing model not found. Training hypersphere for class {class_idx}")
            optimizer = self.model_optimizers[class_idx]

            best_model_states = None
            best_in_class_losses = float('inf')
            for epoch in range(self.epochs):
                total_loss = 0.0
                counter = 0
                for (batch_in, batch_out) in zip(self.loader_in_train[class_idx], self.loader_out_train[class_idx]):
                    inputs_in,  labels_in, _  = batch_in
                    inputs_out, labels_out, _ = batch_out
                    
                    inputs  = torch.cat([inputs_in, inputs_out], dim=0).to(self.args.device)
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

            if os.path.exists(model_path):
                print(f"Model file exists for class {class_idx}, loading from {model_path}")
                state_dict = torch.load(model_path, map_location=self.args.device)
                model.load_state_dict(state_dict)
            else:
                model.load_state_dict(best_model_states)   
                torch.save(model.cpu().state_dict(), model_path)
                model.to(self.args.device)
                print(f"Saved best model for class {class_idx} to {model_path}") 

    def get_in_out_distances(self, class_dix):
        with torch.no_grad():
            model = self.models[class_dix].cpu()
            model.eval()
            in_data = []
            out_data = []


            for input_sample, _, idx in self.loader_in_test[class_dix]:
                distance = torch.norm(model(input_sample), dim=-1).numpy()
                in_data.append((idx[0], distance[0]))

            for input_sample, _, idx in self.loader_out_test[class_dix]:
                distance = torch.norm(model(input_sample), dim=-1).numpy()
                out_data.append((idx[0], distance[0]))

            in_data.sort(key=lambda x: x[1])
            out_data.sort(key=lambda x: x[1])

        return in_data, out_data
        


    def run(self):
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        exp_folder = f"hypercore_{self.args.dataset}_{self.out_channels}_{self.lr}_{self.args.selection_batch}"
        os.makedirs("cache/", exist_ok=True)
        os.makedirs("cache/" + exp_folder, exist_ok=True)
        os.makedirs("cache/" + exp_folder + "/models", exist_ok=True)
        
        self.train_indx = np.arange(self.n_train)
        self.train_or_load("cache/" + exp_folder + "/models", self.relabel)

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
