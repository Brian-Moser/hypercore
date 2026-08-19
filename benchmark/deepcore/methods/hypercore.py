from .coresetmethod import CoresetMethod
from torch import nn
import torch.nn.functional as F
import numpy as np
import torch
import pickle
import os
import heapq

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
    
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride,
                          bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class CustomCNN(nn.Module):
    def __init__(self, channel, out_channels, im_size=None):
        super(CustomCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(channel, 64, kernel_size=7, stride=2, padding=3),     # 224x224 -> 112x112
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            #BasicBlock(64, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),                    # 112x112 -> 56x56

            BasicBlock(64, 128, stride=1),
            #BasicBlock(128, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 56 -> 28

            BasicBlock(128, 256, stride=1),
            #BasicBlock(256, 256, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28 -> 14

            BasicBlock(256, 512, stride=1),
            #BasicBlock(512, 512, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14 -> 7

            nn.AdaptiveAvgPool2d((1, 1)),

            # Final output
            nn.Conv2d(512, 512, kernel_size=1),                          # Output: 1x28x28
            nn.ReLU(inplace=True),
            nn.Conv2d(512, out_channels, kernel_size=1)                          # Output: 1x28x28
        )

    def forward(self, x):
        return self.features(x)
    

    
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
    def __init__(self, channel, out_channels, im_size=None):
        super(MobileNetHypersphere, self).__init__()
        self.model = models.mobilenet_v3_large(pretrained=True)

        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(in_features, out_channels)

        nn.init.normal_(self.model.classifier[-1].weight, 0, 0.01)
        nn.init.constant_(self.model.classifier[-1].bias, 0)

    def forward(self, x):
        return self.model(x)

class HyperCore(CoresetMethod):
    def __init__(self, dst_train, args, fraction=0.5, random_seed=None, out_channels=8, epochs=10, pretrain_only=False, relabel=0, offset=0, **kwargs):
        super().__init__(dst_train, args, fraction, random_seed)
        if fraction <= 0.0 or fraction > 1.0:
            raise ValueError("Illegal Coreset Size.")
        self.epochs = epochs
        self.dst_train = dst_train
        self.num_classes = len(dst_train.classes)
        self.out_channels = out_channels
        self.lr = 1e-4
        if args.dataset == "CIFAR10":
            self.models = [MLP(args.channel, self.out_channels, args.im_size) for _ in range(self.num_classes)]
        else:
            self.models = [MobileNetHypersphere(args.channel, self.out_channels, args.im_size) for _ in range(self.num_classes)]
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
        self.offset = offset

        for class_idx in range(self.num_classes):
            loader_in_train, loader_out_train, loader_in_test, loader_out_test = create_loaders_for_class(
                class_idx, self.dst_train, batch_size=self.args.selection_batch, shuffle=True
            )
            self.loader_in_train.append(loader_in_train)
            self.loader_out_train.append(loader_out_train)
            self.loader_in_test.append(loader_in_test)
            self.loader_out_test.append(loader_out_test)
        

    def train_or_load(self, save_path, relabel=0):
        breaker = 0
        for class_idx, model in enumerate(self.models):
            if self.pretrain_only:
                if breaker > 25:
                    return None
                else:
                    breaker += 1
                class_idx = 25*self.offset+class_idx
            
            model_path = f"{save_path}/hypercore_model_class_{class_idx}_relabel_{relabel}.pt"

            if os.path.exists(model_path):
                print(f"Model file exists for class {class_idx}, loading from {model_path}")
                state_dict = torch.load(model_path, map_location='cpu')
                model.load_state_dict(state_dict)
                continue

            print(f"Existing model not found. Training hypersphere for class {class_idx}")
            # Move model to GPU only during training
            model = model.to(self.args.device)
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

            model = model.cpu()
            self.models[class_idx] = model

    def get_in_out_distances(self, class_dix, exp_folder):
        cache_dir = os.path.join("cache/" + exp_folder, "in_out_data")
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)

        cache_file = os.path.join(cache_dir, f"in_out_data_class_{class_dix}.pkl")
        if os.path.exists(cache_file):
            print(f"Loading cached in/out data for class {class_dix} from {cache_file}")
            with open(cache_file, "rb") as f:
                in_data, out_data = pickle.load(f)
            return in_data, out_data

        with torch.no_grad():
            model = self.models[class_dix].to(self.args.device)
            model.eval()
            in_data = []
            out_data = []

            for input_sample, _, idx in self.loader_in_test[class_dix]:
                input_sample = input_sample.to(self.args.device)
                distance = torch.norm(model(input_sample), dim=-1).cpu().numpy()
                in_data.append((idx[0], distance[0]))

            for input_sample, _, idx in self.loader_out_test[class_dix]:
                input_sample = input_sample.to(self.args.device)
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
        exp_folder = f"hypercore_{self.args.dataset}_{self.out_channels}_{self.lr}_{self.args.selection_batch}"
        os.makedirs("cache/", exist_ok=True)
        os.makedirs("cache/" + exp_folder, exist_ok=True)
        os.makedirs("cache/" + exp_folder + "/models", exist_ok=True)
        
        self.train_indx = np.arange(self.n_train)
        self.train_or_load("cache/" + exp_folder + "/models", self.relabel)

        if self.pretrain_only:
            return None

        lowest_loss_samples = {class_idx: [] for class_idx in range(self.num_classes)}
        k_per_class = {class_idx: max(1, int(np.sum(np.array(self.dst_train.targets) == class_idx) * self.args.fraction))
                    for class_idx in range(self.num_classes)}

        with torch.no_grad():
            for idx in range(self.n_train):
                input_sample, label = self.dst_train[idx]
                if isinstance(label, torch.Tensor):
                    label = label.item()

                input_sample = input_sample.unsqueeze(0).to(self.args.device)
                # Move model to GPU for inference
                model = self.models[label].to(self.args.device)
                model.eval()
                output = model(input_sample)
                target = torch.tensor([0]).to(self.args.device)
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
