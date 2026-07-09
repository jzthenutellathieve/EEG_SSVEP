import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt  

from scipy.signal import butter, filtfilt

class EEGDataset(Dataset):
    def __init__(self, root_folder, max_len=5000, sampling_rate=202):
        self.data, self.labels = [], []
        self.classes = [d for d in os.listdir(root_folder) if os.path.isdir(os.path.join(root_folder, d))]
        self.label_encoder = LabelEncoder().fit(self.classes)
        self.sampling_rate = sampling_rate  # 假设采样率为202Hz
        self.max_len = max_len

        # 打印类别和对应的标签
        print("Classes and their corresponding labels:")
        for label, encoded_label in zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))):
            print(f"Folder: {label} -> Label: {encoded_label}")

        for label in self.classes:
            for file in os.listdir(os.path.join(root_folder, label)):
                if file.endswith('.csv'):
                    try:
                        # 加载数据
                        data = pd.read_csv(os.path.join(root_folder, label, file), skiprows=1, usecols=[1, 2, 3, 4, 5, 6, 7]).values

                        # 打印原始数据统计信息
                        print(f"\nFile: {file}")
                        print(f"Raw data shape: {data.shape}")
                        print(f"Raw data range: [{np.min(data)}, {np.max(data)}]")

                        # Bandpass filtering 
                        data = self.bandpass_filter(data, lowcut=7.0, highcut=15.5, fs=self.sampling_rate)

                        # 截断
                        if len(data) > max_len:
                            data = data[:max_len, :]  # 截取前 max_len 个时间点

                        # 每个通道独立标准化
                        for i in range(data.shape[1]):
                            mean = np.mean(data[:, i])
                            std = np.std(data[:, i])
                            if std != 0:
                                data[:, i] = (data[:, i] - mean) / std
                            else:
                                print(f"Warning: Channel {i} has zero std")

                        # 填充
                        if len(data) < max_len:
                            data = np.pad(data, ((0, max_len - len(data)), (0, 0)))

                        self.data.append(data)
                        self.labels.append(label)
                    except Exception as e:
                        print(f"Error loading {file}: {e}")

        self.data = np.array(self.data)
        self.labels = self.label_encoder.transform(self.labels)

        # 打印数据集统计信息
        print("\nDataset Statistics:")
        print(f"Total samples: {len(self.data)}")
        print(f"Data shape: {self.data.shape}")
        print(f"Labels distribution:", np.bincount(self.labels))

    def bandpass_filter(self, data, lowcut=6, highcut=25, fs=250, order=4):
        """
        对输入数据进行带通滤波，保留[lowcut, highcut] Hz的信号。
        :param data: 输入数据，形状为 (n_samples, n_channels)
        :param lowcut: 低频截止频率 (Hz)
        :param highcut: 高频截止频率 (Hz)
        :param fs: 采样频率 (Hz)
        :param order: 滤波器阶数
        :return: 滤波后的数据
        """
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(order, [low, high], btype='band')
        filtered_data = np.apply_along_axis(lambda x: filtfilt(b, a, x), 0, data)
        return filtered_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.data[idx]), torch.tensor(self.labels[idx], dtype=torch.long)



class EEGDLA(nn.Module):
    def __init__(self, num_classes, in_channels=7, dim=128):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(in_channels)
        
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(dim)
        )
        
        # Transformer Encoder
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=8,
                dim_feedforward=dim * 4,
                dropout=0.2,
                batch_first=True
            ),
            num_layers=4
        )
        
        #Classification Heads 
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(dim, num_classes)
        )
    
    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.input_norm(x)
        x = self.feature_extractor(x)
        x = x.transpose(1, 2)
        x = self.transformer(x)
        x = x.mean(dim=1)  
        return self.head(x)
        
    def print_model_structure(self, input_shape=(1, 5000, 7), batch_size=None):
        """
        打印模型的结构信息，包括每一层的输入形状、输出形状和参数数量
        
        Args:
            input_shape: 输入数据的形状，默认为(1, 5000, 7)，表示1个样本，5000个时间点，7个通道
            batch_size: 批处理大小，如果提供，将覆盖input_shape中的第一个维度
        """
        if batch_size is not None:
            input_shape = (batch_size,) + input_shape[1:]
            
        device = next(self.parameters()).device
        x = torch.randn(input_shape).to(device)
        
        # 记录每层的输出形状
        layer_outputs = {}
        hooks = []
        
        def register_hook(name):
            def hook(module, input, output):
                layer_outputs[name] = {
                    'input_shape': [tuple(i.shape) for i in input],
                    'output_shape': tuple(output.shape) if isinstance(output, torch.Tensor) else [tuple(o.shape) for o in output],
                    'params': sum(p.numel() for p in module.parameters())
                }
            return hook
        
        # 为每一层注册钩子
        hooks.append(self.input_norm.register_forward_hook(register_hook('input_norm')))
        
        # 为feature_extractor中的每一层注册钩子
        for i, layer in enumerate(self.feature_extractor):
            hooks.append(layer.register_forward_hook(register_hook(f'feature_extractor.{i}')))
        
        # 为transformer注册钩子
        hooks.append(self.transformer.register_forward_hook(register_hook('transformer')))
        
        # 为head中的每一层注册钩子
        for i, layer in enumerate(self.head):
            hooks.append(layer.register_forward_hook(register_hook(f'head.{i}')))
        
        # 前向传播
        self.eval()
        with torch.no_grad():
            _ = self(x)
        
        # 移除钩子
        for hook in hooks:
            hook.remove()
        
        # 打印模型结构信息
        print(f"{'层名称':<25} {'输入形状':<30} {'输出形状':<25} {'参数数量':<15}")
        print("-" * 95)
        
        total_params = 0
        for name, info in layer_outputs.items():
            input_shape_str = str(info['input_shape'][0])
            output_shape_str = str(info['output_shape'])
            params = info['params']
            total_params += params
            print(f"{name:<25} {input_shape_str:<30} {output_shape_str:<25} {params:<15,}")
        
        print("-" * 95)
        print(f"模型总参数量: {sum(p.numel() for p in self.parameters()):,}")
        print(f"输入数据形状: {input_shape}")
        print(f"输出数据形状: {layer_outputs[list(layer_outputs.keys())[-1]]['output_shape']}")
        
        return layer_outputs

def train_model(model, train_loader, val_loader, epochs=30, device="cuda"):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)
    # 修正 OneCycleLR 的导入位置
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=3e-4,
        epochs=epochs,
        steps_per_epoch=len(train_loader)
    )
    
    # 如果还是有问题，可以换用 CosineAnnealingLR
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    #     optimizer, T_max=epochs, eta_min=1e-6
    # )
    
    scaler = torch.cuda.amp.GradScaler()
    best_val_acc = 0
    patience = 1000
    patience_counter = 0
    
    # 用于绘图的数据收集
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    for epoch in range(epochs):
        model.train()
        train_loss = train_acc = 0
        
        for data, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = model(data)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()  # 如果使用 CosineAnnealingLR，这行应该放在epoch结束
            
            train_loss += loss.item()
            train_acc += (outputs.argmax(1) == labels).float().mean().item()
            
            del data, labels, outputs, loss
            torch.cuda.empty_cache()
        
        model.eval()
        val_loss = val_acc = 0
        with torch.no_grad():
            for data, labels in val_loader:
                data, labels = data.to(device), labels.to(device)
                with torch.cuda.amp.autocast():
                    outputs = model(data)
                    loss = criterion(outputs, labels)
                val_loss += loss.item()
                val_acc += (outputs.argmax(1) == labels).float().mean().item()
        
        train_loss /= len(train_loader)
        train_acc /= len(train_loader)
        val_loss /= len(val_loader)
        val_acc /= len(val_loader)
        
        # 收集数据用于绘图
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break
    
    # 绘制损失图
    plt.figure(figsize=(12, 5))
    
    # 损失子图
    plt.subplot(1, 2, 1)
    epochs_range = range(1, len(train_losses) + 1)
    plt.plot(epochs_range, train_losses, 'b-', label='train_loss')
    plt.plot(epochs_range, val_losses, 'r-', label='val_loss')
    plt.title('train_loss and val_loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 准确率子图
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_accs, 'b-', label='train_acc')
    plt.plot(epochs_range, val_accs, 'r-', label='val_acc')
    plt.title('train_acc and val_acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = EEGDataset("./data218", max_len=202)
    
    # 检查数据集大小
    if len(dataset) < 10:
        print("Warning: Dataset is too small!")
        return
    
    batch_size = 64  # 定义批处理大小
    train_idx, val_idx = train_test_split(range(len(dataset)), test_size=0.2, stratify=dataset.labels)
    
    train_loader = DataLoader(dataset, batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_idx))
    val_loader = DataLoader(dataset, batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(val_idx))
    
    model = EEGDLA(num_classes=len(dataset.classes)).to(device)
    
    # 打印模型结构，使用实际的批处理大小
    print("\n===== 模型结构分析 =====")
    model.print_model_structure(input_shape=(1, 202, 7), batch_size=batch_size)  # 使用实际的批处理大小
    
    train_model(model, train_loader, val_loader)

if __name__ == "__main__":
    main()


