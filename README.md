# HW3 — Real-World Blind Image Super-Resolution 

## 1. 方法概述

本作業使用 Transformer-based SwinIR-light 進行四倍盲超解析度重建。模型從零開始訓練，不載入外部預訓練權重；後續微調僅使用自行訓練的 checkpoint。訓練使用 DF2K HR 影像，透過動態退化生成 LR–HR 配對。

## 2. 檔案說明

| 檔案 | 功能 |
|---|---|
| `HW3baseline.ipynb` | Baseline，Epoch 1–20，生成固定驗證配對 |
| `HW3finetune.ipynb` | 載入 Epoch 20，微調 Epoch 21–30 |
| `hw3finetune3.ipynb` | 載入 Epoch 30，混合退化微調 Epoch 31–40，Single/TTA8 推論及 CSV 生成 |
| `inference.ipynb` | 載入 best_model.pt，執行 TTA8 推論及 Kaggle CSV 生成 |
| `best_model.pt` | 最終 Epoch 39 模型的 state_dict |
| `README.md` | 環境、訓練及推論重現說明 |

## 3. 環境及資料準備

使用 Google Colab GPU Runtime（ NVIDIA Tesla T4），Python、PyTorch、torchvision、NumPy、SciPy、OpenCV、Pillow、matplotlib、tqdm、timm、pytorch-msssim。訓練使用 CUDA AMP。Notebook 內含 Git clone 與必要套件安裝指令。PyTorch/CUDA 使用 Colab 相容版本。

外部程式碼（僅使用程式碼，不下載預訓練權重）：
- BSRGAN: https://github.com/cszn/BSRGAN
- SwinIR: https://github.com/JingyunLiang/SwinIR

BSRGAN 的 SciPy 相容性修補已包含於各訓練 Notebook。原始 Notebook 未固定 Git commit 或套件版本，因此不同環境可能產生數值差異。
目錄如下：

```text
/content/DL_Hw3_Dataset/
├── train/                    # 3450 張 HR PNG
├── val/                      # 100 張 HR PNG
└── test/                     # 75 張 LR PNG

/content/drive/MyDrive/DLHW3/
├── ntnuee-115-1-deep-learning-homework-3.zip
├── best_model.pt             # 最終 Epoch 39 模型權重
├── val_bsrgan_v1/            # Baseline 生成的固定驗證集
│   ├── LR/
│   └── HR/
├── checkpoints/
│   ├── swinir_light_v1/      # Baseline
│   │   ├── best.pth
│   │   └── latest.pth
│   ├── swinir_light_v1_ft1/  # 第一次微調
│   │   ├── best.pth
│   │   └── latest.pth
│   └── swinir_light_v1_ft3/  # 混合退化微調
│       ├── best.pth
│       └── latest.pth
├── baseline_v1/              # Baseline checkpoint 備份
├── results/                  # 原實驗 SR 影像
├── submissions/              # 原實驗 Kaggle CSV
└── inference_reproduction/   # 獨立推論結果
    ├── results/
    └── submissions/
        └── swinir_light_v1_ft3_epoch39_tta8.csv
```

上述目錄為完整訓練及推論流程所使用的資料與輸出結構。
若僅需重現最終 Kaggle Submission，只需準備原始資料集 ZIP
與 `best_model.pt`，並執行 `inference.ipynb`，
無須準備訓練用 Checkpoint 或固定驗證集。

## 4. 模型架構與參數量

| 設定 | 數值 |
|---|---|
| Model | SwinIR-light |
| Upscale / in_chans | 4 / 3 |
| img_size / window_size / img_range | 72 / 8 / 1.0 |
| embed_dim | 60 |
| depths | [6, 6, 6, 6] |
| num_heads | [6, 6, 6, 6] |
| mlp_ratio | 2 |
| upsampler | pixelshuffledirect |
| resi_connection | 1conv |

參數量依所有 model.parameters() 計算，包含可訓練及不可訓練參數：

```python
num_params = sum(p.numel() for p in model.parameters())
print(num_params)
assert num_params == 929628
assert num_params < 5_000_000
```

總參數量 929,628（0.929628 M），可訓練參數 929,628，不可訓練參數 0。Buffer 元素不屬於 model.parameters()；state_dict 同時包含參數及 buffer，因此元素總數不等於模型參數量。TTA8 重複使用同一組模型權重，不增加模型參數。

## 5. 資料退化與訓練設定

Baseline 與第一次微調使用 BSRGAN degradation（scale=4、lq_patchsize=72、isp_model=None）。訓練時預先裁切至最多 384×384，生成 LR 72×72 與 HR 288×288 配對，並使用隨機翻轉及旋轉增強。

第三階段採用 Mixed Degradation：每次生成配對時以 80% 機率使用原 BSRGAN，20% 機率使用 mild degradation。Mild 分支從 HR 裁切 288×288 patch，依序進行 Gaussian blur（sigma 0.2–1.2）、bicubic downsampling（×4）、Gaussian noise（標準差均勻抽樣 0–3/255）、clipping；另以 50% 機率進行 JPEG 壓縮（quality 85–100）。

驗證集由 Baseline 使用 BSRGAN 生成 100 組固定配對，每張影像使用 seed=42+index，儲存為 8-bit PNG。後續兩次微調皆讀取同一份 cache，不重新生成混合退化驗證集。

| 設定 | Baseline | FT1 | FT3 |
|---|---|---|---|
| 實際訓練 Epoch | 1–20 | 21–30 | 31–40 |
| 初始權重 | 隨機初始化 | Epoch 20 latest | Epoch 30 best |
| Learning rate | 2e-4 | 5e-5 | 5e-5 |
| Cosine T_max | 50 | 10 | 10 |
| Minimum LR | 1e-6 | 1e-6 | 1e-6 |
| Best 選擇 | RGB PSNR | Y-PSNR+20×SSIM | Y-PSNR+20×SSIM |

共同設定：L1 loss、Adam（betas=(0.9,0.999)，weight_decay=0）、batch size 16、workers 2、seed 42、CUDA AMP。兩次微調重新建立 optimizer 與 scheduler。Baseline 的 scheduler 規劃為 50 epochs，但實際停止於 20。

FT1/FT3 使用 BT.601 Y-channel PSNR（SR 先量化至 8-bit）與 RGB Gaussian SSIM（window=11、sigma=1.5、K=(0.01,0.03)），綜合分數為 PSNR+20×SSIM。

## 6. 重現訓練

### Stage 1 — HW3baseline.ipynb

1. 使用 GPU Runtime，準備資料 ZIP。重訓請使用空的 checkpoint 目錄 `checkpoints/swinir_light_v1`，並備份既有成果；若要重建驗證集，亦使用空的 `val_bsrgan_v1`。
2. 依序執行程式。
3. 若 Runtime 中斷，先重新執行初始化及 Checkpoint Resume 程式，載入 latest.pth 後繼續訓練剩餘輪數，避免超過 Epoch 20。
4. 原實驗產生 `checkpoints/swinir_light_v1/latest.pth`（Epoch 20）及 `best.pth`（Epoch 18）。

### Stage 2 — HW3finetune.ipynb

1. 使用新 GPU Runtime，保留 Stage 1 的 checkpoint 及驗證 cache。
2. 確認原實驗的 Baseline Checkpoint 為 best（Epoch 18）及 latest（Epoch 20），載入 Epoch 20 的 latest.pth 作為微調初始權重。
3. 確認 `checkpoints/swinir_light_v1_ft1` 無舊 checkpoint，再依序執行程式，訓練 10 epochs。
4. 原實驗 `checkpoints/swinir_light_v1_ft1/best.pth` 為 Epoch 30，提供下一階段使用。

### Stage 3 — hw3finetune3.ipynb

1. 使用新 GPU Runtime，保留固定驗證 cache 及 FT1 best checkpoint。
2. 確認 `checkpoints/swinir_light_v1_ft3` 無舊 checkpoint。依序執行程式。
3. 原實驗最佳模型為 Epoch 39，儲存於 `checkpoints/swinir_light_v1_ft3/best.pth`。
4. 如需匯出最終權重，在 Colab 執行：

```python
from pathlib import Path
import torch
root = Path('/content/drive/MyDrive/DLHW3')
ckpt = torch.load(root/'checkpoints/swinir_light_v1_ft3/best.pth',
                  map_location='cpu', weights_only=False)
assert ckpt['epoch'] == 39
torch.save(ckpt['model'], root/'best_model.pt')
```

## 7. 使用 best_model.pt 重現最終推論

1. 開啟 `inference.ipynb`，使用 GPU Runtime。
2. 將 `best_model.pt` 及原始資料集 ZIP 放置於 `/content/drive/MyDrive/DLHW3/`。
3. 依序執行所有程式，即可完成模型建立、權重載入、TTA8 推論及 Kaggle Submission CSV 生成，無須重新訓練模型。
4. 最終 Kaggle Submission 儲存於 `/content/drive/MyDrive/DLHW3/inference_reproduction/submissions/swinir_light_v1_ft3_epoch39_tta8.csv`。

推論採 RGB float32、像素正規化至 [0,1]、Batch Size 1、Workers 0。Single Inference 將右側及底部進行 Reflect Padding，使影像尺寸符合 Window Size 8 的倍數，模型輸出裁切回原始 LR 影像長寬的 4 倍。

TTA8 對四種旋轉及水平翻轉的組合分別進行推論，使用相同的 SwinIR-light 模型權重，將八組輸出進行逆向幾何變換後取逐像素平均。最後將輸出像素限制於 [0,1]，乘以 255 並四捨五入，轉換為 uint8 RGB PNG 影像。

CSV 欄位為 `id,image`，共 75 筆，`id` 為原始影像檔名 stem，`image` 為 PNG 的 Base64 字串。Submission 生成程式會自動驗證 PNG 尺寸、RGB 格式、8-bit PNG 格式、資料筆數、影像 ID，以及 Base64 解碼後的內容是否與原始 SR PNG 完全一致。

原實驗最終 TTA8 Submission 的 Kaggle Score 為 36.56403。
使用繳交的 `best_model.pt` 搭配獨立的 `inference.ipynb`
即可重現該結果，無須重新訓練模型。

## 8. 實驗結果

| 實驗 | Checkpoint | 推論 | Kaggle Score |
|---|---|---|---:|
| Baseline | Epoch 18 | Single | 36.04816 |
| FT1 | Epoch 30 | Single | 36.37204 |
| FT1 額外 TTA 實驗 | Epoch 30 | TTA8 | 36.48679 |
| FT3 | Epoch 39 | Single | 未提交評分 |
| 最終 FT3 | Epoch 39 | TTA8 | **36.56403** |

最終分數相較 Baseline 提升 0.51587，相較 FT1+TTA8 提升 0.07724。

## 9. 重現性注意事項

本實驗設定 Random Seed 為 42，並使用固定的驗證資料集，以降低不同訓練階段的評估差異。各階段的模型架構、訓練參數、資料退化策略及權重載入方式皆記錄於對應的 Notebook 中。

由於 GPU 硬體、CUDA、PyTorch 版本及隨機運算等因素，重新訓練的結果可能存在些微數值差異。

若僅需重現最終 Kaggle Submission，可直接使用提供的 best_model.pt，依照第 7 節執行 TTA8 推論，無須重新訓練模型。
