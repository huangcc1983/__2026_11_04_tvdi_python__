# 機器學習特徵工程（Feature Engineering）教學與實戰指南

> 本文件以繁體中文撰寫，專有名詞附英文對照。範例可在專案環境（Python >= 3.12、`pandas>=3.1.2`、`scikit-learn>=1.9.1`）以 `uv run python` 直接執行。

---

## 目錄（Table of Contents, TOC）

- [1. 核心觀念與架構](#1-核心觀念與架構)
  - [1.1 特徵工程的定義](#11-特徵工程的定義)
  - [1.2 為什麼特徵工程關鍵：Garbage In, Garbage Out](#12-為什麼特徵工程關鍵garbage-in-garbage-out)
  - [1.3 在機器學習工作流中的位置](#13-在機器學習工作流中的位置)
  - [1.4 工作流程圖（Mermaid）](#14-工作流程圖mermaid)
- [2. 八大核心模組](#2-八大核心模組)
  - [2.1 EDA 資料體檢（Exploratory Data Analysis）](#21-eda-資料體檢exploratory-data-analysis)
  - [2.2 資料清理（Data Cleaning）](#22-資料清理data-cleaning)
  - [2.3 數值縮放（Feature Scaling）](#23-數值縮放feature-scaling)
  - [2.4 數值轉換與分箱（Transformation & Binning）](#24-數值轉換與分箱transformation--binning)
  - [2.5 類別編碼（Categorical Encoding）](#25-類別編碼categorical-encoding)
  - [2.6 特徵建構與衍生（Feature Construction & Derivation）](#26-特徵建構與衍生feature-construction--derivation)
  - [2.7 特徵選擇與降維（Feature Selection & Dimensionality Reduction）](#27-特徵選擇與降維feature-selection--dimensionality-reduction)
  - [2.8 防範資料外洩（Data Leakage Prevention）](#28-防範資料外洩data-leakage-prevention)
- [3. 端對端可執行範例（End-to-End Example）](#3-端對端可執行範例end-to-end-example)
- [4. 特徵工程快速決策表（Cheatsheet）](#4-特徵工程快速決策表cheatsheet)
- [5. 常見錯誤與上線前檢查清單（Checklist）](#5-常見錯誤與上線前檢查清單checklist)
- [6. 參考與延伸閱讀](#6-參考與延伸閱讀)

---

## 1. 核心觀念與架構

### 1.1 特徵工程的定義

**特徵工程（Feature Engineering）**是將原始資料（Raw Data）轉換為更能代表問題本質、且更適合模型學習的特徵（Features）的過程。它包含：

- **特徵擷取/建構（Feature Extraction / Construction）**：從原始欄位衍生新資訊（如比率、日期拆解）。
- **特徵轉換（Feature Transformation）**：改變資料尺度或分佈（如標準化、對數轉換）。
- **特徵選擇（Feature Selection）**：挑選對預測最有幫助的特徵子集。
- **特徵編碼（Feature Encoding）**：將類別或文字資訊轉為模型可計算的數值形式。

一句話總結：**特徵工程是把「資料」翻譯成「模型聽得懂、也學得好」的語言。**

### 1.2 為什麼特徵工程關鍵：Garbage In, Garbage Out

- **Garbage In, Garbage Out（垃圾進，垃圾出）**：模型的上限受資料品質限制。若輸入充滿錯誤、缺失、尺度混亂或資訊洩漏，再強的演算法也難以產生可靠結果。
- **模型學習的是模式，不是魔法**：演算法只能從你提供的特徵中尋找規律；特徵沒表達出關鍵訊號，模型就學不到。
- **實務影響通常大於換模型**：在許多專案中，良好的清理、編碼與特徵建構帶來的提升，往往超過單純更換更複雜的模型。
- **可解釋性與穩定性**：乾淨、一致的特徵管線（Pipeline）能降低上線後的錯誤與維護成本。

### 1.3 在機器學習工作流中的位置

特徵工程位於「資料取得」與「模型訓練」之間，是連接商業理解與演算法的橋樑。它不是一次性工作，而是隨著 EDA 發現與模型回饋持續迭代的循環。

**關鍵順序：先做 EDA 與確定性欄位檢查，再切分資料，最後才讓前處理學習統計量。** EDA 階段可以觀察分佈、缺失與異常，也可以依領域規則判別「目標外洩欄位（Target Leakage）」與「預測當下不可得的欄位（Feature Availability）」；但凡是需要從資料估計的參數（中位數、IQR 上下界、平均數、標準差、類別清單、編碼映射、RFE/PCA 的選擇或投影）都必須等切分完成後，只在訓練集上 `fit`。

典型流程：**問題定義 → 資料蒐集 → EDA 資料體檢與確定性欄位檢查 → 先切分資料（train_test_split）→ 訓練集分支 `fit_transform`（填補、離群值截斷、縮放、編碼、特徵選擇）／測試集分支「僅 transform」→ 模型訓練與評估 → 迭代／部署**。

### 1.4 工作流程圖（Mermaid）

```mermaid
flowchart TD
    A["原始資料 (Raw Data)"] --> B["EDA 資料體檢與確定性欄位檢查 (EDA & Feature Availability Check)"]
    B --> C["先切分資料 (train_test_split)"]
    C --> T["訓練集 (Training Set)"]
    C --> V["測試集 (Test Set)"]
    T --> D["fit_transform：填補、離群值截斷、縮放、編碼、特徵選擇"]
    V --> E["僅 transform：沿用訓練集學到的統計量與映射"]
    D --> F["模型訓練 (Model Training)"]
    E --> G["模型評估 (Evaluation)"]
    F --> G
    G --> H{"效果可接受?"}
    H -- "否" --> B
    H -- "是" --> I["部署與監控 (Deploy & Monitor)"]
```

> 重點：**切分資料後**，任何會「學習資料統計量」的步驟（如中位數填補、IQR 截斷邊界、標準化、編碼映射、RFE/PCA）都必須只在 training set 上 `fit`，再對 test set `transform`，避免資料外洩（Data Leakage）。交叉驗證（Cross-Validation）也要把前處理放進 Pipeline，讓每一折（Fold）各自在該折的訓練資料上 `fit`。

---

## 2. 八大核心模組

### 2.1 EDA 資料體檢（Exploratory Data Analysis）

#### 原理
**探索式資料分析（Exploratory Data Analysis, EDA）**是在建模前系統性觀察資料的結構、分佈、缺失與異常，以形成清理與特徵工程策略。EDA 的目標不是「畫圖而已」，而是回答：資料長什麼樣？哪裡髒？哪些欄位有潛力？

#### 常用指令與用途

| 指令 | 目的 | 觀察重點 |
|---|---|---|
| `df.shape` | 看資料維度 | 列數（樣本數）與欄數（特徵數）是否合理 |
| `df.info()` | 看欄位型別與非空值 | 型別是否正確（數字被當字串？）、缺失概況 |
| `df.dtypes` | 快速檢查每欄型別 | 類別/數值/日期是否需轉型 |
| `df.describe()` | 數值欄統計摘要 | 平均數、標準差、最小/最大值、四分位數，初步判斷離群值與尺度差異 |
| `df.isnull().sum()` | 各欄缺失值數量 | 缺失比例，決定刪除、填補或加缺失旗標 |

#### 適用時機
- 拿到資料的第一步（必做）。
- 每次特徵工程或清理後的回頭驗證。

#### 優缺點 / 注意事項
- **優點**：成本低、能快速避免方向錯誤；幫助發現型別錯誤、異常值、偏態分佈。
- **缺點**：僅靠摘要統計可能忽略多變量關係；需搭配視覺化（直方圖、箱型圖）更完整。
- **注意事項**：`describe()` 預設只看數值欄，可用 `df.describe(include="all")` 檢視類別欄；EDA 發現的統計量若要用於轉換，務必在切分後於訓練集計算。

#### 範例程式碼（EDA 體檢）

```python
import pandas as pd

df = pd.DataFrame({
    "年齡": [25, 32, None, 45, 28],
    "年消費額_元": [12000, 45000, 8000, 150000, 22000],
    "會員等級": ["一般", "金卡", "銀卡", "白金", "一般"],
    "所在縣市": ["台北市", "新北市", "台中市", "台北市", None],
})

print("=== shape ===")
print(df.shape)
print("\n=== info ===")
print(df.info())
print("\n=== dtypes ===")
print(df.dtypes)
print("\n=== describe ===")
print(df.describe())
print("\n=== missing values ===")
print(df.isnull().sum())
```

---

### 2.2 資料清理（Data Cleaning）

#### 2.2.1 缺失值處理（Missing Value Handling）

##### 原理
缺失值（Missing Values）會導致許多模型無法運算或產生偏誤。處理策略取決於缺失比例、缺失機制（完全隨機 MCAR / 隨機 MAR / 非隨機 MNAR）與欄位重要性。

##### 常見策略

| 策略 | 做法 | 適用時機 | 優點 | 缺點/風險 |
|---|---|---|---|---|
| 刪除列（Listwise Deletion） | `df.dropna()` | 缺失比例極低、資料量充足 | 簡單、不引入人工值 | 丟失資訊；缺失非隨機時造成偏誤 |
| 刪除欄（Drop Column） | 移除整欄 | 缺失比例過高（如 > 40%~60%）且欄位價值低 | 減少噪音 | 可能丟掉有用訊號 |
| 集中趨勢填補（Mean/Median/Mode） | 用平均數/中位數/眾數填補 | 快速基線；數值偏態時優先中位數 | 簡單快速 | 低估變異數、扭曲分佈 |
| `SimpleImputer` | sklearn 統一填補器 | 需納入 Pipeline、防止外洩 | 可放入 Pipeline、可用訓練集統計量一致轉換 | 仍是單一值填補，無法表達不確定性 |
| 缺失旗標（Missing Indicator） | 新增「是否缺失」欄位 | 缺失本身可能帶有訊號（如未填收入） | 保留「缺失」資訊 | 增加欄位維度 |

> **實務建議**：數值欄常用「中位數 + 缺失旗標」；類別欄常用「眾數」或獨立類別 `"Unknown"`。在 sklearn 中可用 `SimpleImputer(add_indicator=True)` 同時產生缺失旗標。

##### 範例（SimpleImputer + 缺失旗標）

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

X = pd.DataFrame({"年齡": [25, 32, np.nan, 45, 28, np.nan]})

imputer = SimpleImputer(strategy="median", add_indicator=True)
X_imputed = imputer.fit_transform(X)

print("填補後資料（第2欄為缺失旗標）:")
print(X_imputed)
print("學到的中位數:", imputer.statistics_)
```

#### 2.2.2 離群值處理（Outlier Handling）

##### 原理
離群值（Outliers）是遠離多數觀測的極端值，可能來自輸入錯誤、罕見事件或真實長尾分佈。離群值會拉動平均數、放大誤差，對線性模型與距離型模型影響尤其大。

##### 常見方法比較

| 方法 | 原理 | 適用時機 | 優點 | 缺點/風險 |
|---|---|---|---|---|
| IQR（四分位距） | 超出 `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` 視為離群 | 分佈不一定常態、穩健需求 | 對極端值不敏感、直觀 | 門檻固定（1.5 倍）不一定適合所有資料 |
| Z-score（標準分數） | `|z| > 3`（常見門檻）視為離群 | 近似常態分佈 | 有統計意義、易解釋 | 平均數/標準差本身受離群值影響；非常態時不可靠 |
| Clipping（截斷/設限） | 將超出上下界的值截斷到邊界 | 希望保留樣本但限制極端值影響 | 不丟資料、實作簡單 | 會改變原始值；邊界需合理設定 |

##### 範例（IQR 偵測與 Clipping）

```python
import pandas as pd

s = pd.Series([10, 12, 11, 13, 12, 11, 999])  # 999 為離群值
q1 = s.quantile(0.25)
q3 = s.quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

print(f"Q1={q1}, Q3={q3}, IQR={iqr}")
print(f"合理範圍: [{lower}, {upper}]")

# Clipping（截斷）
s_clipped = s.clip(lower=lower, upper=upper)
print("截斷後:", s_clipped.tolist())
```

##### 範例（Z-score 偵測）

**Z-score（標準分數）公式**：

\[
z = \frac{x - \mu}{\sigma}
\]

其中 `μ` 為平均數、`σ` 為標準差；常見規則是 `|z| > 3` 視為離群值。須注意：極端值本身會拉大 `μ` 與 `σ`，造成**掩蔽效應（Masking Effect）**，讓離群值自己的 z 被「沖淡」；因此非常態或含極端值時，IQR 通常比 Z-score 穩健。

```python
import pandas as pd

# 50 筆接近 10 的正常值 + 1 筆極端值 999
s = pd.Series([10, 11, 9, 10, 12, 11, 10, 9, 10, 11] * 5 + [999])
z = (s - s.mean()) / s.std(ddof=0)  # ddof=0 對應母體標準差 σ

result = pd.DataFrame({"value": s, "z_score": z.round(3), "is_outlier": z.abs() > 3})
print(result.tail(6))
print("\n平均數:", round(s.mean(), 3), "標準差:", round(s.std(ddof=0), 3))
print("Z-score 偵測到的離群值:", s[z.abs() > 3].tolist())
```

> **對照**：IQR 用中位數與四分位距，不易被極端值拉動；Z-score 用平均數與標準差，在近似常態且無極端污染時很好解釋，但被污染後可能反而漏抓。

> **注意**：離群值不一定是錯誤。若代表真實但罕見的高價客戶，貿然刪除會失去重要商業訊號；可優先考慮截斷或使用對離群值穩健的模型/縮放器（如 RobustScaler、樹模型）。更重要的是，截斷邊界也必須在切分後由訓練集學到，第 3 節示範的 `IQRClipper` 就是為此設計。

---

### 2.3 數值縮放（Feature Scaling）

#### 原理
數值縮放（Feature Scaling）將不同量級的數值特徵調整到可比較的尺度。**線性縮放不改變資料分佈的形狀**（相對位置、排序與偏態程度都不變），主要解決的是「量級差異（Scale Difference）」問題，而不是把偏態變成常態（那是 2.4 節轉換的任務）。

呼應上午課程的顧客資料，具體感受一下：`年齡` 大約 22~60，全距只有約 38；`年消費額_元` 大約 36,000~210,000，全距高達 174,000，兩者尺度相差數千倍。若在 KNN（K-Nearest Neighbors）的歐氏距離中直接計算，消費額多 1,000 元造成的距離貢獻，就等於年齡差了約 26 歲；年齡幾乎被消費額「壓過去」。在梯度下降（Gradient Descent）中，大尺度特徵也會讓對應係數的梯度特別大，收斂路徑被拉歪。`StandardScaler` 把兩欄都變成均值 0、標準差 1，正是讓模型「公平看待」每個特徵，而非改變資料本身的形狀。

#### 三種常見縮放器

| 縮放器 | 公式概念 | 輸出範圍/特性 | 適用時機 | 優點 | 缺點/風險 |
|---|---|---|---|---|---|
| `StandardScaler` | `(x - mean) / std` | 均值 0、標準差 1（無固定範圍） | 特徵近似常態、線性/梯度型模型 | 最通用；許多模型預設假設 | 對離群值敏感（平均數/標準差會被拉動） |
| `MinMaxScaler` | `(x - min) / (max - min)` | 通常壓到 `[0, 1]` | 需要固定範圍、影像像素、神經網路輸入 | 範圍直觀 | 對離群值極敏感（min/max 易被極端值支配） |
| `RobustScaler` | `(x - median) / IQR` | 以中位數與 IQR 為基準，無固定範圍 | 資料有離群值、分佈偏態 | 對離群值穩健 | 若資料無離群值，效果與 StandardScaler 差異不大 |

#### 適用模型對照

| 模型類型 | 是否需要縮放 | 原因 |
|---|---|---|
| 線性迴歸 / 羅吉斯迴歸（Linear / Logistic Regression） | **需要** | 梯度下降與係數大小受尺度影響 |
| 支援向量機（SVM） | **需要** | 基於距離/邊界計算，尺度差異會主導結果 |
| K 近鄰（KNN） | **需要** | 直接使用距離，量級大的特徵會壓過其他特徵 |
| K-Means / PCA | **需要** | 基於距離或變異數，需統一尺度 |
| 神經網路（Neural Network） | **通常需要** | 有助於梯度穩定與收斂 |
| 決策樹 / 隨機森林 / GBDT（XGBoost/LightGBM） | **通常不需要** | 樹模型以「切分門檻」分裂節點，對單調線性縮放不敏感 |

> **關鍵觀念**：縮放器要放進 Pipeline，並且只對訓練集 `fit`。樹模型不強制縮放，但若同一條 Pipeline 會比較多種模型，統一縮放通常無害且方便。

#### 範例

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

df = pd.DataFrame({
    "年齡": [25, 32, 45, 28, 100],          # 100 為可能離群值
    "年消費額_元": [12000, 45000, 8000, 150000, 22000],
})

for name, scaler in [
    ("StandardScaler", StandardScaler()),
    ("MinMaxScaler", MinMaxScaler()),
    ("RobustScaler", RobustScaler()),
]:
    scaled = scaler.fit_transform(df)
    print(f"\n{name}:\n{pd.DataFrame(scaled, columns=df.columns).round(3)}")
```

---

### 2.4 數值轉換與分箱（Transformation & Binning）

#### 2.4.1 偏態轉換（Skewness Transformation）

##### 原理
許多真實資料（如收入、消費額）呈現**右偏（Right-skewed）**分佈：大多數值偏小，少數極大值拉長尾巴。偏態會影響線性模型與統計假設。轉換目標是讓分佈更接近對稱（近似常態），降低極端值影響。

| 方法 | 做法 | 適用時機 | 優點 | 缺點/風險 |
|---|---|---|---|---|
| Log 轉換（`np.log1p`） | `log(1+x)`，可處理 0 | 右偏、正值資料（消費額、次數） | 簡單、可壓縮長尾 | 僅適用非負值；轉換後解釋需還原 |
| PowerTransformer（Yeo-Johnson） | 自動尋找冪次轉換 | 偏態且可能含 0 或負值 | 支援正負值（Yeo-Johnson）、可標準化 | 較黑盒；需 fit 在訓練集 |
| PowerTransformer（Box-Cox） | 經典冪次轉換 | 僅限嚴格正值 | 理論成熟 | 輸入必須 > 0 |

##### 範例

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

df = pd.DataFrame({"年消費額_元": [8000, 12000, 22000, 45000, 150000, 300000]})

# Log 轉換
df["消費額_log1p"] = np.log1p(df["年消費額_元"])

# PowerTransformer (Yeo-Johnson)
pt = PowerTransformer(method="yeo-johnson", standardize=True)
df["消費額_yeojohnson"] = pt.fit_transform(df[["年消費額_元"]])

print(df.round(3))
```

#### 2.4.2 分箱（Binning / Discretization）

##### 原理
分箱是將連續數值切分為離散區間（桶），把「數值」轉成「區間類別」。可用於降低噪音、捕捉非線性關係，或產生易解釋的規則。

| 方法 | pandas 函式 | 切分方式 | 適用時機 | 優點 | 缺點/風險 |
|---|---|---|---|---|---|
| 等寬分箱（Equal-width） | `pd.cut` | 每個箱子數值寬度相同 | 分佈均勻、想保留原始尺度意義 | 直觀易解釋 | 偏態資料下多數樣本擠在少數箱 |
| 等頻分箱（Equal-frequency） | `pd.qcut` | 每個箱子樣本數近似相同 | 偏態資料、希望各箱有足夠樣本 | 各箱樣本平衡 | 箱界不直觀；重複邊界需處理（`duplicates="drop"`） |

##### 範例

```python
import pandas as pd

age = pd.Series([18, 22, 25, 31, 35, 42, 55, 60])

# 等寬分箱：每 10 歲一組
age_cut = pd.cut(age, bins=[0, 20, 30, 40, 50, 100], right=False)
print("等寬分箱 pd.cut:")
print(age_cut)

# 等頻分箱：分成 4 組，每組樣本數接近
age_qcut = pd.qcut(age, q=4, duplicates="drop")
print("\n等頻分箱 pd.qcut:")
print(age_qcut)
```

> **注意**：分箱會損失細節資訊。若模型本身能學非線性（如樹模型），不一定需要手動分箱；分箱門檻應基於訓練集決定，避免外洩。

---

### 2.5 類別編碼（Categorical Encoding）

#### 原理
機器學習模型通常只能處理數值，因此必須將類別特徵（Categorical Features）轉為數值表示。編碼方式的選擇必須尊重類別的語意：**有序（Ordinal）**與**無序（Nominal）**不可混用同一種策略。

#### 方法總覽與比較

| 方法 | 適用類型 | 原理 | 優點 | 缺點/風險 |
|---|---|---|---|---|
| One-Hot Encoding（獨熱編碼） | 名目無序（Nominal） | 每個類別建立一個 0/1 欄位 | 不引入虛假大小關係 | 類別多時維度爆炸；需注意稀疏性 |
| Ordinal / 手動映射（Mapping） | 有序（Ordinal） | 依真實順序映射為整數（如 低<中<高） | 保留順序語意、維度不增加 | 順序必須由領域知識定義，不可亂排 |
| LabelEncoder | **主要用於目標變數 y** | 將標籤轉為 0..n-1 | 適合編碼 y | **不建議用於輸入特徵 X**：會製造不存在的大小關係；且依字元排序編碼可能與真實語意不符（字元排序陷阱） |
| Frequency Encoding（頻率編碼） | 高基數類別（High Cardinality） | 用類別出現頻率/比例取代 | 維度不增加、實作簡單 | 不同類別可能頻率相同而混淆；頻率需由訓練集計算 |
| Target Encoding（目標編碼） | 高基數類別 | 用該類別對應目標的統計值（如平均）取代 | 保留與目標的關聯、維度低 | **高外洩風險**，必須搭配交叉驗證/平滑（Smoothing）且只在訓練集計算 |

#### 2.5.1 One-Hot Encoding（名目無序）

- 適用：`所在縣市`、`顏色`、`付款方式` 等沒有大小順序的類別。
- sklearn 寫法：`OneHotEncoder(handle_unknown="ignore", sparse_output=False)`。
  - `sparse_output=False`：回傳密集陣列（NumPy array），方便與 pandas/DataFrame 整合。**不可使用已移除的 `sparse=False`**。
  - `handle_unknown="ignore"`：測試集遇到訓練時沒看過的類別時不報錯，會輸出全 0。

#### 2.5.2 Ordinal / 手動映射（有序）

- 適用：`會員等級`（一般 < 銀卡 < 金卡 < 白金）、教育程度等有明確順序的類別。
- 建議用 `OrdinalEncoder(categories=[...])` 明確指定順序，或用 `map()` 手動映射，避免模型誤解順序。

#### 2.5.3 LabelEncoder 的正確定位與字元排序陷阱

- **正確定位**：`LabelEncoder` 主要用於**目標變數 y**（例如把 `是/否` 轉成 `1/0`）。
- **不建議用於特徵 X**：它會把類別變成 0,1,2,...，模型可能誤以為 `2 > 1 > 0` 有距離意義。
- **字元排序陷阱**：`LabelEncoder` 依字母/Unicode 字元排序編碼，而不是依商業語意。例如中文 `["銅卡", "白金", "鑽石"]` 會按字元順序排出與真實會員層級不同的結果；英文 `["gold", "silver", "bronze"]` 會按字母排成 bronze/gold/silver，但真實順序是 bronze < silver < gold。因此有序特徵應使用手動指定順序的 `OrdinalEncoder`。

##### 範例（字元排序陷阱 vs 明確順序）

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

# 情境 A：中文會員等級（真實順序：銅卡 < 白金 < 鑽石）
levels = ["銅卡", "白金", "鑽石"]
le = LabelEncoder()
label_map = dict(zip(levels, le.fit_transform(levels)))
print("LabelEncoder（依字元排序）:", label_map)
# 常見結果：白金被排在最前面，與商業層級不一致

ord_enc = OrdinalEncoder(categories=[["銅卡", "白金", "鑽石"]])
ord_values = ord_enc.fit_transform(pd.DataFrame({"會員等級": levels})).ravel()
print("OrdinalEncoder（明確指定順序）:", dict(zip(levels, ord_values.astype(int))))

# 情境 B：英文金屬等級（真實順序：bronze < silver < gold）
levels_en = ["gold", "silver", "bronze"]
le_en = LabelEncoder()
print("LabelEncoder（英文依字母排序）:", dict(zip(levels_en, le_en.fit_transform(levels_en))))
ord_en = OrdinalEncoder(categories=[["bronze", "silver", "gold"]])
ord_en_values = ord_en.fit_transform(pd.DataFrame({"level": levels_en})).ravel()
print("OrdinalEncoder（英文明確順序）:", dict(zip(levels_en, ord_en_values.astype(int))))
```

#### 2.5.4 虛擬變數陷阱（Dummy Variable Trap）

- One-Hot 後若保留所有 k 個欄位，這 k 欄會線性相依（任一欄可由其他欄推得：`d_k = 1 - sum(d_1..d_{k-1})`）。
- 對線性模型（線性迴歸、羅吉斯迴歸）會造成**多重共線性（Multicollinearity）**，使係數不穩定。
- **解法**：
  - sklearn：`OneHotEncoder(drop="first", sparse_output=False)`（丟棄每個特徵的第一個類別作為基準）。
  - pandas：`pd.get_dummies(df, drop_first=True)`。
- **樹模型通常不受此陷阱影響**，可不丟棄；但丟棄也無妨，還能略減維度。

#### 2.5.5 高基數類別處理（High Cardinality）

當類別數量非常多（例如郵遞區號、商品 ID），One-Hot 會造成維度爆炸：

| 策略 | 概念 | 注意事項 |
|---|---|---|
| Frequency Encoding | 用該類別在訓練集出現的頻率（或次數）取代 | 頻率必須只從訓練集計算；不同類別可能撞頻率 |
| Target Encoding | 用該類別對應 y 的平均值（或平滑後統計量）取代 | **極易資料外洩**；必須用 out-of-fold / CV 方式計算，並做平滑（smoothing）避免小樣本類別過擬合 |
| 分組/降基數 | 將長尾小類別合併為 `Other` | 門檻需依訓練集決定 |

#### 範例

```python
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

df = pd.DataFrame({
    "會員等級": ["一般", "銀卡", "金卡", "白金", "銀卡"],
    "所在縣市": ["台北市", "新北市", "台中市", "台北市", "高雄市"],
})

# 有序編碼：手動指定順序
ordinal_enc = OrdinalEncoder(categories=[["一般", "銀卡", "金卡", "白金"]])
df["會員等級_序號"] = ordinal_enc.fit_transform(df[["會員等級"]])

# One-Hot：名目無序，drop='first' 避免虛擬變數陷阱
ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
city_ohe = ohe.fit_transform(df[["所在縣市"]])
city_cols = ohe.get_feature_names_out(["所在縣市"])
df_ohe = pd.DataFrame(city_ohe, columns=city_cols)

print("有序編碼結果:")
print(df[["會員等級", "會員等級_序號"]])
print("\nOne-Hot (drop='first') 結果:")
print(df_ohe)
print("\nOne-Hot 欄位:", list(city_cols))
```

---

### 2.6 特徵建構與衍生（Feature Construction & Derivation）

#### 原理
特徵建構（Feature Construction）是利用領域知識（Domain Knowledge）或數學組合，從現有欄位創造更有預測力的新特徵。好的衍生特徵能把「隱含關係」顯式化，讓模型更容易學到規律。

#### 常見類型

| 類型 | 範例 | 適用時機 | 優點 | 注意事項 |
|---|---|---|---|---|
| 領域特徵（比率/差值） | `平均客單價 = 年消費額 / 購買次數`、`消費年資比` | 有明確商業意義的組合 | 可解釋性強、常帶來顯著提升 | 分母為 0 要處理；避免洩漏目標資訊 |
| 交互特徵（Interaction） | `年齡 * 收入` | 兩特徵聯合作用影響目標 | 捕捉非加性關係 | 特徵數膨脹；需驗證是否真有幫助 |
| 多項式特徵（PolynomialFeatures） | `x1^2, x1*x2, x2^2` | 線性模型想捕捉非線性關係 | 讓線性模型表達彎曲邊界 | 維度爆炸、易過擬合；需搭配正則化 |
| 日期時間拆解 | 年/月/日/星期/小時/是否週末 | 時間資料 | 把時間訊號拆成可學習欄位 | 原始時間戳通常不可直接丟進模型 |
| 週期性編碼（sin/cos） | `sin(2π*hour/24), cos(2π*hour/24)` | 有循環性的時間（小時、月份、星期） | 保留「23點接近0點」的循環關係 | 需成對使用 sin 與 cos |

#### 範例：領域特徵 + 日期拆解 + 週期性編碼 + PolynomialFeatures

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

df = pd.DataFrame({
    "年消費額_元": [12000, 45000, 8000, 150000],
    "購買次數": [6, 15, 2, 30],
    "最近購買時間": pd.to_datetime(["2026-03-01 23:00", "2026-07-15 08:00", "2026-11-20 14:00", "2026-12-01 09:00"]),
})

# 1) 領域特徵：比率（注意分母不可為 0）
df["平均客單價"] = df["年消費額_元"] / df["購買次數"].replace(0, np.nan)

# 2) 日期時間拆解
df["購買月份"] = df["最近購買時間"].dt.month
df["購買星期"] = df["最近購買時間"].dt.dayofweek  # 0=Monday
df["購買小時"] = df["最近購買時間"].dt.hour
df["是否週末"] = df["購買星期"].isin([5, 6]).astype(int)

# 3) 週期性編碼：小時 23 與 0 應該很接近
df["小時_sin"] = np.sin(2 * np.pi * df["購買小時"] / 24)
df["小時_cos"] = np.cos(2 * np.pi * df["購買小時"] / 24)

print("衍生特徵結果:")
print(df[["平均客單價", "購買月份", "購買星期", "購買小時", "是否週末", "小時_sin", "小時_cos"]].round(3))

# 4) PolynomialFeatures（交互/多項式）
X = df[["年消費額_元", "購買次數"]]
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)
print("\nPolynomialFeatures 欄位:", poly.get_feature_names_out(["年消費額_元", "購買次數"]))
print(X_poly)
```

> **注意**：`PolynomialFeatures` 會快速膨脹維度（欄位多時尤其嚴重），建議搭配正則化（如 Ridge/Lasso）並透過交叉驗證確認效益。

---

### 2.7 特徵選擇與降維（Feature Selection & Dimensionality Reduction）

#### 原理
不是特徵越多越好。無關或冗餘特徵會增加噪音、延長訓練時間、提高過擬合（Overfitting）風險。**特徵選擇（Feature Selection）**保留原始特徵中的子集；**降維（Dimensionality Reduction）**則將特徵投影/組合成較低維的新表示。

#### 方法比較

| 類別 | 方法 | 原理 | 適用時機 | 優點 | 缺點/風險 |
|---|---|---|---|---|---|
| Filter（過濾法） | 相關係數、卡方檢定、互資訊 | 依統計指標與目標的關聯排序篩選，與模型無關 | 特徵很多、先快速篩掉明顯無關者 | 快、簡單、可擴充 | 忽略特徵間交互作用；單變量視角 |
| Wrapper（包裝法） | RFE（Recursive Feature Elimination） | 反覆訓練模型、移除最不重要特徵 | 中小型特徵集、想要針對特定模型挑特徵 | 考慮模型表現與特徵組合 | 計算成本高；可能過擬合選擇結果 |
| Embedded（嵌入法） | Lasso（L1 正則化）、樹模型重要性 | 特徵選擇內建在模型訓練過程中 | 想兼顧效能與成本 | 平衡效率與效果 | 受模型假設影響；共線特徵下重要性可能分散 |
| 降維（Projection） | PCA（Principal Component Analysis） | 找到保留最大變異的正交主成分 | 高維連續數值、視覺化、去共線 | 去除冗餘、降低維度 | 成分不可直接解釋；PCA 必須只在訓練集 fit |

#### 補充說明
- **Lasso（L1）**：會把部分係數壓成 0，天然具備特徵選擇效果；適合線性關係明顯且希望稀疏解的情境。
- **樹模型 Feature Importance**：依特徵對不純度下降（Impurity Decrease）或排列重要性（Permutation Importance）評估。注意高度相關特徵的重要性可能被稀釋。
- **PCA**：是無監督（Unsupervised）方法，不看目標 y；使用前通常需先標準化。降維後的主成分是原特徵的線性組合，可讀性較差。

#### 範例

```python
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# Wrapper: RFE
rfe = RFE(estimator=LogisticRegression(max_iter=500), n_features_to_select=2)
rfe.fit(X, y)
print("RFE 選擇結果:")
print(pd.Series(rfe.support_, index=X.columns))

# PCA（先標準化）
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("\nPCA 解釋變異比例:", pca.explained_variance_ratio_.round(4))
print("PCA 後形狀:", X_pca.shape)
```

---

### 2.8 防範資料外洩（Data Leakage Prevention）

#### 原理
**資料外洩（Data Leakage）**是指模型在訓練或前處理時，不小心取得了「預測當下不應該知道」的資訊，導致離線評估分數虛高、上線後表現崩壞。這是實務中最常見、也最致命的錯誤之一。

#### 常見外洩來源

| 外洩類型 | 例子 | 為什麼會外洩 | 正確做法 |
|---|---|---|---|
| 前處理外洩 | 先對全資料做標準化/填補，再切分 | 測試集的統計量（平均數、分佈）被用來訓練 | 先 `train_test_split`，再在訓練集 `fit` |
| 目標外洩（Target Leakage） | 用「是否核貸成功」相關欄位預測「是否違約」 | 特徵包含了目標發生後才知道的資訊 | 嚴格檢查特徵產生時間點 |
| 時序外洩（Temporal Leakage） | 用未來資料預測過去 | 時間順序被打亂 | 依時間切分（Time-based split），不可隨機洗牌 |
| 編碼外洩 | Target Encoding 用全資料計算類別平均目標值 | 測試集目標資訊滲入特徵 | 使用 out-of-fold 編碼或只用訓練集統計 |

#### 黃金法則

1. **先切分，再前處理**：`train_test_split` 之後，所有 `fit` 只能在訓練集上執行。
2. **訓練集用 `fit_transform`，測試集只用 `transform`**。
3. **用 `Pipeline` / `ColumnTransformer` 封裝**：把前處理與模型綁成一條管線，避免手動步驟出錯，也確保交叉驗證時每一折（Fold）都正確隔離。
4. **交叉驗證要包在 Pipeline 外層**：使用 `cross_val_score(pipeline, X, y)`，而不是先轉換再交叉驗證。

#### 正確架構示意

```text
原始資料
  -> train_test_split
      -> 訓練集 X_train, y_train
      -> 測試集  X_test,  y_test

Pipeline.fit(X_train, y_train)      # 只在訓練集學習統計量並訓練模型
Pipeline.predict(X_test)            # 測試集只做 transform + predict
```

#### 範例（Pipeline 防外洩骨架）

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),  # fit 只看訓練集
    ("scaler", StandardScaler()),                    # fit 只看訓練集
    ("model", LogisticRegression()),
])

# pipe.fit(X_train, y_train)    # 正確：只用訓練集
# pipe.predict(X_test)          # 正確：測試集僅 transform
```

> **禁止做法**：`scaler.fit(X)`（對全資料 fit）再切分，或在訓練前先用全資料算出填補值/編碼映射。這些都會造成外洩。

--- 

## 3. 端對端可執行範例（End-to-End Example）

以下範例呼應上午課程的顧客消費資料概念，包含 `年齡`、`年消費額_元`、`會員等級`、`所在縣市` 等欄位，並**刻意加入缺失值與離群值**，示範從原始資料到模型評估的完整流程。

**流程重點**：模擬資料 → EDA 體檢 → 離群值截斷（示範）→ `train_test_split` → `ColumnTransformer`（數值/有序/無序分流）→ `Pipeline` → 訓練與評估。

> 可直接存成 `.py` 或在互動環境執行（無外部檔案相依性）。

```python
"""
端對端特徵工程範例：顧客高消費預測
- 環境：Python >= 3.12, pandas>=3.1.2, scikit-learn>=1.9.1
- 執行：uv run python this_script.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier


def build_sample_data(random_state: int = 42) -> pd.DataFrame:
    """建立模擬顧客消費資料（含缺失值與離群值），無外部檔案相依。"""
    rng = np.random.default_rng(random_state)
    n = 240

    cities = np.array(["台北市", "新北市", "台中市", "高雄市", "台南市"])
    levels = np.array(["一般", "銀卡", "金卡", "白金"])

    df = pd.DataFrame(
        {
            "年齡": rng.integers(18, 70, size=n).astype(float),
            "年消費額_元": rng.normal(loc=50000, scale=20000, size=n).round(0),
            "會員等級": rng.choice(levels, size=n, p=[0.45, 0.30, 0.18, 0.07]),
            "所在縣市": rng.choice(cities, size=n, p=[0.35, 0.25, 0.18, 0.12, 0.10]),
            "最近購買天數": rng.integers(1, 365, size=n).astype(float),
            "造訪次數": rng.integers(1, 60, size=n).astype(float),
        }
    )

    # 讓資料更合理：消費額與會員等級/造訪次數略相關
    level_bonus = df["會員等級"].map({"一般": 0, "銀卡": 8000, "金卡": 20000, "白金": 40000}).to_numpy()
    df["年消費額_元"] = (df["年消費額_元"] + level_bonus + df["造訪次數"] * 300).clip(lower=1000)

    # 刻意加入缺失值（模擬真實情境）
    for col, frac in [("年齡", 0.08), ("年消費額_元", 0.05), ("會員等級", 0.05), ("所在縣市", 0.04), ("最近購買天數", 0.06)]:
        missing_idx = rng.choice(df.index, size=int(n * frac), replace=False)
        df.loc[missing_idx, col] = np.nan

    # 刻意加入離群值
    outlier_idx = rng.choice(df.index, size=5, replace=False)
    df.loc[outlier_idx, "年消費額_元"] = [500000, 620000, -3000, 800000, 550000]
    df.loc[outlier_idx[:2], "年齡"] = [120, 5]  # 不合理年齡

    # 目標：高消費（以年消費額_元中位數作為門檻，1=高消費）
    # 注意：目標由消費額衍生，僅作教學示範；實務上應避免用構成目標的欄位當特徵。
    spend_median = df["年消費額_元"].median()
    df["高消費"] = (df["年消費額_元"].fillna(spend_median) >= spend_median).astype(int)

    return df


def clip_outliers_iqr(series: pd.Series, factor: float = 1.5) -> pd.Series:
    """以 IQR 進行 clipping（截斷），保留樣本但限制極端值。"""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return series.clip(lower=lower, upper=upper)


def main() -> None:
    df = build_sample_data(random_state=42)

    # =========================
    # 1) EDA 資料體檢
    # =========================
    print("=" * 60)
    print("[1] EDA 資料體檢")
    print("=" * 60)
    print("shape:", df.shape)
    print("\ndtypes:\n", df.dtypes)
    print("\ninfo:")
    df.info()
    print("\ndescribe:\n", df.describe().round(2))
    print("\nmissing values:\n", df.isnull().sum())

    # =========================
    # 2) 基本清理（示範）
    # =========================
    # 將不合理年齡視為缺失（後續由 imputer 處理）
    df.loc[(df["年齡"] < 15) | (df["年齡"] > 100), "年齡"] = np.nan

    # 對數值欄做 IQR clipping（示範離群值處理）
    # 注意：實務上應在切分後、僅用訓練集統計量計算邊界；此處為簡化示範。
    # 下方 Pipeline 仍會示範正確的「訓練集 fit / 測試集 transform」模式。
    for col in ["年消費額_元", "最近購買天數", "造訪次數"]:
        df[col] = clip_outliers_iqr(df[col])

    # =========================
    # 3) 定義特徵與目標，並先切分（防止資料外洩）
    # =========================
    # 為避免目標外洩，本範例不把「年消費額_元」放入特徵（因目標由它衍生）
    feature_cols = ["年齡", "會員等級", "所在縣市", "最近購買天數", "造訪次數"]
    target_col = "高消費"

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,  # 分層抽樣，維持類別比例
    )

    print("\n" + "=" * 60)
    print("[2] 切分資料（train_test_split）")
    print("=" * 60)
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train 分佈:\n", y_train.value_counts(normalize=True).round(3).to_dict())

    # =========================
    # 4) 建立 ColumnTransformer + Pipeline
    # =========================
    numeric_features = ["年齡", "最近購買天數", "造訪次數"]
    ordinal_features = ["會員等級"]
    nominal_features = ["所在縣市"]

    # 數值管線：中位數填補（含缺失旗標）+ 標準化
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )

    # 有序類別管線：眾數填補 + 明確順序編碼
    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[["一般", "銀卡", "金卡", "白金"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    # 無序類別管線：眾數填補 + One-Hot（drop='first' 避免虛擬變數陷阱）
    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,  # 注意：不可用已移除的 sparse=False
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("ord", ordinal_pipeline, ordinal_features),
            ("nom", nominal_pipeline, nominal_features),
        ],
        remainder="drop",  # 未指定欄位丟棄（也可改為 'passthrough'）
        verbose_feature_names_out=False,
    )

    # 完整模型管線：前處理 + 分類模型
    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    # =========================
    # 5) 訓練（fit 只在訓練集）與評估（測試集僅 transform/predict）
    # =========================
    model.fit(X_train, y_train)  # 只用訓練集學習
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 60)
    print("[3] 模型評估（測試集）")
    print("=" * 60)
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("F1-score:", round(f1_score(y_test, y_pred), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, y_proba), 4))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))

    # =========================
    # 6) 顯示前處理後的特徵名稱（確認編碼結果）
    # =========================
    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    print("=" * 60)
    print("[4] 前處理後特徵名稱")
    print("=" * 60)
    print(feature_names)
    print("特徵總數:", len(feature_names))

    # 額外示範：查看前 5 筆轉換後的結果（僅 transform）
    X_test_transformed = model.named_steps["preprocess"].transform(X_test[:5])
    transformed_df = pd.DataFrame(X_test_transformed, columns=feature_names)
    print("\n轉換後前 5 筆（測試集 transform）:")
    print(transformed_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
```

### 執行方式

```bash
# 在專案根目錄下執行（假設已存為 demo_feature_engineering.py）
uv run python demo_feature_engineering.py
```

> 若要直接驗證本文件中的程式碼，可將上方程式碼區塊複製為 `.py` 檔執行。程式不依賴任何外部 CSV/Excel 檔案，資料於程式內建生成。

### 這段範例示範了哪些重點

- **EDA 體檢**：`shape` / `info` / `dtypes` / `describe` / `isnull().sum()`。
- **資料清理**：不合理值處理、IQR clipping、缺失值由 `SimpleImputer` 處理（含 `add_indicator=True` 缺失旗標）。
- **防止外洩**：先 `train_test_split`，再由 Pipeline 在訓練集 `fit`。
- **欄位分流**：`ColumnTransformer` 將數值、有序類別、無序類別分別處理。
- **正確編碼**：
  - 有序：`OrdinalEncoder(categories=[["一般","銀卡","金卡","白金"]])` 明確指定順序。
  - 無序：`OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)`。
- **可評估**：輸出 Accuracy / F1 / ROC AUC / Confusion Matrix / Classification Report。

--- 

## 4. 特徵工程快速決策表（Cheatsheet）

| 情境 | 建議做法 | 工具/方法 | 注意事項 |
|---|---|---|---|
| 剛拿到資料 | 先做 EDA | `shape/info/dtypes/describe/isnull().sum()` | 先看再動手，不要直接建模 |
| 數值缺失少量 | 中位數填補 | `SimpleImputer(strategy="median")` | 偏態分佈優先用中位數而非平均數 |
| 缺失本身有意義 | 加缺失旗標 | `SimpleImputer(add_indicator=True)` | 可與填補同時使用 |
| 類別缺失 | 眾數或 `"Unknown"` | `SimpleImputer(strategy="most_frequent")` | `"Unknown"` 可保留缺失語意 |
| 有極端離群值 | 截斷或穩健縮放 | IQR clipping / `RobustScaler` | 先確認是否為真實商業訊號 |
| 距離型/梯度型模型 | 標準化或縮放 | `StandardScaler` / `MinMaxScaler` | 必須放在 Pipeline 內 |
| 樹模型（RF/XGBoost） | 通常不縮放 | 保留原尺度 | 縮放不會壞，但非必要 |
| 右偏長尾（消費額） | 對數/冪次轉換 | `np.log1p` / `PowerTransformer` | `log1p` 適合非負值；Box-Cox 要求 > 0 |
| 連續值要分群 | 分箱 | `pd.cut`（等寬）/ `pd.qcut`（等頻） | 門檻用訓練集決定 |
| 無序類別 | One-Hot | `OneHotEncoder(sparse_output=False, handle_unknown="ignore")` | 線性模型考慮 `drop="first"` |
| 有序類別 | 手動映射/Ordinal | `OrdinalEncoder(categories=[...])` | 必須明確指定順序，不可依字母排序 |
| 目標變數 y 編碼 | LabelEncoder | `LabelEncoder()` | 僅適合 y；不要拿來編碼 X |
| 高基數類別 | 頻率/目標編碼/分組 | Frequency / Target Encoding | Target Encoding 要防外洩（CV + 平滑） |
| 想捕捉非線性 | 多項式/交互特徵 | `PolynomialFeatures` | 維度膨脹，搭配正則化 |
| 時間欄位 | 拆解 + 週期編碼 | `dt.month/hour` + sin/cos | 週期特徵用 sin/cos 保留循環性 |
| 特徵太多 | 篩選或降維 | RFE / Lasso / PCA | PCA 需標準化且只在訓練集 fit |
| 任何前處理 | 防外洩 | `train_test_split` + `Pipeline` | **訓練集 fit，測試集 transform** |

---

## 5. 常見錯誤與上線前檢查清單（Checklist）

### 5.1 常見錯誤（Common Pitfalls）

| 錯誤 | 後果 | 正確做法 |
|---|---|---|
| 先對全資料做 scaling/imputation 再切分 | 資料外洩，評估分數虛高 | 先 `train_test_split`，再放入 Pipeline |
| 用 `LabelEncoder` 編碼無序特徵 X | 模型誤學到不存在的大小關係 | 無序用 One-Hot，有序用明確順序的 OrdinalEncoder |
| 用字母排序誤當有序編碼 | 語意順序錯誤（如 bronze/gold/silver） | 手動指定 `categories` 順序 |
| 忘記處理測試集的新類別（unseen categories） | 上線報錯 | `OneHotEncoder(handle_unknown="ignore")` |
| One-Hot 後線性模型未處理共線 | 虛擬變數陷阱，係數不穩定 | `drop="first"` 或使用正則化 |
| 對樹模型硬做不必要的複雜縮放/分箱 | 增加複雜度但效益有限 | 先建立簡單基線，再評估是否需要 |
| 用未來資訊當特徵 | 時序外洩，上線失效 | 依時間切分並檢查特徵可得性（Feature Availability） |
| 目標編碼時用全資料平均 | 嚴重外洩 | Out-of-fold / CV target encoding + smoothing |
| 只看 Accuracy | 不平衡資料下誤判模型品質 | 同時看 F1、ROC AUC、Confusion Matrix |
| 把測試集拿來反覆調參 | 測試集變成隱性訓練集 | 使用驗證集（Validation）或交叉驗證（Cross-Validation） |

### 5.2 上線前檢查清單（Pre-deployment Checklist）

- [ ] **資料體檢完成**：已確認 `shape`、`dtypes`、缺失比例、異常值範圍。
- [ ] **目標定義清楚**：目標欄位無外洩，特徵在預測當下可取得。
- [ ] **切分正確**：已先 `train_test_split`（或時間切分）；測試集未參與任何 `fit`。
- [ ] **管線封裝**：前處理與模型已封裝在 `ColumnTransformer` + `Pipeline`。
- [ ] **缺失值策略明確**：每個欄位的填補方式有依據，必要時加入缺失旗標。
- [ ] **離群值策略明確**：辨識方法（IQR/Z-score）與處理方式（clip/drop/保留）已記錄。
- [ ] **縮放策略符合模型**：距離/梯度型模型已縮放；樹模型可不縮放。
- [ ] **編碼策略正確**：無序用 One-Hot、有序用手動順序；`LabelEncoder` 僅用於 y。
- [ ] **新類別可處理**：`handle_unknown="ignore"` 或有未知類別 fallback。
- [ ] **無資料外洩**：統計量、編碼映射、分箱邊界皆來自訓練集。
- [ ] **評估指標合適**：除 Accuracy 外，依任務使用 F1/ROC AUC/MAE/RMSE 等。
- [ ] **可重現（Reproducible）**：設定 `random_state`，記錄套件版本與資料來源。
- [ ] **程式可執行**：範例/流程可在乾淨環境以 `uv run python` 成功跑通。
- [ ] **模型與特徵可追蹤**：保存前處理器、模型物件與特徵名稱清單。

---

## 6. 參考與延伸閱讀

- scikit-learn 官方文件：Preprocessing data、ColumnTransformer、Pipeline、Impute
- pandas 官方文件：`cut`、`qcut`、`get_dummies`、缺失值處理
- 經典觀念：Garbage In, Garbage Out；Data Leakage；Dummy Variable Trap
- 建議下一步：
  - 練習將本文件的 Pipeline 加入 `cross_val_score` 做交叉驗證。
  - 嘗試加入 `PowerTransformer` 與 `PolynomialFeatures` 比較效果。
  - 使用真實資料集（如 Kaggle Titanic / House Prices）實作完整特徵工程流程。
