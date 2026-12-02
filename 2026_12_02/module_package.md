# Python 模組與套件（Module & Package）

## 學習目標

完成本單元後，你將能夠：

1. 說明模組（module）與套件（package）的差別。
2. 使用 `import`、`from ... import` 與 `as` 匯入程式。
3. 了解 `if __name__ == "__main__":` 的用途。
4. 使用標準函式庫的常用模組。
5. 建立自己的套件，並正確匯入套件內的模組。
6. 排除常見的匯入錯誤。

---

## 1. 什麼是模組

**模組就是一個 `.py` 檔案。** 把程式寫在獨立的檔案裡，就能在其他程式中重複使用。

建立 `calculator.py`：

```python
# calculator.py
def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

PI = 3.14159
```

建立 `main.py` 來使用它：

```python
# main.py
import calculator

print(calculator.add(3, 5))   # 8
print(calculator.PI)          # 3.14159
```

> 注意：`calculator.py` 與 `main.py` 要放在同一個資料夾，Python 才找得到它。

---

## 2. 匯入方式

### 2.1 `import` 整個模組

```python
import calculator

print(calculator.subtract(10, 4))   # 6
```

使用時要加上模組名稱作為前綴，例如 `calculator.add`。

### 2.2 `from ... import` 指定名稱

```python
from calculator import add, PI

print(add(1, 2))   # 3
print(PI)          # 3.14159
```

使用時可以直接寫 `add`，不需要 `calculator.` 前綴。

### 2.3 `as` 設定別名

```python
import calculator as calc
print(calc.subtract(10, 4))   # 6

from calculator import add as plus
print(plus(2, 3))             # 5
```

### 2.4 三種寫法比較

| 寫法 | 範例 | 特點 |
|------|------|------|
| `import 模組` | `import calculator` | 名稱清楚，來源一目了然 |
| `from 模組 import 名稱` | `from calculator import add` | 寫法簡短 |
| `import 模組 as 別名` | `import calculator as calc` | 模組名稱太長時使用 |

> 不建議使用 `from calculator import *`，因為無法看出名稱來自哪裡，也可能和其他名稱衝突。

---

## 3. `if __name__ == "__main__":`

每個模組都有一個內建變數 `__name__`：

- 直接執行該檔案時，`__name__` 的值是 `"__main__"`。
- 被其他檔案 `import` 時，`__name__` 的值是模組名稱。

在 `calculator.py` 加入測試程式：

```python
# calculator.py
def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

if __name__ == "__main__":
    print("直接執行 calculator.py 時才會看到這行")
    print(add(10, 20))   # 30
```

- 執行 `python calculator.py`：會顯示上面兩行輸出。
- 執行 `python main.py`（內容為 `import calculator`）：不會顯示這兩行。

這個寫法常用來放「測試或示範程式」，讓模組被匯入時不會自動執行這些程式。

---

## 4. 標準函式庫

Python 內建許多模組，安裝好 Python 後就能直接使用，不需要額外安裝。

### 4.1 `math`：數學運算

```python
import math

print(math.sqrt(16))     # 4.0
print(math.pi)           # 3.141592653589793
print(math.floor(3.7))   # 3
```

### 4.2 `random`：隨機數

```python
import random

print(random.randint(1, 6))                  # 1 到 6 之間的隨機整數
print(random.choice(["剪刀", "石頭", "布"]))  # 隨機選一個
```

每次執行的結果可能不同。

### 4.3 `datetime`：日期與時間

```python
from datetime import date, timedelta

today = date.today()
print(today)                       # 今天的日期
print(today + timedelta(days=7))   # 七天後的日期
```

---

## 5. 什麼是套件

**套件是包含多個模組的資料夾。** 資料夾中放一個 `__init__.py` 檔案，即可讓 Python 把它當成套件來使用。

> Python 3.3 之後，沒有 `__init__.py` 的資料夾也能匯入，但建議每個套件都保留這個檔案。

以下是一個範例結構：

```
utils/
├── __init__.py
├── number.py
└── text.py
```

`utils/number.py`：

```python
def add(a, b):
    return a + b

def multiply(a, b):
    return a * b
```

`utils/text.py`：

```python
def shout(message):
    return message.upper() + "!"
```

`utils/__init__.py` 可以是空白檔案。

在 `utils` 資料夾的上一層建立 `main.py`，使用這個套件：

```python
# main.py
from utils.number import add
from utils import text

print(add(2, 3))              # 5
print(text.shout("hello"))    # HELLO!
```

也可以使用 `import` 整個模組：

```python
import utils.number

print(utils.number.multiply(4, 5))   # 20
```

---

## 6. 絕對匯入與相對匯入

### 6.1 絕對匯入

從最上層的套件名稱開始寫完整路徑，例如 `from utils.number import add`。

### 6.2 相對匯入

在套件內部，可以用 `.` 表示「目前所在的套件」。

新增 `utils/report.py`：

```python
# utils/report.py
from .number import add

def total_message(a, b):
    return f"總和是 {add(a, b)}"
```

在 `main.py` 中使用：

```python
from utils.report import total_message

print(total_message(7, 8))   # 總和是 15
```

> 相對匯入只能在套件內部使用。如果直接執行 `python utils/report.py`，會出現 `ImportError`。應該從套件的上一層執行 `main.py`。

---

## 7. `__all__`：控制 `import *` 的匯出內容

`__all__` 是一個列表，用來指定使用 `from 模組 import *` 時會匯入哪些名稱。

修改 `utils/number.py`：

```python
__all__ = ["add"]

def add(a, b):
    return a + b

def multiply(a, b):
    return a * b
```

使用 `import *` 的結果：

```python
from utils.number import *

print(add(1, 2))        # 3，正確
print(multiply(2, 3))   # NameError：multiply 不在 __all__ 中
```

`multiply` 仍然可以用 `import utils.number` 或 `from utils.number import multiply` 取得，`__all__` 只影響 `import *`。

---

## 8. 模組搜尋路徑（簡介）

執行 `import` 時，Python 會依照 `sys.path` 這個列表的順序搜尋模組。可以用下面的程式查看：

```python
import sys

for path in sys.path:
    print(path)
```

執行程式時，`sys.path` 的第一個位置通常是該程式所在的資料夾，因此同一資料夾中的 `.py` 檔案可以直接被匯入。

> 不要把自己的檔案取名為標準函式庫的名稱，例如 `random.py`、`math.py`、`datetime.py`。否則 Python 會優先匯入你的檔案，導致標準函式庫無法正常使用。

---

## 9. 常見錯誤

### 9.1 `ModuleNotFoundError: No module named 'xxx'`

常見原因與解決方式：

- 檔名拼錯，或大小寫不一致。
- 執行程式時的工作資料夾不對，請確認終端機目前所在位置。
- 模組檔案不在 `sys.path` 所包含的位置。
- 自己的檔案名稱與標準函式庫衝突（參考第 8 節）。

### 9.2 `ImportError: attempted relative import with no known parent package`

直接執行了套件內含有相對匯入的檔案。應從套件外部執行主程式，例如 `python main.py`。

### 9.3 循環匯入（Circular Import）

若 `a.py` 匯入 `b.py`，同時 `b.py` 又匯入 `a.py`，可能會造成錯誤。

解決方式：將兩者共用的功能移到第三個模組，讓它們都去匯入那個模組，而不是互相匯入。

---

## 10. 小結

- **模組**：一個 `.py` 檔案，用 `import` 匯入使用。
- **套件**：包含多個模組的資料夾，通常會有 `__init__.py`。
- **匯入方式**：`import 模組`、`from 模組 import 名稱`、`import 模組 as 別名`。
- **`__name__ == "__main__"`**：區分「直接執行」與「被匯入」。
- **標準函式庫**：`math`、`random`、`datetime` 等，安裝 Python 後即可使用。
- **匯入路徑**：絕對匯入從套件名稱開始；相對匯入使用 `.`，只能在套件內使用。
- **常見錯誤**：`ModuleNotFoundError`、相對匯入錯誤、循環匯入。
