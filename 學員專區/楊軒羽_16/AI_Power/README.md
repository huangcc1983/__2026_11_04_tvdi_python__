# 專案名稱：**AI Power**
# Monorepo 架構指南

本專案為整合多項 Web 與 AI 應用的 **Monorepo**，透過 **Docker Compose 雙檔分離架構**（Production / Development）、**Profile 服務隔離**、中央 **Nginx 反向代理閘道** 與 **Cloudflare Tunnel** 進行統一編排與部署。

---

## 系統架構與服務總覽

### 流量與依賴架構

```mermaid
flowchart LR
    Client["External / Local Client"] --> CF["cloudflared (Cloudflare Tunnel)"]
    Client -->|":80 / :443"| GW["gateway (Nginx)"]
    CF --> GW

    GW -->|"shenyang.win / portfolio.local"| PF["portfolio (:3000)"]
    GW -->|"ai-platform.shenyang.win / ai-platform.local"| AIPF["ai-platform-frontend (:3000)"]
    GW -->|"ai-platform.*/api/"| AIPB["ai-platform-backend (:8000)"]
    GW -->|"ai-dashboard.shenyang.win / ai-dashboard.local"| AIDB_F["ai-dashboard-frontend (:3000)"]
    GW -->|"ai-dashboard.*/api/"| AIDB_B["ai-dashboard-backend (:8000)"]

    AIPF -.->|"Server Proxy"| AIPB
    AIPB -->|"Local LLM"| OLL["ollama (:11434)"]
```

### 服務矩陣

| 服務 / 專案 | Profile | 正式公開網址 | 技術棧 | 說明 |
| :--- | :--- | :--- | :--- | :--- |
| **`portfolio`** | `portfolio` | https://shenyang.win | Next.js 16 (React 19), Tailwind CSS v4, Supabase, Resend | 個人作品集與聯絡入口網站 |
| **`ai-platform`** | `ai-platform` | https://ai-platform.shenyang.win | Next.js 16 + FastAPI, Supabase (Auth / Postgres), Gemini, Ollama | AI 工作區（多模型對話、RAG、提示詞庫、JWT / Google / 訪客驗證） |
| **`ollama`** | `ai-platform` | *(內部服務)* | Ollama (`qwen2.5:3b` 預設) | 本機 LLM 推論引擎，供 `ai-platform-backend` 呼叫 |
| **`ai-dashboard`** | `ai-dashboard` | https://ai-dashboard.shenyang.win | Next.js 16 (`pnpm`) + FastAPI, scikit-learn, OpenAI / Anthropic | AI 客戶流失預測與營運遙測儀表板 |
| **`gateway`** | *(預設啟動)* | — | Nginx | 中央反向代理，負責網域分流、WebSocket 升級與 SSE 串流轉發 |
| **`cloudflared`** | *(預設啟動)* | — | Cloudflare Tunnel | 安全內網穿透對外入口（無需暴露實體主機連接埠） |

---

## 目錄結構

```text
AI_Power/
├── docker-compose.yml          # 基礎生產環境編排（Standalone、Healthcheck、無開發埠映射）
├── docker-compose.dev.yml      # 本機開發補丁（程式碼掛載 Hot-Reload、127.0.0.1 開發埠）
├── nginx.conf                  # 中央 Nginx 反向代理與子網域路由設定
├── .env                        # 全局環境變數（TUNNEL_TOKEN、OLLAMA_CHAT_MODEL 等）
├── .gitattributes              # 強制 *.sh / Dockerfile* / *.yml / nginx.conf 使用 LF 換行
├── docker/ollama/              # Ollama 客製映像與啟動腳本
├── supabase/                   # 本機 Supabase CLI 設定
├── portfolio/                  # 主作品集專案 (Next.js)
├── ai-platform/                # AI 平台專案 (frontend/ + backend/ + supabase/ + .env.example)
└── ai-dashboard/               # AI 儀表板專案 (frontend/ + backend/)
```

---

## 環境準備與變數設定

### 前置需求
- **Docker Engine / Docker Desktop**（含 Docker Compose v2）
- 若需操作本機資料庫遷移，需安裝 **Supabase CLI**

### 環境變數檔案
啟動前請確認以下 `.env` 檔案已就緒（皆已納入 `.gitignore`，請勿提交至版本庫）：

1. **根目錄 `.env`**：設定 `TUNNEL_TOKEN`（Cloudflare Tunnel），可選 `OLLAMA_CHAT_MODEL`（預設 `qwen2.5:3b`）、`OLLAMA_HOST_PORT`（預設 `11434`）。
2. **`portfolio/.env`**：Supabase 與 Resend 等作品集所需變數。
3. **`ai-platform/.env`**：請複製 `ai-platform/.env.example` 並填入實際值：
   - **建置期變數**（Next.js 會在 `docker build` 階段內嵌）：`NEXT_PUBLIC_SUPABASE_URL`、`NEXT_PUBLIC_SUPABASE_ANON_KEY`、`NEXT_PUBLIC_GOOGLE_CLIENT_ID`、`NEXT_PUBLIC_API_BASE_URL`。
   - **執行期變數**：`DATABASE_URL`（Docker 內請使用 Supabase **Session pooler** 連線字串，避免純 IPv6 直連問題）、`SUPABASE_JWKS_URL`、`SUPABASE_JWT_ISSUER`、`APP_JWT_SECRET`（至少 32 字元隨機密鑰）、`GEMINI_API_KEY`、`CORS_ALLOWED_ORIGINS`。
4. **`ai-dashboard/.env`**：後端 LLM API 金鑰與相關設定。

---

## 本機開發指南

開發模式需同時載入 `docker-compose.yml` 與 `docker-compose.dev.yml`，並透過 `--profile` 指定欲啟動的服務群組。

### 啟動服務

```bash
# 啟動所有服務（含熱重載與本機開發埠）
docker compose -f docker-compose.yml -f docker-compose.dev.yml --profile "*" up --build -d

# 僅啟動特定專案（可替換為 portfolio / ai-platform / ai-dashboard）
docker compose -f docker-compose.yml -f docker-compose.dev.yml --profile ai-platform up --build -d
```

### 開發端點對照表

所有開發埠皆僅綁定 `127.0.0.1`：

| 專案 | 前端直連網址 | 後端 API 文件 (Swagger) | Nginx 本機網域（需設定 `hosts`） |
| :--- | :--- | :--- | :--- |
| **`portfolio`** | `http://localhost:3000` | N/A | `http://portfolio.local` |
| **`ai-platform`** | `http://localhost:3001` | `http://localhost:8000/docs` | `http://ai-platform.local` |
| **`ai-dashboard`** | `http://localhost:3002` | `http://localhost:8002/docs` | `http://ai-dashboard.local` |

### 常用開發維運指令

```bash
# 查看即時日誌
docker compose -f docker-compose.yml -f docker-compose.dev.yml --profile "*" logs -f

# 停止並移除開發容器與孤兒網路
docker compose -f docker-compose.yml -f docker-compose.dev.yml --profile "*" down --remove-orphans

# 修改 Dockerfile 後強制無快取重建
docker compose -f docker-compose.yml -f docker-compose.dev.yml --profile "*" build --no-cache
```

---

## 正式環境部署

正式部署**不可載入 `docker-compose.dev.yml`**，且須同時傳入 `.env` 與 `ai-platform/.env`，確保 Next.js 建置期可正確讀取 `NEXT_PUBLIC_*` 變數：

```bash
# 若先前曾執行過開發模式，請先清除開發容器
docker compose -f docker-compose.yml -f docker-compose.dev.yml --profile "*" down --remove-orphans

# 建置並啟動正式環境
docker compose --env-file .env --env-file ai-platform/.env --profile "*" up --build -d
```

### 正式環境維運指令

```bash
# 僅驗證映像檔建置
docker compose --env-file .env --env-file ai-platform/.env --profile "*" build

# 檢查各服務與 Healthcheck 狀態
docker compose --profile "*" ps

# 檢視中央 Nginx 閘道器日誌
docker compose --profile "*" logs -f gateway

# 停止所有服務
docker compose --profile "*" down --remove-orphans
```

> **啟動順序**：各服務皆透過 `healthcheck` 串接依賴：`ollama` → `ai-platform-backend` → `ai-platform-frontend`；`ai-dashboard-backend` → `ai-dashboard-frontend`。首次啟動 `ollama` 時會在背景拉取 `OLLAMA_CHAT_MODEL`，需稍候片刻。

---

## 重要架構規範與疑難排解

- **為何 `docker compose up -d` 沒有啟動應用服務？**
  所有應用服務皆設有 `profiles` 隔離，執行時必須加上 `--profile "*"` 或指定單一 profile（如 `--profile portfolio`）。
- **`.local` 網域無法連線**
  請確認本機 `hosts`（Windows：`C:\Windows\System32\drivers\etc\hosts`；Linux/macOS：`/etc/hosts`）已加入：
  `127.0.0.1 portfolio.local ai-platform.local ai-dashboard.local`
- **Windows 環境下 Ollama 出現 `exec /entrypoint.sh: no such file or directory`**
  此為 CRLF 換行問題。專案已於 `.gitattributes` 強制相關腳本使用 LF，若仍發生請執行 `git add --renormalize .` 後執行 `docker compose build --no-cache ollama`。
- **`ai-platform` 認證與重設密碼設定**
  - **登入驗證**：前後端必須指向同一個 Supabase 專案（檢查 `NEXT_PUBLIC_SUPABASE_URL`、`SUPABASE_JWKS_URL`、`SUPABASE_JWT_ISSUER` 與 `DATABASE_URL`）。
  - **忘記密碼（OTP 驗證碼流程）**：請至 Supabase Dashboard → **Authentication → Email Templates → Reset Password**，將範本改為顯示 `{{ .Token }}`；並於 **URL Configuration → Redirect URLs** 加入實際前端來源網址。
  - **訪客登入**：由後端以 `APP_JWT_SECRET` 簽發系統 JWT（預設 12 小時有效），所有訪客共用展示帳號資料，請勿存放敏感資訊。
  - **提示詞庫限制**：前後端皆限制最多儲存 10 筆，超過時後端回傳 HTTP `409`。
- **靜態資源授權**
  `ai-platform/frontend/public/bg-light.jpg` 與 `bg-dark.jpg` 採用 Unsplash 授權，可免費商用。
