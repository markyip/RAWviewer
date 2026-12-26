<p align="center">
  <img src="icons/appicon-master.png" alt="RAWviewer" width="256">
</p>

<h1 align="center">RAWviewer</h1>

<p align="center"><strong>瀏覽、篩選、評分數千張 RAW 相片——快速、私密、完全在你的電腦上完成。</strong></p>

<p align="center">
  <img src="docs/images/hero-gallery.jpg" alt="RAWviewer 圖庫檢視——RAW 資料夾以齊行網格顯示" width="900">
</p>

<p align="center">
  <a href="https://github.com/markyip/RAWviewer/releases/latest"><strong>⬇&nbsp; 下載 Windows 版</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/markyip/RAWviewer/releases/latest"><strong>⬇&nbsp; 下載 macOS 版</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/markyip/RAWviewer/releases/latest"><strong>⬇&nbsp; 下載 Linux 版</strong></a>
</p>

<p align="center">免費 · 開放原始碼（MIT）· 離線運作——除非你主動分享，相片都留在你的電腦</p>

<p align="center">
  <img src="https://img.shields.io/github/v/release/markyip/RAWviewer?style=flat-square&labelColor=2b2925&color=96897a&label=版本" alt="最新版本">
  <img src="https://img.shields.io/github/downloads/markyip/RAWviewer/total?style=flat-square&labelColor=2b2925&color=d9691e&label=下載次數" alt="總下載次數">
  <img src="https://img.shields.io/badge/授權-MIT-96897a?style=flat-square&labelColor=2b2925" alt="授權：MIT">
  <a href="https://www.buymeacoffee.com/markyip">
    <img src="https://img.shields.io/badge/請我喝咖啡-☕-d9a441?style=flat-square&labelColor=2b2925" alt="Buy Me a Coffee">
  </a>
</p>

**Language / 語言：** [English](README.md) · [繁體中文](README.zh-TW.md)

---

## 它能做什麼

- **以拍攝的速度瀏覽。** 開啟一個 RAW 資料夾，用方向鍵全螢幕翻閱——不必匯入、沒有目錄庫、無需等待。
- **用手指篩片，不用滑鼠。** **1–5** 給留下的照片打星、**↓** 移至淘汰資料夾、**0** 清除星級、**C** 讓相似的幾張並排比較並同步縮放。
- **秒速找到任何相片。** 點擊圖庫頂部半透明懸浮**搜尋膠囊**，輸入地點（`tokyo`）、相機（`sony`）、日期（`2024`）、人物（`person:Alice`）、閉眼篩選（`has:blink`／`no:blink`）或日常描述（`sunset on beach`）——也可在自動展開的**智慧篩選抽屜**直接點擊偵測到的**人物頭像**、**地點**、**自訂模型標籤**與快速篩選。拖曳圖庫捲軸時會顯示目前位置的拍攝日期。
- **顯影而不動原始檔。** 按 **E** 開啟 Adjust 面板，它浮在相片上，讓畫面保持最大：曝光、白平衡、顏色分級、裁切、Dodge & Burn、修復筆刷、底片負片、LUT，以及 Lightroom 等級的局部遮罩（筆刷、線性／放射漸層、亮度／色彩範圍、AI 主體／天空／景深／點擊選取，與 0 MB **人臉／人像遮罩**）。所有編輯寫入 XMP sidecar，RAW 檔永遠保持原樣。

<p align="center">
  <img src="docs/images/single-view.jpg" alt="全螢幕單張檢視，含底片列與星級評分" width="900">
  <br><em>全螢幕瀏覽：底片列與星級評分</em>
</p>

<p align="center">
  <img src="docs/images/adjust.jpg" alt="Adjust 面板與前後對比分割檢視——直方圖、色調滑桿與曲線在相片旁" width="900">
  <br><em>Adjust 面板（前後對比分割）：非破壞顯影，寫入 XMP</em>
</p>

## 4.0 新功能

**4.0** 以**單一版本**取代 Standard 與 Plus，帶來全新 Adjust 面板、局部遮罩、快得多的 RAW 編輯、AI 助理協助，並在 Windows 與 macOS 之外新增 **Linux** 版。完整變更說明：[`RELEASE_NOTES.zh-TW.md`](RELEASE_NOTES.zh-TW.md)。

主要亮點：

- **RAW 編輯快得多** — 在 Adjust 開啟 RAW 相片快 2 至 4 倍，Nikon 無損壓縮檔不到 0.1 秒即可開啟，Fujifilm X-Trans 相片的全尺寸處理約快 4 倍（以 M1 Mac 測量）。
- **AI 助理** — **分享給 AI 代理**與**工具 → 用 AI 編修此資料夾…** 可讓 Claude Code、Gemini CLI 或 Cursor 以 RAWviewer 的工具調整相片，**還原 AI 編修**可一次還原整個資料夾。見 [`docs/MCP.md`](docs/MCP.md) 與[你的相片只屬於你](#你的相片只屬於你)。
- **包含子資料夾** — **檔案 → 包含子資料夾** 會把資料夾與其中各層資料夾的相片一起顯示。
- **全新 Adjust 面板** — 從一排圖示挑選工具，一次只顯示一項：光線、色彩／白平衡、色調曲線、色彩混合、顏色分級、細節、效果、變形、局部、遮罩、外觀與常用。面板浮在相片上，可以拖曳；點一下亮起的圖示會收合到只剩圖示，再點任何圖示就會展開。圖示欄底部有還原與重做按鈕。遮罩以預覽圖顯示，點一下即可編輯。在 **設定 → 一般 → Adjust 面板** 可切換「圖示，浮在相片上」（預設）、「圖示，在相片旁」與「傳統清單」。
- **更多編輯工具** — 顏色分級、點顏色、紋理與顆粒；**底片負片**（把翻拍的負片轉成正片並去除橘色色偏）；裁切建議（三分法、黃金比例、置中）；畫線校正的**參考線校正**；**尋找灰塵**；為同一張相片儲存多個具名**版本**；**常用**（把你選的滑桿集中在一處）；一鍵**遠景霧**、**近景打光**與**遠景打光**；外觀支援 `.cube`、`.3dl` 與 HaldCLUT `.png`；並可把編輯設定複製貼到整批圖庫選取。
- **Lightroom 等級局部遮罩系統** — 遮罩分頁以 **`Overlay (O)`** 顯示或隱藏彩色疊加，右鍵 Overlay 可選 5 種疊色，遮罩樹**滑鼠懸停即時預覽（Hover-to-Peek）**、明確 **`+ Add`／`− Subtract`／`∩ Intersect`** 元件合成流程、互動式**線性與放射漸層工具**（支援 XMP 持久化）、雙環筆刷游標與按住 **`Alt`/`Option`** 暫時切換繪製↔擦除、**主強度滑桿（Amount `0–200%`）**、**複製並反轉遮罩**、**重設遮罩滑桿**、跨照片**複製／貼上遮罩**、**復原＋重做（`Ctrl/Cmd+Z`／`Ctrl/Cmd+Shift+Z`）**，以及放大時 `Space`＋拖曳平移。
- **AI 遮罩、人臉／人像遮罩與閉眼偵測** — **macOS Apple Vision** 即時多主體挑選器（約 25 ms、0 MB 下載）與**人臉／人像遮罩**（透過 76 點人臉關鍵點一鍵建立 `臉部肌膚`、`眼睛`、`眉毛`、`嘴唇`、`牙齒`、`整張臉` 遮罩，macOS 0 MB，其他平台自動回退 OpenCV）、**Depth Anything V2 Small** 景深遮罩、**MobileSAM 點擊選取＋負向點擊（右鍵／`Alt+點擊`）**、零額外空間 **Guided Filter 邊緣吸附**，以及旋轉不變的**眨眼／閉眼偵測**（連拍清晰度排序自動優先張眼銳利幀、`Tools → Scan Folder for Blinks / Closed Eyes…`、掃描後在圖庫縮圖顯示閉眼標記、`has:blink`／`no:blink` 搜尋）。
- **圖庫頂部半透明懸浮搜尋、智慧篩選抽屜與捲動日期** — 常駐圖庫上方中央的細長半透明**搜尋膠囊**，聚焦時平滑展開為動態**智慧篩選抽屜**（一鍵 **Scan Faces in Folder**、圓形人物頭像晶片、GPS 地點標籤、自訂模型標籤與快速篩選）；拖曳圖庫捲軸時顯示拍攝日期，以及 60 fps 暗房微動畫按鈕回饋。
- **單一整合版、App 內設定與自訂 ONNX 模型（相容 SkySpotter）** — 將 Standard（Lite）與 Plus 合併為**單一 `RAWviewer`**，**設定視窗（`Cmd+,`／`Ctrl+,`）**分為五頁：一般、圖庫與工作流程、記憶體與儲存、**AI 與模型**、**相機**。可逐項開關內建 AI 功能（*語意搜尋*、*人臉與人物*、*AI 遮罩*、*AI 匯出增強*）並一鍵移除已下載模型（含 MobileCLIP）。**設定 → 相機**保存 ColorChecker 機身描述檔。支援匯入自訂 **ONNX 分類模型**（`.onnx`、含 `labels.txt`/`config.json` 資料夾或 `.zip`，例如 [SkySpotter](https://github.com/markyip/SkySpotter)），提供可選 Stage-1 對焦偏向主體裁切、逐模型開關（預設手動觸發）、搜尋整合與**魔術棒（`✦`）**自動分類歸檔至 `<Label>/` 子資料夾（同步搬移 `.xmp` sidecar）。
- **計算攝影合成、動態補償 HDR 與鏡頭畸變** — **對焦疊加**（純 OpenCV Guided Filter、16-bit 暗部清晰度）、**HDR 合成**新增**動態補償去鬼影**（DIS 光流＋殘影抑制）、**全景拼接**（球面／柱面／平面）、**HDR 全景**即時微調對話框、**lensfunpy** 畸變比對＋手動畸變、變形鏡頭反壓平，以及完整**點陣顯影**（JPEG／TIFF／WebP／PNG／BMP + XMP）。ColorChecker 校正放在**設定 → 相機**。
- **Adjust、圖庫與解碼後續修正** — 在 2,113 張的資料夾中跳到別處後，圖庫約 0.35 秒就填滿（原為 2.2 秒），連續捲動的停頓也大幅減少。Adjust 面板在最小寬度與淺色外觀下仍可操作。旋轉後的 RAW 編輯底圖會先壓成連續記憶體，直幅 settle 較穩。膠卷與比較在 UI 執行緒只讀記憶體快取。回到圖庫會取消尚未完成的閒置全解析解碼。24 GB 以上機器會多留 Adjust 底圖與 unpack mosaic，方便 A↔B 來回。語意搜尋在 macOS 已走 Core ML；主體遮罩已由 Apple Vision 使用 Neural Engine。即時 Adjust 維持 CPU，讓預覽與匯出一致。
- **Rust 混合運算核心（`rust/rawviewer_core`）＋LibRaw 202611** — 45 MP 全解析度 CPU RAW 解碼**快約 5.9×**（`397 ms → 67.5 ms`）、半解析度**快約 4.9×**、16-bit TIFF 匯出**快約 1.9×**、8-bit 抖動編碼**快約 4.7×**、峰值中介記憶體**降低約 40×**，並透過 LibRaw 202611 原生解碼 **Nikon HE/HE\*** 及支援 `nefx`/`crn`。
- **分享、純 Qt 地圖、MCP 即時重載與篩片工具** — 升級版 **macOS 分享**（AirDrop JPEG＋RAW、訊息、自動偵測 WhatsApp／LINE／Signal／Telegram／WeChat）、純 Qt 互動地圖與**相簿地點地圖（`Shift+M`）**、**具名人物**分群（`Shift+P`＋`person:<name>`）、RAW+JPEG 成對、**AI 2× 放大強度滑桿（0–100%）**、Headless **MCP 伺服器**（`src/rawviewer_mcp/`）即時重載 XMP、**App 內語言切換**（`English`／`繁體中文`／`日本語`）、**真實 RAW 感光元件直方圖**、**對焦峰值（`V`）**、**快速 ±1 EV 檢查**與 **SHA-256 記憶卡匯入（`Ctrl+Shift+I`）**。

其餘後續規劃見[展望](#展望)。生成式編輯仍暫緩。

---

## 開始使用

### Windows

1. 從 [Releases](https://github.com/markyip/RAWviewer/releases/latest) 下載 **`RAWviewer_Setup.exe`**。
2. 完成安裝精靈——RAWviewer 現已整合為**單一版本**，所有 AI 功能皆可在 **設定 → AI 與模型**（`Ctrl+,`）中個別開關或移除模型。詳見下方[單一 RAWviewer 與模組化 AI 模型](#單一-rawviewer-與模組化-ai-模型)。
3. **從舊版升級？** 可選擇勾選安裝精靈中的 **Clear existing cache**。可啟用較快的搜尋／索引預設，**不會**刪除相片或 XMP。
4. 從桌面捷徑啟動 **RAWviewer**。

常見相片格式會自動加入**開啟方式**。隨時可從「設定 → 應用程式」解除安裝。之後若要清快取，可執行安裝目錄內與 `RAWviewer.exe` 同層的 **`clear_cache.bat`**。

### macOS（15 Sequoia 或更新）

1. 從 [Releases](https://github.com/markyip/RAWviewer/releases/latest) 下載單一整合版 **`RAWviewer`** macOS zip，雙擊解壓。
2. 開啟**終端機**（Spotlight 搜尋「終端機」），輸入 `cd `（含一個空格），把解壓出的資料夾拖進終端機視窗，按 Return。
3. 執行安裝腳本，依序點擊兩個對話框（**Install**、**Open**）：

```bash
bash install_macos_app.sh
```

4. **升級？** 建議清一次快取，讓搜尋／索引使用較新、較快的預設（不會刪除相片或 XMP）：
   - 雙擊 **Clear Cache.command**（若被阻擋：右鍵 → 打開 → 打開），或
   - 在終端機執行：`bash clear_macos_cache.sh`

RAWviewer 會複製到「應用程式」資料夾。這個一次性的終端機步驟是讓 macOS 信任這個 App——之後就和一般 App 一樣直接開啟。要移除時請使用 zip 內的 **`Uninstall RAWviewer.command`**（只丟垃圾桶會殘留快取檔）。完整步驟見壓縮檔內的 **Start Here.txt**。

### Linux（64 位元 Intel 與 AMD）

1. 從 [Releases](https://github.com/markyip/RAWviewer/releases/latest) 下載 **`RAWviewer-<版本>-linux-x86_64.tar.gz`** 並解壓。需要 Ubuntu 22.04、Debian 12、Fedora 36 或更新版本。
2. 在終端機進入解壓出的資料夾，執行 `bash install.sh`。只為你自己安裝，不需要管理員密碼。
3. 從應用程式選單開啟 **RAWviewer**。

想先試用而不安裝，可直接執行解壓資料夾內的 `RAWviewer/RAWviewer`。要移除時執行 `bash ~/.local/opt/RAWviewer/uninstall.sh`。

**按需下載 AI 模型：** 內建 AI 模型只在你啟用對應功能（或在 **設定 → AI 與模型** 點擊下載）時才從網路下載一次，之後完全離線運作；不需要的模型可隨時關閉並從磁碟刪除。

### 上手的前十分鐘

開啟任何相片資料夾（拖進視窗，或雙擊一張相片），然後：

| 按鍵 | 動作 |
|-----|--------|
| **← / →** | 上一張 / 下一張 |
| **空白鍵** 或雙擊 | 符合視窗 ↔ 100% 縮放 |
| **0–5** | 星級評分（0 清除；底部星星亦可；寫入 XMP 與快取） |
| **↓** | 移至淘汰（Discard）資料夾 |
| **C** | 並排比較選取的相片 |
| **V** | 切換對焦峰值（青色銳利邊緣高亮） |
| **[ / ] / \\** | 單張快速 ±1 EV 曝光檢查（`\` 重設；僅瀏覽預覽） |
| **E** | 開啟 Adjust（顯影）面板 |
| **Esc** | 取消滴管 / 關閉 Adjust / 返回圖庫 |

篩片流程就是這樣。以下內容都是選讀。

<details>
<summary><strong>所有瀏覽與圖庫快捷鍵</strong></summary>

開啟資料夾（選單、拖放，或雙擊相片）。在**圖庫**中捲動；點擊縮圖進入全螢幕檢視。**大型資料夾**（數千張）會待拍攝時間排序完成後才顯示 **Gallery** 按鈕，確保縮圖為拍攝順序；中繼資料已快取時排序瞬間完成。圖庫底部的**大小滑桿**可調整縮圖尺寸。

| 按鍵 | 動作 |
|-----|--------|
| **空白鍵** / **雙擊** | 切換「符合視窗」/ 100% 縮放 |
| **捏合** / **Ctrl+捲動** | 放大 / 縮小 |
| **←** / **→** | 上一張 / 下一張 |
| **滑鼠滾輪** | 上一張 / 下一張（單張檢視、符合模式） |
| **0–5** | 星級評分（**0** 清除；單張檢視底部星星亦可） |
| **↓** | 移至 Discard 資料夾（單張或圖庫選取項目） |
| **Delete** | 刪除影像 |
| **Esc** | 圖庫：清除選取 → 離開篩選 · 單張：取消滴管 → 關閉 Adjust → 返回圖庫 |
| **Ctrl/Cmd+點擊** | 圖庫：切換選取 |
| **Shift+點擊** | 圖庫：範圍選取（可見順序） |
| **↑** | 圖庫：向上捲動 · 比較模式：提升候選 |
| **C** | 切換比較模式（需選取多張；Adjust 開啟時為前後分割比對） |
| **E** | 顯示 / 隱藏 **Adjust** 面板 |
| **G** | 切換構圖輔助線 |
| **H** | 顯示 / 隱藏直方圖（**雙擊**卡片切換 **RAW 12-EV 感光元件直方圖**） |
| **J** | 切換高光 / 陰影裁切疊圖 |
| **V** | 切換**對焦峰值**疊圖（單張與比較模式） |
| **[ / ] / \\** | 單張快速 **±1 EV** 曝光檢查（`\` 重設；僅瀏覽預覽） |
| **P** | 切換 RAW 復原預覽——LibRaw Reconstruct + 局部修飾（RAW/DNG，僅本工作階段；僅符合模式）。不是 Adjust 的 Highlights／Shadows 滑桿。 |
| **F** | 顯示 / 隱藏對焦疊圖（支援的檔案） |
| **M** | 顯示 / 隱藏 GPS 地圖疊圖（單張檢視、含 GPS 相片） |
| **Ctrl+Shift+I** | **File → Ingest from Card…**（SHA-256 驗證記憶卡匯入） |

**圖庫星級篩選：** 用底部**星星**只顯示 ≥ N★ 的相片。

**連拍分組**為選用且**預設關閉**（至少 **3** 張）。可用 **File → Rank Burst by Sharpness** 依對焦框／中央清晰度自動選出最銳利的一張作為封面。

**單張檢視工作流程切換：** 在**內嵌 JPEG（快速）**與 **RAW（高品質）**間切換。**復原預覽（P）**使用 Reconstruct + 局部修飾來判斷極端對比，**不是** Highlights／Shadows 滑桿（滑桿在場景線性空間壓縮／提升亮度，無法把完全過曝的 (1,1,1) 高光色相救回來）。

**分享：** 底部 **Share / Open** 按鈕（AirDrop JPEG／RAW、訊息、WhatsApp／LINE／Signal／Telegram／WeChat 已套用編輯 JPEG 分享、複製相片、Share to AI Agent），或將圖庫 / 底片列縮圖拖出。

</details>

<details>
<summary><strong>比較模式快捷鍵</strong></summary>

* **← / →** — 上一張 / 下一張候選
* **↑** — 將候選（右側）提升為已選（左側）
* **↓** — 拒絕候選並移至 Discard（Shift+↓ 拒絕選取範圍）
* **Delete** — 將候選刪至資源回收筒 / 垃圾桶（Shift+Delete 刪除選取範圍）
* **空白鍵** — 同步切換兩側縮放（開啟 **F** 對焦框後：左右各自縮放至該張對焦點）
* **F** — 顯示 / 隱藏兩側對焦疊圖
* **J** — 兩側曝光裁切疊圖
* **G** — 兩側構圖格線
* **C** / **Esc** — 離開比較模式

</details>

<details>
<summary><strong>Adjust（顯影）快捷鍵</strong></summary>

Adjust 面板開啟時（**E**）：

| 按鍵 | 動作 |
|-----|--------|
| **E** / **Esc** | 關閉 Adjust（返回瀏覽模式） |
| **D** / **B** / **X** / **H** | 按住並掃過即可塗 **Dodge**／**Burn**／**Eraser**／**Heal**。放開即收起工具 |
| **P** | **開啟遮罩時：** 塗入選取遮罩（**X** 為擦除；按住 **Alt/Option** 暫時切換繪製↔擦除）。瀏覽（關閉 Adjust）時 **P** 仍是 Reconstruct *預覽*——Auto 不會把它烤進去 |
| **O** | 顯示或隱藏遮罩疊色（右鍵 Overlay 選擇顏色）；**I** 反轉遮罩 |
| **雙指捲動** | 筆刷啟用時調整 **Brush Size**（**Ctrl+捲動**仍為縮放） |
| **←** / **→** | 微調目前焦點滑桿（無焦點時則上一張／下一張） |
| **Ctrl/Cmd+Z** / **Ctrl/Cmd+Shift+Z** | 還原／重做上一步編輯或遮罩操作（每張相片最多 50 步，結束程式後清除；Windows 也可用 **Ctrl+Y**，或按圖示欄底部的箭頭） |
| **空白鍵**／**雙擊** | 符合視窗／100% 縮放 |
| **J**／**G**／**F** | 裁切疊圖／構圖輔助線／對焦疊圖（與瀏覽相同） |

**面板操作：** 點圖示顯示該工具，點亮起的圖示則收合面板；收合時，進行中的裁切或筆刷會繼續。拖曳標題列或圖示欄可移動浮動面板。圖示欄底部的按鈕可將面板移到視窗另一側，或放在相片旁。相片較寬時，浮動面板可能蓋住右側的裁切角：可收合、拖曳或換邊。想用原本的捲動清單？到 **設定 → 一般 → Adjust 面板** 選擇 **傳統清單**。

說明：**Effect Strength** 僅套用於 Dodge/Burn；Heal 使用 **Size**／**Flow**，inpaint 一律滿強度。瀏覽專用鍵（**M**、**P**、直方圖 **H**）在 Adjust 開啟時不適用——此時 **H** 改為啟用 Heal。預設編輯結果在 Adjust 面板內呈現、瀏覽顯示原始像素；所有編輯寫入 RAW 旁的 XMP sidecar。

</details>

<details>
<summary><strong>搜尋——如何找到相片</strong></summary>

開啟圖庫搜尋，以空格分隔關鍵字。**多數情況不需要特殊語法**——地點、相機、鏡頭、檔名，或 `2024`／`2024-05` 這類日期直接輸入即可。需要指定欄位或比較數值時再用 `key:value`。

| 類型 | 範例 |
|------|------|
| 地點 | `tokyo` · `Taipei` · `hong kong` · `city:tokyo` · `country:jp` |
| 相機 / 鏡頭 | `sony` · `canon` · `70-200` · `camera:canon` · `lens:70-200` |
| 檔名 | `_dsc` · `IMG_1234` · `filename:_dsc` |
| 日期 | `2024` · `2024-05` · `date:2024-05` |
| ISO / 年份（比較） | `iso<=800` · `iso under 800` · `year>=2024` |
| 格式 | `format:raw` · `format:jpeg` · `format:cr3` |
| GPS / 人臉 / 閉眼 | `has:gps` · `has:face` · `no:face` · `person:Alice` · `has:blink` · `no:blink` |
| 自由文字 + 自訂標籤 | `jet takeoff camera:sony iso<800` *（AI 語意搜尋＋匯入的自訂模型標籤）* |

地名搜尋可離線使用：內建逾 10 萬筆城市與地標資料庫，會在背景索引時把相片的 GPS 解析成可搜尋的地名。

點擊圖庫上方半透明**搜尋膠囊**可展開**智慧篩選抽屜**，動態顯示偵測到的**人物頭像**（附一鍵 **Scan Faces in Folder**）、**地點標籤**、**自訂模型標籤**與快速篩選。於 **設定 → AI 與模型** 啟用時，語意與人臉索引會在背景執行；切換資料夾時會自動取消舊資料夾索引。

</details>

---

## 單一 RAWviewer 與模組化 AI 模型

從 **4.0** 起，原本的 **Standard（Lite）** 與 **Plus** 已合併為**單一 `RAWviewer`**。不需重裝即可切換功能：開啟 **設定 → AI 與模型**（`Cmd+,`／`Ctrl+,`），即可逐項開關 AI 模組，並隨時刪除不需要的模型權重釋放磁碟空間。

| 模組（可於設定自由開關） | 解鎖功能 | 儲存空間／後端 |
|---|---|---|
| **核心檢視、篩片與顯影** *（常駐）* | 圖庫、捲動日期、並排比較、星級、GPS 地圖、中繼資料搜尋、Lightroom 與人臉／人像遮罩（macOS 0 MB）、合成與匯出 | 內建 · Rust + CPU Fast RAW |
| **語意搜尋（Semantic Search）** | 以日常文字找相片（`sunset on beach`） | MobileCLIP ONNX（約 150 MB，可移除） |
| **人臉偵測與人物（Face & People）** | 人物分群（`Shift+P`）、`person:<name>`、搜尋抽屜人物頭像、閉眼偵測 | Apple Vision（macOS 0 MB）／ONNX + YuNet |
| **AI 遮罩（AI Masks）** | 主體、天空、景深（Depth Anything V2 Small）、點擊選取（MobileSAM） | Apple Vision（macOS 0 MB 主體）＋按需 ONNX |
| **AI 匯出增強（AI Export Enhance）** | SCUNet AI 降噪＋Real-ESRGAN 2× 放大（含 0–100% 強度滑桿） | 按需 ONNX（約 100 MB+，可移除） |
| **自訂 ONNX 模型** | 匯入 `.onnx`／模型資料夾／`.zip` 分類器（如 [SkySpotter](https://github.com/markyip/SkySpotter)）；預設手動觸發＋**魔術棒（`✦`）**自動歸檔至 `<Label>/` 資料夾 | 使用者管理於 `~/.rawviewer/custom_models/` |

**不需安裝 PyTorch。** 所有內建與自訂 AI 模型皆透過 ONNX Runtime（macOS Core ML、Windows DirectML／CPU、Linux CPU）或 macOS 原生 Apple Vision 離線執行。Windows CUDA 建置仍保留選用的 NVIDIA CuPy GPU demosaic（單張 HQ demosaic 約快 1.25–1.4×）。


## 相機與格式

**各大品牌 RAW：** Canon（CR2/CR3）、Nikon（NEF）、Sony（ARW）、Fujifilm（RAF）、Olympus（ORF）、Panasonic（RW2）、Adobe DNG 及多數其他相機。**另支援：** JPEG、TIFF、HEIF，與動畫 GIF／WebP。

**Nikon 高效率（HE/HE\*）NEF** 可直接瀏覽、篩片、評分，並已在 Adjust 支援以內嵌 JPEG（8-bit）基底進行顯影與匯出（線性 BT.709 轉換，不再泛白）；搭配 **LibRaw 202611** 建置更可原生解碼 HE/HE\* 感光元件資料。標準與無損 NEF 顯影不受影響。

**HDR 靜態影像**（HEIC／HEIF／AVIF／HDR TIFF）會轉換為標準亮度顯示，以維持瀏覽速度。

<details>
<summary><strong>哪些相機會顯示對焦點（F）</strong></summary>

| 品牌 | 支援 |
|------|------|
| Canon CR2/CR3、Nikon NEF、Sony ARW、Fujifilm RAF、Olympus ORF、Panasonic RW2 | 是 |
| JPEG / TIFF / HEIF | 有時（相機有記錄主體區域時） |
| Hasselblad 3FR、Pentax PEF、Samsung SRW、Sigma X3F | 否 |
| 常見 Adobe DNG | 通常否 |

</details>

## 地圖與地點

在任何含 GPS 的相片上按 **M**，即可在互動地圖上看到拍攝位置；點擊座標徽章可開啟 Google Maps。地名解析完全離線，沒有網路也能搜尋 `tokyo` 或 `city:taipei`。

想一次瀏覽整本相簿的拍攝地圖，或為沒有 GPS 的相片補上位置，請參考姊妹作 **[LocateIt](https://github.com/markyip/LocateIt)**。

## 你的相片只屬於你

RAWviewer 不需要帳號、沒有追蹤，也不會自行上傳你的相片。搜尋、地名與內建 AI 功能全部在你的電腦上執行。只有以下情況會使用網路：

- **檢查更新：** 啟動時向 GitHub 查詢最新版本號，只送出 RAWviewer 本身的版本，不含任何關於你或相片的資料。可在**設定 → 一般 → 啟動時自動檢查新版本**關閉。
- **AI 模型：** 每個模型只在你第一次使用該功能時下載一次。
- **地圖圖磚：** 開啟地圖時，地圖服務會知道你在看哪個區域。
- **你主動選擇的分享：** **分享給 AI 代理**與**用 AI 編修此資料夾…** 會把相片預覽（最大 2048 px，不含位置）、你的指示與編輯設定交給你選的 AI 助理，例如 Claude Code、Gemini CLI 或 Cursor。該助理通常會把內容送到其公司的伺服器，並適用該公司的條款。原始檔不會交出去。

本機縮圖快取用於加速圖庫，僅存於你的電腦，且 30 天未使用會自動清除。

### 從舊版升級

多數快取升級後仍可繼續使用。過期的縮圖與 EXIF 會在**重新開啟資料夾時自動重建**（第一次可能較慢）。

**搜尋／索引速度**則不同：若本機已有升級前的 `~/.rawviewer_cache`，RAWviewer 會維持較舊、較保守的效能模式，讓升級更可預期。若要啟用較新、較快的預設：

1. 關閉 RAWviewer。
2. **Windows：** 重裝／升級時在 Setup 勾選 **Clear existing cache**，或執行安裝目錄內與 `RAWviewer.exe` 同層的 **`clear_cache.bat`**。
   **macOS：** 雙擊發行壓縮檔內的 **Clear Cache.command**（或 `bash clear_macos_cache.sh`）。
3. 重新開啟資料夾——首次索引會重建快取，之後即可享受較佳效能。

這只清除本機快取與工作階段，**不會刪除相片或 XMP**。進階用法也可設 `RAWVIEWER_PERF_V2=1` 而不清快取。

---

## 疑難排解

**系統需求：** Windows 10+ · macOS 15+ · Linux（Ubuntu 22.04、Debian 12、Fedora 36 或更新）· 8 GB RAM（在大型資料夾使用 AI 搜尋建議 16 GB+）。

<details>
<summary><strong>所有平台</strong></summary>

| 問題 | 處理方式 |
|------|----------|
| GPS 地圖不顯示 | 單張檢視按 **M**；僅含 GPS 的相片會顯示地圖 |
| HDR HEIC/TIFF 偏平或偏暗 | 設計上會將 HDR 靜態影像轉為標準亮度 |
| **P** / **J** 無效 | **P**/**J** 僅 RAW/DNG 單張；**P** 是符合模式的 Reconstruct 復原預覽，不是 Highlights／Shadows 滑桿 |
| 大型資料夾首次開圖庫較慢 | 正常——等待拍攝時間排序以確保順序；中繼資料已快取時瞬間完成 |
| 升級後搜尋／圖庫仍偏慢 | 執行一次 **`clear_cache`**（見[從舊版升級](#從舊版升級)），再重開資料夾 |

清除快取：**`scripts\Launch\windows\clear_cache.bat`**（Windows）· **`scripts/Launch/macos/clear_cache.sh`**（Mac）

</details>

<details>
<summary><strong>Windows</strong></summary>

| 問題 | 處理方式 |
|------|----------|
| SmartScreen 警告 | 詳細資訊 → 仍要執行 |
| AI 搜尋慢 | 在 Windows 上，AI 功能透過 DirectML 使用任何較新的顯示卡，包括 NVIDIA。安裝程式的 **NVIDIA GPU** 選項可在處理器較慢的電腦上加快 RAW 處理（較新的處理器往往一樣快），不會加快搜尋；**CUDA for AI** 選項則對搜尋略有幫助 |
| 安裝停在「Downloading components」 | 可能需數分鐘。失敗時檢查防火牆、VPN 或 Proxy |
| 又開啟 Setup 而非程式 | 從桌面捷徑啟動 **RAWviewer**——不是 **`RAWviewer_Setup.exe`** |
| 安裝後無 AI 搜尋 | 開圖庫 **Search** → 接受下載提示 |
| 開啟方式沒有 RAWviewer | 重新執行安裝（修復）或重裝 |
| 解除安裝後殘留快取 | 再執行 **`uninstall.bat`**，或手動刪除 `%USERPROFILE%\.rawviewer_cache` |
| AI 索引時記憶體不足 | 8 GB 電腦請在**設定 → AI 與模型**關閉**語意搜尋**，或見[記憶體調校](docs/DEVELOPING.md#automatic-memory-tuning) |
| 低記憶體機在重啟還原上次資料夾時 OOM／退出 | **還原上次資料夾／檔案是預期功能**。8 GB 電腦記憶體壓力大時可設 `RAWVIEWER_DISABLE_SESSION_RESTORE=1` 關閉 |
| RAW 總是顯示 demosaic 而非內嵌 JPEG | 切換至**內嵌 JPEG 工作流程** |
| 當機 | 一般執行**不會**寫入工作階段日誌。設 `RAWVIEWER_FILE_LOG=1` 或用 **`run_with_debug_log.bat`** 啟用後，再查 `%LOCALAPPDATA%\RAWviewer\logs\` |
| 需要從**安裝版**抓凍結／圖庫 log | 雙擊安裝目錄內 **`run_with_debug_log.bat`**（或 repo 根目錄同名腳本）。重現問題後關閉 App，把 `%LOCALAPPDATA%\RAWviewer\logs\rawviewer_latest.log` 傳出即可 |

</details>

<details>
<summary><strong>macOS</strong></summary>

| 問題 | 處理方式 |
|------|----------|
| 系統阻擋（「損毀」/ 無法開啟） | 在解壓資料夾執行 `bash install_macos_app.sh`（見上方安裝步驟） |
| `bash: command not found` | 輸入 `cd `，將解壓資料夾拖入終端機，按 Return，再執行指令 |
| 無法讀取桌面 / 文件 | 系統設定 → 隱私權 → **完整磁碟存取** → 加入 RAWviewer |
| 搜尋提示缺少模型 | 開圖庫搜尋，出現提示時點 **Download**（需網路一次） |
| 匯出選單沒有 **AI denoise** | 在**設定 → AI 與模型**開啟 **AI 匯出增強**。首次使用 AI 降噪或放大匯出時會下載模型（約 70–120 MB，需網路一次） |
| 下載失敗（SSL / 憑證） | 企業 VPN / Proxy 請將根憑證加入**鑰匙圈**並設為**永遠信任** |
| 需完整解除安裝 | 使用壓縮檔內 **`Uninstall RAWviewer.command`**——勿只丟垃圾桶 |
| 找不到解除安裝腳本 | 從 [Releases](https://github.com/markyip/RAWviewer/releases/latest) 重新下載；腳本在解壓資料夾內 |
| 索引時記憶體不足 / 大量 swap | 8 GB Mac 請關閉**語意搜尋**或待索引完成；見[記憶體調校](docs/DEVELOPING.md#automatic-memory-tuning) |
| 重開被終止（終端機顯示 `Killed: 9`） | **還原上次資料夾是預期功能**。8 GB Mac 記憶體壓力大時可試 `RAWVIEWER_DISABLE_SESSION_RESTORE=1`（關閉還原）或 `RAWVIEWER_ENABLE_SEMANTIC_SEARCH=0` |
| 大型資料夾圖庫仍卡頓 | 執行 **`clear_cache.sh`** 後重開資料夾 |

</details>

---

## 展望

### 已於 4.0 完成

| 範圍 | 狀態 | 說明 |
|------|------|------|
| **遮罩分頁＋AI 智慧分割** | 已完成 | 筆刷、亮度、色彩、反轉、群組（含 Add/Subtract 元件切換、群組/反轉筆刷繪製與擦除、Undo/Redo）；**macOS Apple Vision** 即時多主體挑選器（0 MB）、**Depth Anything V2 Small**、**MobileSAM＋負向點擊（右鍵／Alt+點擊）**、**Guided Filter 邊緣吸附** |
| **Adjust 面板與編輯工具** | 已完成 | 圖示版面（浮在相片上或在相片旁）或傳統清單；顏色分級、點顏色、紋理、顆粒、底片負片、裁切建議、參考線校正、尋找灰塵、版本、常用、`.cube`／`.3dl`／HaldCLUT 外觀 |
| **合成** — HDR、全景、全景 HDR、對焦疊加 | 已完成 | 純 OpenCV Guided Filter 對焦疊加、場景亮度 HDR＋去鬼影、球面／柱面／平面全景、即時 HDR 全景微調對話框 |
| **點陣顯影與鏡頭畸變** | 已完成 | JPEG／TIFF／WebP／PNG／BMP + XMP；LibRaw 202611 原生 Nikon HE/HE\*；lensfunpy＋手動畸變＋變形鏡頭反壓平。ColorChecker 描述檔在**設定 → 相機** |
| **分享與地圖** | 已完成 | 升級版 macOS 分享（AirDrop JPEG＋RAW、訊息、自動偵測 WhatsApp／LINE／Signal／Telegram／WeChat）；純 Qt 互動地圖與相簿地圖（`Shift+M`） |
| **AI 2× 放大＋強度滑桿** | 已完成 | 匯出選項與匯出佇列提供 0–100% Real-ESRGAN 混合強度滑桿 |
| **整理與匯出** | 已完成 | 具名人物／熟面孔分群（`Shift+P`＋`person:<name>`）、彩色標籤／關鍵字、RAW+JPEG 成對、冷資料夾已編輯縮圖重生、匯出樣板／去 GPS／浮水印／佇列 |
| **Headless MCP＋即時重載** | 已完成 | 內建防抖 `QFileSystemWatcher`，外部（如 MCP）寫入 XMP 時即時更新 Adjust 與圖庫縮圖 |
| **App 內介面語言切換** | 已完成 | `File → Language` 即時切換（English／繁體中文／日本語／系統預設）、新開對話框自動翻譯、Windows 無邊框標題列 `☰` 選單 |

### 尚未完成

| 排序 | 項目 | 可行性 | 工作量 | 說明 |
|------|------|--------|--------|------|
| 1 | **透過本機伺服器進行生成式編輯** | **高** | S | **App 內已暫緩。** 後端停在 `generative-editing`。日後走本機 OpenAI 相容 `/v1/images/edits`，不是內嵌 6–7 GB 模型 |
| 2 | **DNG 匯出／往返** | **中** | L | Writer 已於 2026-07 移除；需要真正的 DNG 路徑 |
| 3 | **Windows HDR 顯示路徑** | **中** | L | macOS EDR 為 Fast RAW 速度而移除；Windows 仍為 SDR 色調映射 |
| 4 | **在 Fast RAW 下恢復 macOS EDR** | **低偏中** | L | 先前與快速載入管線衝突 |
| 5 | **VLM 輔助 Auto** | **低偏中** | L | 產品 Auto 只有白平衡＋光線＋拉直，沒有像素／VLM 風格。視覺模型 Auto 不在範圍內 |
| 6 | **Google Drive 瀏覽／編輯／XMP 同步** | **中** | L | 本機快取同步＋OAuth；尚未開始 |

**目前限制（不是願望清單）：**
- **沒有記憶體分級選單**——RAM 上限是自動的。
- **AI 權重首次使用才下載**（macOS 智慧物件採用原生 Apple Vision，0 MB）；浮水印僅套用於 JPEG／WebP；Apply to Burst Group 複製色調／色彩／降噪，不複製裁切、Dodge/Heal 或局部遮罩。

---

## 開發者

建置腳本、環境變數、記憶體調校與架構說明：**[docs/DEVELOPING.md](docs/DEVELOPING.md)**（英文）。啟動／打包腳本見 **[`scripts/Launch/`](scripts/Launch/README.md)**（`windows/` · `macos/` · `macos/release/`）。歡迎提交 Pull Request。

### 從原始碼建置（摘要）

| 平台 | 指令 | 產出 |
|------|------|------|
| **Windows** | `scripts\Launch\windows\build_windows.bat` | `dist/RAWviewer_Setup.exe`（單一版本；安裝時偵測 NVIDIA 顯示卡支援） |
| **macOS Plus** | `./scripts/Launch/macos/build_macos_full.sh` | `dist/RAWviewer.app` + 發行 zip |
| **macOS Standard** | `./scripts/Launch/macos/build_macos_lite.sh` | `dist/RAWviewer_Lite.app` + 發行 zip |
| **Linux** | `pixi run python build.py --profile full --skip-deps`（[說明](scripts/Launch/README.md)） | `dist/RAWviewer-<版本>-linux-x86_64.tar.gz` |

日常開發不必打包：`pixi install && pixi run build-rust && pixi run start`（Rust 混合核心為選用，未編譯會自動走 Python/OpenCV），或 `scripts\Launch\windows\run_debug.bat menu`／`./scripts/Launch/macos/launch_dev_full.sh`。

有 NVIDIA 顯示卡時，Windows 安裝程式可加裝 `cupy-cuda12x` 與所需的 NVIDIA 檔案（約 350 MB，不需 CUDA toolkit）做 GPU demosaic。此選項預設不勾選，因為較新的處理器往往一樣快。未安裝時使用 CPU Fast RAW。AI 功能在 Windows 使用 ONNX DirectML（必要時改用 CPU），macOS 搜尋使用 Core ML。在 NVIDIA 電腦上還可加裝 **CUDA for AI features**（預設不勾選，約 2.2 GB；電腦上已有可用的 CUDA 12 toolkit 與 cuDNN 9 時約 0.4 GB）：AI 遮罩與 AI 降噪快得多，AI 放大則較慢。CUDA 無法啟動時，RAWviewer 會提示並改用 DirectML。

## 支援

1. 先查上方[疑難排解](#疑難排解)
2. 搜尋[既有議題](https://github.com/markyip/RAWviewer/issues)
3. 若仍無解，請開新議題並附上作業系統版本、步驟與日誌

## 致謝

RAWviewer 建立在出色的開源專案之上，包括：

- **[LibRaw](https://www.libraw.org/)** / **[rawpy](https://github.com/letmaik/rawpy)** —— RAW 解碼
- **[MobileCLIP](https://github.com/apple/ml-mobileclip)**（Apple）—— 裝置端相片描述搜尋（完整版）
- **[Qt / PyQt6](https://www.riverbankcomputing.com/software/pyqt/)** —— 應用程式框架
- **[CuPy](https://cupy.dev/)** —— Windows 可選的 NVIDIA GPU demosaic
- **[onnxruntime](https://onnxruntime.ai/)** —— AI 模型推論

## 授權

MIT——見 [LICENSE](LICENSE)。

## ☕ 請我喝杯咖啡

若 RAWviewer 對你的工作流程有幫助，歡迎[請我喝杯咖啡](https://www.buymeacoffee.com/markyip)。

---

**享受你的相片。** 📸
