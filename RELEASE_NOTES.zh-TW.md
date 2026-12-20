# RAWviewer 發布說明

**Language / 語言：** [English](RELEASE_NOTES.md) · 繁體中文


## 🚀 版本 3.2.0

> **系統需求：macOS 15 Sequoia 或更新版本**（原為 macOS 13）；建置時會檢查所有內含函式庫的最低版本。開發環境與 App 一律使用同一版 LibRaw 0.23 快照（202611）。Windows 10+ 不變。

**狀態：已合併至 `main`（整合為單一模組化版本，並彙整完整 3.2 車次於 `v3.1.0`＋後續更新之上）。**

### 3.2.0 合併至 `main` 之後的後續更新

- **Adjust 面板版面：** 最小寬度與淺色外觀下仍可操作。Global 標題提示只保留關閉鍵。
- **ColorChecker 改到設定：** 機身描述檔從 Adjust 移到 **設定 → 相機**（也可走 **工具 → 相機色彩校正…**）。Adjust 仍顯示目前描述檔橫幅與 **Remove**。
- **Adjust／圖庫／Rust 審查修正：** Lightroom 風格遮罩控制點、復原、圖庫縮放／搜尋，以及 Rust 編輯／遮罩核心都已複核收斂。即時 Adjust 預覽維持 CPU，與匯出一致。
- **解碼與快取後續：** 旋轉後的編輯底圖會先壓成 C-order。相同 Adjust 預覽編碼會重用。膠卷、比較與地圖的 UI 讀取只走記憶體快取。進入圖庫會取消尚未完成的閒置全解析／EDR 工作。遮罩疊圖以 1280 px 筆畫上限重建。Smart Refine 邊緣吸附改在 UI 執行緒之外。
- **記憶體分級：** 16 GB 機器維持保守的多張快取。24 GB（`high`）保留 3 張編輯底圖與 4 個 unpack 槽；32 GB 以上（`ultra`）保留 4 張編輯底圖、5 個 unpack 槽，以及較大的預覽快取。Adjust 階段快取預算隨分級提高，讓色調、細節與已編碼預覽能留在記憶體。
- **Apple Silicon 加速：** MobileCLIP 搜尋已優先走 Core ML。主體遮罩已由 Apple Vision 使用 Neural Engine。BiRefNet／SCUNet 的 Core ML 先前量到較慢或編譯卡住，因此維持目前的 CPU 路徑。

### Lightroom 等級局部遮罩與人臉／人像遮罩

- **遮罩疊色（`O`）：** `Overlay (O)` 顯示或隱藏遮罩區域的彩色疊加。右鍵 Overlay 可選 5 種疊色（*琥珀／紅／綠／白／黑*）。疊色依遮罩的線性 Alpha 顯示；啟用橡皮擦時會自動顯示。Dodge/Burn 仍使用自己的 `Mask (M)`。
- **Hover-to-Peek、元件集合運算與互動漸層：** 滑鼠懸停在 `MaskTreeWidget` 任何遮罩或元件即預覽覆蓋範圍；明確 **`+ Add`／`− Subtract`／`∩ Intersect`** 元件合成（`intersect` 模式採用 `min(out, comp)`）；新增互動式**線性與放射漸層**工具（含畫布即時拖曳控制點與 XMP 持久化）；雙環筆刷游標（`+`/`−`）並支援按住 **`Alt`/`Option`** 暫時切換繪製↔擦除。
- **遮罩效率工具：** 新增**主強度滑桿（Amount `0–200%`）**等比縮放該遮罩所有局部調整、**複製並反轉遮罩**、**重設遮罩滑桿**，以及跨相片**複製／貼上遮罩**。
- **人臉／人像遮罩（`face_analysis.py`、`face_mask_dialog.py`）：** macOS 採用 0 MB 原生 Apple Vision `VNDetectFaceLandmarksRequest`（76 點臉部關鍵點，其餘平台自動回退 OpenCV YuNet／Haar），於 **Masks → Create new mask → Face / Portrait**（及合成列）建立可編輯且經 Guided Filter 邊緣吸附的 **臉部肌膚**（自動挖空眼／眉／唇）、**眼睛**、**眉毛**、**嘴唇**、**牙齒**與**整張臉**遮罩，支援全體人物或單獨挑選臉孔並附選用起始調整。
- **眨眼／閉眼偵測：** 旋轉不變的眼部縱橫比（EAR）＋眼部清晰度評分整合至 `burst_sharpness.py`（連拍排序自動優先張眼銳利幀），新增 `Tools → Scan Folder for Blinks / Closed Eyes…`（寫入 `face_blink_status` SQLite 資料表）與 `has:blink`／`no:blink` 搜尋條件。
- **macOS Apple Vision 主體分離與多主體挑選器（`apple_vision_masks.py`）：** 原生 `VNGenerateForegroundInstanceMaskRequest` 約 25 ms 完成且 0 MB 下載；偵測到 2 個以上前景主體時，跳出縮圖挑選器讓使用者一次遮罩全部或挑選單一主體（Windows／Linux 自動回退 BiRefNet 連通元件分群）。
- **Depth Anything 3 Small（`DA3-SMALL`）與 SAM 2.1 Hiera-Tiny＋負向點擊：** 升級景深估算（含 DA2 回退）與點擊選取（含 MobileSAM 回退），新增**右鍵／Alt+點擊**負向排除點（`label=0`）。
- **零額外空間純 OpenCV Guided Filter 邊緣吸附：** 將低解析度 AI 遮罩（主體、天空、SAM、景深、人臉）吸附至全解析度 RAW 亮度邊緣，大幅改善髮絲、樹葉與地平線邊界。
- **遮罩互動與可靠度修正：** 修正群組遮罩與反轉遮罩（如 Blur background）的 Add／Erase 筆刷；新增 **重做（`Cmd+Shift+Z`／`Ctrl+Shift+Z`／`Ctrl+Y`）**；復原／刪除／SAM 微調時同步更新遮罩疊圖並清除過期 SAM 座標；新增群組元件複製／刪除／跨群組拖曳；放大檢視且筆刷啟用時支援按住 `Space`＋拖曳平移。

### 圖庫懸浮搜尋、智慧篩選抽屜、捲動日期與介面微調

- **圖庫頂部半透明懸浮搜尋膠囊與智慧篩選抽屜（`gallery_search_overlay.py`）：** 將搜尋移至圖庫上方中央常駐的半透明膠囊（圖庫頂部保留 58 px 捲動留白）；聚焦時以 `200 ms OutCubic` 平滑展開動態**智慧篩選抽屜**，依掃描結果顯示**人物圓形頭像**（附一鍵 **Scan Faces in Folder**）、**GPS 地點標籤**、**自訂模型標籤**與**快速篩選**（*星級／已編輯／RAW／GPS／閉眼*）。
- **圖庫捲動日期：** 拖曳圖庫捲軸時顯示捲軸所在照片的拍攝日期；若縮圖已在快取中，會一併顯示小預覽。
- **暗房微動畫與視覺主題（`animated_controls.py`、`theme.py`）：** 導入溫潤煙燻玻璃色彩變數（`GLASS_BG`／`GLASS_RIM`）與 60 fps `QVariantAnimation` 懸停／按壓／選取回饋，套用於底部工具列與圖庫浮動介面。

### 單一整合版、App 內設定與自訂 ONNX 模型

- **單一整合 `RAWviewer` 版本：** 將 Standard／Lite 與 Plus 合併為單一應用程式（`CFBundleDisplayName = RAWviewer`），不再區分雙版本安裝包。
- **5 分頁 App 內設定（`Cmd+,`／`Ctrl+,`）：** 集中管理一般、圖庫與工作流程、記憶體與儲存、**AI 與模型**，以及**相機**——提供 4 項內建 AI 功能獨立開關（*語意搜尋*、*人臉與人物*、*AI 遮罩*、*AI 匯出增強*）、一鍵移除任何已下載模型（包含 MobileCLIP），以及 ColorChecker 機身描述檔。
- **相容 SkySpotter 的自訂 ONNX 模型與魔術棒自動歸檔（`custom_models.py`）：** 可匯入 `.onnx`、模型資料夾（含 `labels.txt`／`config.json`／`preprocessor_config.json`）或 `.zip` 套件至 `~/.rawviewer/custom_models/`。支援選用 Stage-1 對焦偏向主體裁切（macOS 0 MB Apple Vision，其餘平台 BiRefNet 回退）、逐模型開關（預設手動觸發）、`custom_model_predictions` SQLite 快取與搜尋整合、Tools 選單操作，以及圖庫**魔術棒（`✦`）**自動歸檔至 `<Label>/` 子資料夾（同步搬移 `.xmp` sidecar）。

### 計算攝影合成、工作流程、分享、地圖與多語系

- **動態補償 HDR 去鬼影與即時預覽修正：** HDR 合成加入稠密 DIS 光流運動估測與殘影抑制；即時編輯預覽提升至 1280 px 並修正寬高比拉伸與 Adjust 分享按鈕置中。
- **MCP 即時重載（`QFileSystemWatcher`）：** 自動偵測外部 `.xmp` sidecar 變更（如 Headless MCP 伺服器寫入），即時重載 Adjust 滑桿／遮罩／預覽並於背景重建圖庫與底片列縮圖。
- **App 內語言切換（`i18n.py`）：** `File → Language` 即時切換（English、繁體中文、日本語、系統預設），並於開啟 `ExportOptionsDialog`、`PeopleDialog`、`HDRPanoramaDialog`、`AlbumMapDialog` 時自動套用翻譯。
- **Windows 無邊框標題列選單（`☰`）：** 於隱藏原生選單列時，從 `CustomTitleBar` 一鍵存取所有 `File`／工具／語言／快捷鍵項目。
- **具名人物（`Shift+P`）與 `person:<name>` 搜尋：** 熟面孔分群、命名、合併與圖庫篩選（`people_clustering.py`、`people_dialog.py`）。
- **AI 2× 放大強度滑桿（0–100%）與冷資料夾已編輯縮圖重生：** 於 AI 放大匯出選項與匯出佇列提供 Real-ESRGAN 混合強度滑桿，並於背景為既有 XMP 編輯資料夾重建圖庫縮圖。
- **升級版 macOS 分享與純 Qt 地圖：** 跨程序 delegate AirDrop（JPEG＋RAW）、訊息、自動偵測 WhatsApp／LINE／Signal／Telegram／WeChat（套用方向與編輯的 JPEG＋雙型別剪貼簿），以及 LocateIt 風格純 Qt 互動地圖與相簿地點地圖（`Shift+M`）。


### 篩片、匯入、線性 DNG 與搜尋新增功能

- **向量示波器（`Shift+H`，或在直方圖上按右鍵）：** BT.709 Cb/Cr 軌跡，附 75% 色彩目標、膚色線，低飽和影像可放大 2×。
- **黃金螺旋構圖線：** 按 **G** 循環時新增黃金螺旋，會依相片本身的比例調整（3:2、16:9、4:5、正方形、全景；直幅會自動轉向）。**Shift+G** 把螺旋轉到下一個角落。
- **富士對焦點：** **F** 現在也能在 X-Trans RAF 上顯示對焦點（`Exif.Fujifilm.FocusPoint`）。
- **記憶卡匯入篩選：** 可只複製特定檔案類型、相機內最低星等、色彩標籤、受保護（鎖定）的相片，或略過退件，並即時顯示「將複製 N／M 張」。同時修正匯入對話框無法開啟的問題。
- **尋找重複項目…（檔案選單）：** 找出完全相同的檔案、同一張相片存了兩次（縮放、重新編碼、RAW+JPEG），以及外觀相似的相片（需已建立搜尋索引）。不同時刻拍下的連拍與腳架畫面會分開。只產生報告，不會移動或刪除任何檔案。
- **線性 DNG 輸出：** 降噪堆疊預設儲存 16 位元線性 DNG（白平衡、曝光與亮部餘裕在 Lightroom／ACR／RAWviewer 中仍可調整）；匯出 → AI 降噪 → **線性 DNG** 會寫出未編輯的降噪 RAW 資料。HDR、全景與焦點堆疊仍輸出 16 位元 TIFF，因其結果已經過色調對應。
- **JPEG 與 HEIC 的 AI 降噪**，且 HEIC／HEIF 檔案現在可在 Adjust 中開啟。
- **搜尋能讀取相片中的文字：** 招牌、菜單、文件、球衣號碼（索引時於裝置上進行 OCR）。結果結合相片的外觀、其中的文字與地點名稱；中文、日文、韓文、西里爾字母等非拉丁文字的查詢以文字比對。已建立索引的資料夾會在背景補讀文字。
- **以你的語言搜尋（選用）：** 設定 → AI 與模型 → 搜尋模型 → **SigLIP 2 — 多語系**（一次性下載約 470 MB）。可理解中文、日文、韓文、西班牙文、法文等多種語言的查詢（「海灘上的狗」、「浜辺の犬」、「perro en la playa」），不只是相片中寫出的文字。第一次切換後資料夾會在背景重新建立索引；之後再切換回來幾乎即時完成，因為每張相片都會保留兩種模型的向量。預設仍為 MobileCLIP。
- **Windows：** 安裝 .NET 8 SDK 時會一併建置分享輔助程式；多檔分享回報正確；視窗移到不同縮放比例的螢幕時，影像與圖庫縮圖會重新調整；設定中可修復或移除「開啟檔案」項目；新增 Windows CI 工作流程。*（已在 macOS 上以替身測試撰寫，尚未在 Windows 上實際執行。）*

---

## 🚀 版本 3.1.0（含後續更新）
**狀態：`3.1-followups` 分支（建基於 `v3.1.0`）。**

**3.1.0 與後續更新**相對於 **3.0.2**，聚焦於記憶體與低階機可靠度、圖庫載入／捲動、快取正確性、匯出可靠度、**Rust 混合運算核心**、**LibRaw 202611** 支援與實用篩片／匯入工具。測試：[`testplan/TEST_PLAN_3.1.md`](testplan/TEST_PLAN_3.1.md)。

### Rust 混合運算核心與 RAW 管線最佳化

- **零相依原生 Rust 核心（`rust/rawviewer_core`）**：透過自動釋放 GIL 的 `ctypes` 載入（`src/rawviewer_core_bridge.py`，可用 `RAWVIEWER_RUST_CORE=0` 關閉；未編譯時自動回退 Python/OpenCV）。以 `pixi run build-rust` 或 `bash scripts/build_rust_core.sh`／`scripts\build_rust_core.ps1` 建置。
- **分帶融合平行 CPU RAW 解碼（`fast_raw_decode.py`）：** 256 列快取常駐分帶讓 45 MP 峰值中介記憶體**降低約 40×**（~650 MB → ~15 MB），同時大幅加速：
  - 45 MP 全解析度 sRGB8 解碼：**397.7 ms → 67.5 ms（約 5.9× 加速）**，位元完全一致（`maxdiff = 0`）。
  - 45 MP 全解析度線性 uint16 解碼：**189.5 ms → 44.0 ms（約 4.3× 加速）**，位元完全一致。
  - 45 MP 半解析度解碼：**103.5 ms → 21.2 ms（約 4.9× 加速）**。
- **編輯與匯出加速：** Rust 加速 BT.709 抖動 8-bit 編碼（**約 4.7× 加速**，位元一致）、分帶 16-bit TIFF 匯出（`linear_to_export_uint16_srgb`，**約 1.9× 加速**），以及色度／亮度降噪 YCbCr 改用 SIMD `cv2.transform`（**約 2.1× 加速**）。
- **LibRaw 202611 與格式支援：** `scripts/libraw/` 已更新支援 **LibRaw 202611**（原生 Nikon HE/HE\*、Canon R6 Mark III、Sony A7 V／A7R VI 與自動 `LIBRAW_ABI_VERSION` 偵測重建）；新增 `nefx` 與 `crn` 副檔名支援。

### 新篩片與記憶卡匯入功能

- **真實 RAW 感光元件直方圖（`raw_sensor_histogram.py`）：** 在已解碼 RAW 上雙擊直方圖卡片（**H**），可切換 12-EV log2 R/G/B 感測器直方圖與各色版真實高光／陰影裁切百分比。
- **對焦峰值疊圖（`V`）：** 單張檢視與比較模式即時顯示 Sobel 銳利邊緣（青色高亮，Rust 核心 1.5 MP 約 3.8 ms），可與裁切疊圖（`J`）並存。
- **快速 ±1 EV 曝光檢查（`[`／`]`／`\`）：** 單張瀏覽時即時加減 1–2 EV（僅預覽、不寫 XMP），方便判斷暗部／亮部可救回空間。
- **連拍清晰度自動排序（`File → Rank Burst by Sharpness`）：** 依對焦框／中央區域 Tenengrad 清晰度為連拍或比較清單評分，並自動設最銳利幀為封面。
- **SHA-256 驗證記憶卡匯入（`File → Ingest from Card…`，`Ctrl+Shift+I`）：** 複製 RAW／JPEG 與同名 XMP 至日期資料夾（`{date}`），逐檔 SHA-256 驗證並自動跳過已存在的相同檔案。

### 審查與可靠度修正

- **星級與 `verified_orientation` 重開後保留：** `exif_cache` 新增 SQLite 獨立 `rating` 與 `verified_orientation` 欄位（自動遷移、`fast_mode=True` 亦可讀取）、評分即時寫盤，單張檢視亦讀取 Lightroom XMP 星級。
- **修正 HE/HE\* NEF／內嵌 JPEG 的 Adjust 與匯出泛白：** `_linear_float_from_buffer` 改用精確反 BT.709 LUT 還原 `uint8` 基底，消除先前 +52 階雙重 gamma 泛白。
- **修正分帶 Dodge & Burn 匯出：** `apply_dodge_burn` 支援 `row_offset`／`full_height` 與執行緒安全快取鎖，陰影分帶重疊提高至 24 px。
- **Plus AI 降噪首次下載與 Git LFS 驗證：** 拒絕 134 位元組 Git LFS 指標檔、Plus 在未下載前亦顯示 `AI Denoise` 子選單，並於匯出時按需下載與驗證模型。
- **Adjust 互動細節修正：** `Esc` 優先取消白平衡滴管再關閉 Adjust；自動色調與自動拉直正確線性化 `uint8` 底圖；ColorChecker 校正完整套用 WB＋HSL＋復原＋XMP（且僅套用於同機身）；恢復 8 條滑桿的 `ClickFocus`、數值標籤點擊重設、`#adjust_auto_btn` 樣式、貼上 `LensCorrectionEnabled` 重新解碼，以及未編輯關閉 Adjust 時不再誤彈儲存提示。

**沒有**使用者可見的記憶體分級選單；RAM 上限維持自動。**生成式編輯仍暫緩。**

**分支政策。** PR **#10** 合併前，`origin/main` 仍是 3.0.2 線。`release/3.1.0` 才是 3.1 落地車次。`development` 保留**後續車次**（遮罩、合成、成對、MCP、Share to AI…）給 **3.2+**——**不是** 3.1.0。標示 *(未提交)* 的仍尚未進 3.1 的 git。

### 記憶體與 RAM 分級 *（低階／記憶體有限的機器）*

3.0.2 已依安裝記憶體分級（`low` &lt;10 GB、`medium` 10–14、`balanced` 14–20、`high` 20–28、`ultra` ≥28）並調整**索引／解碼並行**。但 3.0.2 的覆寫是 shared 圖庫預載之後的 `setdefault`，8 GB 筆電仍會繼承 idle 預載 **120**、**12** 條預載執行緒、游標停留就解全圖。**3.1.0 會真正覆寫那些數字**（使用者自己匯出的 `RAWVIEWER_*` 仍優先）。關閉自動分級：`RAWVIEWER_MEMORY_TIER_AUTO=0`。

- **低記憶體機器仍能用圖庫。** ≤16 GB 時也會砍 idle 預載批量、預載執行緒、底片列半徑、相鄰預載，並**關掉游標停留全圖解碼**。不是把 24 GB 工作室設定套到 8 GB 筆電。
- **低階機器上 Adjust settle 維持輕量。** 拖曳滑桿本來就是約 640 px；放開後的 settle 仍用半幅感光元件（常達約 1200 萬像素）。≤16 GB 時工作底圖長邊現有上限（`RAWVIEWER_EDIT_BASE_MAX_EDGE`：low／medium／balanced 為 1600／2048／2560），即時預覽邊長也可縮小（480／560／640）。low／medium 的 edit-base LRU 為 1。**匯出仍以全解析度解碼。**
- **圖庫縮圖 RAM 改為位元組預算**，不是無限堆 QPixmap：依分級 128／256／384／512／768 MiB（low → ultra）。超出就 LRU 淘汰。
- **完整影像快取改以位元組預算為上限**（約快取記憶體上限的 55%），不是固定 8 張，較小的檔可保留更多張。
- **OS 記憶體壓力退避**：可用 RAM 持續偏低（或 Windows `dwMemoryLoad`／macOS jetsam 餘裕不足）連續數次閒置取樣後，本 session 縮小縮圖／全圖預算、暫停 idle 預載、並限制 unpack 並行。**不會**依目前可用量重分級，**不會**在拖 Adjust 時改 `RAWVIEWER_EDIT_BASE_MAX_EDGE`，也不會在下次啟動前自動加回預算。關閉：`RAWVIEWER_MEMORY_PRESSURE_BACKOFF=0`。
- **預覽長邊與 unpack 重疊**跟隨同一分級（例如 low：預覽最長邊 1280 px、unpack 並行 1）。Fast RAW／GPU demosaic 後備仍是 3.0 路徑；GPU 同時解碼數跟隨 **VRAM**，不是這層 RAM 覆寫。
- **不在 3.1.0：** RAM 分級的 `RAWVIEWER_BANDED_WORKERS`，以及 OpenBLAS／Accelerate 跟隨同一上限。那些在 `development`（3.2+）。3.1 仍和 3.0.2 一樣，把 `OMP_NUM_THREADS` setdefault 成核心數的一半（2–8）。

### Adjust 主分頁（從後續車次移植，僅 Global）

這些是既有 **3.0 Adjust** 的編輯器 UX／效能，**不是** 3.2 產品（無遮罩、MCP、成對）。

- **自動色調（一鍵 AUTO）** 在 Light 區段：從未經編輯的底圖估算白平衡＋曝光／對比／高光／陰影／白色／黑色＋拉直。不移動飽和度、自然飽和度或 HSL。Color / WB 仍有自動白平衡；Transform 仍有自動拉直。不是 P 鍵 RAW 復原預覽。Ctrl+Z 一次還原全部。
- **Adjust 可停在左或右。** 標題列箭頭在水平分割器兩側切換；位置會記住。
- **Looks 清單顯示 LUT 縮圖**（目前這張相片的 as-shot，不是即時滑桿結果）。編輯底圖就緒前只顯示名稱。
- **Global 區段可重排。** Histogram 固定在最上。拖曳區段把手（`⣿`）可重排，在區段標題按右鍵可**重設順序**（Reset Order）。重開後仍在（QSettings，不是影像快取）。
- **Windows：開啟 Adjust 時提高顯示器亮度**（與 macOS 相同）。對最靠近視窗的螢幕走 DDC/CI，再試 `\\.\LCD`，再試 WMI `WmiMonitorBrightness`。絕不用 `SetDeviceGammaRamp`。可用 `RAWVIEWER_ADJUST_MAX_BRIGHTNESS=0` 關閉。
- **Heal（H）大洞改走 NS+Telea。** 灰塵仍用快速 Telea；較大筆畫先跑 Navier–Stokes 再輕做一次 Telea 收尾。Inpaint 快取以來源緩衝的 weakref 為鍵（曝光／白平衡拖曳不會套用過期填補）。分帶匯出會傳 `row_offset`，修復戳記對齊塗到的列。（3.0.2 出貨時僅 Telea。）
- **啟動 splash（包裝／安裝版）：** 品牌卡片含版本 · 版本類型與狀態列。frozen 與 Windows 安裝啟動會顯示；裸跑 `python src/main.py` 預設不顯示（除非 `RAWVIEWER_SHOW_SPLASH=1`）。主視窗就緒即關閉（macOS 若 Qt 延遲會重試隱藏）。
- **ColorChecker 校正：** **設定 → 相機** 或 **工具 → 相機色彩校正…** 開啟四角色卡對話框（可搜尋 DPReview 樣本）。儲存的相機設定檔會自動套用到之後同機身、尚無 XMP 的照片；Adjust 橫幅仍會顯示目前套用的描述檔與 **Remove**。

### 圖庫捲動與載入

- **載入佇列對準你正在看的畫面**，不是請求順序。跳轉不必等先前捲過的內容。畫面外已取消的縮圖不再卡住可視範圍（先前低階機器上要重開資料夾）。
- **一開始就被取消的載入只收尾一次**，不會做兩次。
- **消失的縮圖會回來。** 先前一次暫時失敗會把灰色佔位圖快取到該次工作階段結束。
- **觸控板捲動保留次像素位移**，不再捨棄（卡頓）。
- **切換資料夾不再清空縮圖快取**（3000 檔資料夾曾要約 27 秒）。
- **開啟 Adjust 再離開、未做任何編輯，不再丟掉該相片的每一層快取。**
- **已編輯相片的圖庫縮圖會在造訪後更新**，不再永遠停在內嵌 JPEG。
- **捲軸日期氣泡不會每 tick 閃爍或解碼**：內容有節流；預覽只吃記憶體快取命中，絕不碰磁碟。

### EXIF／sidecar 快取

- **磁碟上的 EXIF blob 只走 JSON。** 3.1.0 不再 unpickle 舊列（快取目錄可寫入時等於任意程式碼執行）。非 JSON 列會 miss 一次，再寫成 JSON。寫 JSON 已是 3.0.2；停掉 pickle 才是 3.1 的安全差異。
- **使用中 sidecar XML 只解析一次並共用** **不在** 3.1.0 *（仍與 3.2 遮罩 XMP 一起在 `development`）*。開 3.1 Adjust 不依賴它。
- **EXIF 磁碟快取以獨立 SQLite 欄位保存星級與方向驗證狀態**，即使走 `fast_mode=True` 批次讀取，重開後星級也不再遺失。

### 匯出與 Plus AI 降噪 *（修 3.0.2 路徑上的問題）*

- **匯出分帶接縫**，以及分段匯出路徑上 **AI 降噪被靜默略過**。
- **抖動改在編碼空間、不是線性空間**——JPEG／WebP 暗部雜訊。
- **Plus AI 降噪匯出仍可取消並回報進度**（3.0.2 行為），不可卡住或留下半成品。首次下載模型不可被當成降噪逾時失敗。
- CPU 降噪更快（NAFNet／半解析度＋細節還原）與 **AI Detail** 仍掛在既有 Plus 降噪匯出上——這是 3.0.2 功能的效能，不是新的匯出選單。ONNX session **重複使用**，不再每次重建。

### 當機、執行緒、取消

此線上的審查修正包括：在工作執行緒上建立 **`QPixmap`**、取消路徑上的**解碼配額重複釋放**、以 **`id()`** 為鍵而可能在位址重用後對到別的物件的登錄表、**以每實例鎖保護的共用快取**（才能真正清掉）、以及在**錯誤執行緒上釋放 CUDA-GL 資源**。閒置預載不再對無法解碼的檔案狂噴錯誤。

3.1 線上的 P0–P2 安全還包括：**Pillow 像素上限**（2 億像素），避免超大 JPEG 無限膨脹；**方向驗證佇列**有上限（排隊 256／已試 4096），長時間瀏覽不會堆出一堆背景探測；以及上述的降噪 ONNX session 重用。

### 必要例外（當機／拒檔，不是功能導覽）

- **Nikon HE/HE\* NEF 以及其他 demosaic 失敗的 RAW（含 Sony ARW6／A7 V）：** 3.0 已能瀏覽；3.1.0 **不再拒絕 Adjust**，LibRaw 解不出時改走**內嵌 JPEG** 顯影（8-bit 基底）。包裝建置帶 **LibRaw master**，解碼器認得的機身可真正 demosaic ARW6。**無法解碼的 RAW 繼續顯示內嵌預覽**，而不是永久灰色方塊。寫進 3.1.0 是為了這些檔不會直接報錯——不是新的 JPEG 顯影產品（那屬於 3.2+）。

### 3.1.0 **不宣稱**出貨的內容

遮罩分頁／AI 遮罩／Blur background、HDR／全景／對焦疊加、變形鏡頭／手動畸變、點陣顯影、WhatsApp／Signal／AirDrop 分享、AI 放大、彩色標籤／關鍵字目錄、RAW+JPEG 成對、匯出檔名樣板／去 GPS／浮水印／匯出佇列、MCP 圖形介面或無介面、Share to AI、RAM 分級的分帶匯出執行緒上限。獨立的 Auto WB／Auto straighten **AUTO** 按鈕，以及 QSplitter Adjust 面板，已在 **3.0.2** 出貨。合併的自動色調、Adjust 左右停駐、LUT 縮圖、可重排 Global 區段、Windows 螢幕亮度、品牌啟動 splash，以及 ColorChecker 相機校正 **已在 3.1.0**（僅 Global 分頁；macOS 在 Adjust 時提高亮度已在 **3.0.2** 出貨）。

見 README [展望](README.zh-TW.md#展望)（**3.2+**）。浮水印**角落小圖合成**（該車次出貨時）是角落貼圖而非整頁疊圖——那是記憶體取捨，不是 3.1.0 功能。

### 升級說明

覆蓋安裝 3.0.2 即可，本次補丁不需要清除快取。舊的 pickle EXIF 快取列會被忽略一次，下次擷取時改寫成 JSON。

---

## 🚀 版本 3.0.2
**發布日期：2026 年 7 月 22 日**

### 使用者可見變更

- **AI 降噪回來了——而且更快。** SCUNet 真實影像降噪改以 **ONNX Runtime** 執行，不再需要導致它在 3.0.1 被移除的數 GB PyTorch 安裝。在 DirectML 上以 **fp16** 執行——每個圖塊比 fp32 版本快約 **25 倍**，畫質沒有可察覺的差異。
- **AI 降噪現在是明確的匯出選項，不再自動套用。** 匯出選單新增 **AI Denoise（Restormer/SCUNet）** 子選單，內含專屬的 16-bit TIFF／JPEG／WebP 項目——點選其一即以 AI 降噪匯出；下方原本的格式項目仍使用 Noise Reduction 中設定的 Chroma NR 方法，不受影響。現在一次點擊就能同時決定格式與是否使用 AI 降噪，不再是容易忘記勾選的獨立核取方塊。
- **AI 降噪匯出現在可以取消，並顯示真實進度。** 先前在 AI 降噪執行期間按取消完全沒有反應——該處理過程無法被中斷，且整段（往往長達數分鐘）都不回報進度，看起來像當機。匯出現在會顯示即時的「Denoising (AI)…」進度，並會無限回應取消。
- **僅限 Plus，隨其他 AI 模型下載**（約 100 MB，併入原本約 600 MB 的 AI 模型下載——現在總計約 700 MB）。Standard 維持既有的色度／亮度雜訊抑制，無變更。

### ✨ 更流暢、更迅速的編輯體驗

- **滑桿調整即時反應：** 拖曳 Exposure（曝光）、Temperature（色溫）、Denoise（降噪）、Vignette（暗角）及 Dodge/Burn 滑桿時更加順暢。全管線已全面啟用多核心平行處理，即使在經過深度修圖的相片上也能保持零延遲流暢反應。
- **開啟相片速度倍增：** 開開啟帶有既有編輯紀錄的相片速度提升約一倍，並會顯示「Loading previous edit…」提示，避免重覆計算預覽畫面。

### 🖌️ 更聰明、更自然塗抹的 Dodge & Burn 筆觸

- **防斑點流暢筆觸：** 在相片上塗抹時可呈現勻稱自然的修飾效果。塗抹過程中手部停頓或移動較慢時，不再產生意外的過暗或過亮斑點。
- **筆觸狀態更穩定：** 切換 Dodge、Burn 與 Eraser 工具後，滑鼠游標在 Adjust 面板與相片區域間移動時不會再意外失效，全程保持武裝狀態。
- **遮罩覆疊流暢不卡頓：** 開啟遮罩覆疊視圖（<kbd>M</kbd>）時，遮罩繪製會即時跟隨筆刷軌跡，不再每次取樣都重繪整張畫面。
- **更精準的 Edge Assist 邊緣識別：** 邊緣輔助會自動適應相片雜訊，精準沿著物件輪廓停止，並能靈敏識別亮度相同但顏色不同的色彩邊界。

### 🎯 操控與介面優化

- **修圖時不再意外捲動或放大：** 開啟 Adjust 面板編輯時，影像區域停用純滑鼠滾輪，徹底解決捲動時意外將畫面放大至 35% 且無法縮回或跳至別張相片的問題。（按住 `Ctrl` + 滾輪縮放與滾輪調整筆刷大小功能不受影響）。
- **隨時按 <kbd>M</kbd> 鍵檢視遮罩：** **Mask (M)** 按鈕現已標示快捷鍵 <kbd>M</kbd>，只要相片包含修飾紀錄即可隨時開關檢視，無需先啟用筆刷。
- **即時更新遮罩清除：** 清除 dodge/burn 或 heal 筆觸時，相片畫面會立即更新呈現最新結果。
- **工作管理員顯示正確名稱：** RAWviewer 行程在工作管理員／活動監視器中現在會明確顯示為「RAWviewer」，不再顯示為泛用的「Python」。

### 升級

覆蓋安裝 3.0.1 即可，本次更新不需要清除快取。

---

## 🚀 版本 3.0.1
**發行日期：2026 年 7 月 20 日**

### 使用者可見變更

- **更小的 Windows Plus（CUDA）** — GPU demosaic 改用 **CuPy**，不再安裝數 GB 的 PyTorch。體積約 **1.5–2 GB**（另加 MobileCLIP 模型），與 Plus（DirectML）同級。
- **版本名稱更清楚** — 安裝精靈與介面為 **Standard**、**Plus（DirectML）**、**Plus（CUDA）**。
- **啟動更快** — 更快進入首屏（AI 搜尋相關模組改為開啟搜尋時才載入）。
- **匯出變更** — 已移除匯出時的 **SCUNet AI 降噪**。請改用 Adjust 色度降噪，再匯出 JPEG／WebP／TIFF。

### 修正與改進

- **穩定的圖庫捲動與載入：**
  - 修正快速捲動圖庫時可能發生的介面凍結與雙指觸控板捲動卡頓問題。
  - 修正高解析度縮放（如 Windows 125%/150% 縮放）螢幕下，跨區域跳轉圖庫時可能出現縮圖空白或載入卡死的問題。
  - 最佳化資料夾掃描與編輯狀態偵測，避免在外部硬碟或慢速隨身碟上快速瀏覽相片時產生卡頓。
  - 修正部分電腦上可能發生的圖庫縮圖載入停滯或卡死問題。
- **穩定性提升：**
  - 修正重建快取時可能發生的系統死鎖 (Deadlock) 問題。
  - 修正批次刪除或移動相片後，圖庫畫面會突然跳回最頂端的問題；現在畫面會維持在鄰近的其他相片上。
  - 修正 macOS 26+ Beta 測試版中語意搜尋可能發生的當機問題。
  - 提升 macOS Plus 版本的功能完整性，包含修正 Dock 圖示顯示、圖庫一致性與人臉掃描功能。
- **易用性與疑難排解：**
  - 開啟圖庫相片時優先載入內嵌預覽圖，實現即時開啟與顯示。

### 升級

覆蓋安裝 3.0.0 即可。建議清一次快取（Setup 勾選或 `clear_cache.bat`／**Clear Cache.command**）。

---

## 🚀 版本 3.0.0
**發行日期：2026 年 7 月 18 日**

RAWviewer 3.0 讓檢視器蛻變為完整的**篩片＋顯影**工具：完整整合的非破壞式 **Adjust／Develop 編輯器**、**星級評分**，以及全面重建、**明顯快過 2.5** 的影像載入管線——冷啟動實測圖庫就緒約快 **3×**，RAW 全解析度方向鍵導航中位數約快 **1.6–1.7×**（Lite 與 Full 皆然）。

### ✨ 新功能

#### 🎨 Adjust／Develop 編輯器（E）
> [!WARNING]
> **聲明：** 編輯功能目前為實驗性。無法保證相容所有相機型號，特別是新發售的機身。
- 非破壞顯影寫入 **XMP sidecar**，RAW 檔永遠保持原樣。瀏覽介面預設顯示原始像素（設 `RAWVIEWER_SIDECAR_ADJUST=1` 可在瀏覽時套用已存編輯）。
- **色調與色彩：** 曝光／對比／高光／陰影／白色／黑色，點式＋參數式**色調曲線**（RGB 與各通道）、**HSL 色彩混合器**、飽和度／自然飽和度。
- **白平衡：** As Shot（EXIF 有 Kelvin 時）、預設值（日光／陰天／陰影／鎢絲燈／螢光燈／閃光燈）、滴管，以及**自動白平衡**估算。
- **變形：** 互動式**裁切覆疊**與比例預設（自由／原始／1:1／4:3／3:2／16:9）、**拉直（含 Auto）**、梯形透視校正、可選鏡頭校正。
- **局部工具：** **Dodge & Burn**（柔邊圓形筆刷、Edge Assist、遮罩覆疊）；**Heal（H）** 修復筆刷用於除塵除污，走 OpenCV Telea。Lite 與 Full 皆可用。
- **效果與細節：** 暈影（Amount／Midpoint）、去霧、銳利度、可選方式的色度降噪。
- **風格：** **Creative LUT**（`.cube` 拖放＋管理庫）與受管理的 **XMP 預設**——匯入、套用、移除。
- **匯出** JPEG／WebP／16 位元 TIFF，含進度對話框與取消。
- 單張檢視工具列新增 **Adjust 按鈕**，可開關編輯器（與 **E** 快捷鍵相同，開啟時亮起）。

#### ⭐ 星級評分
- 數字鍵 **1–5** 評分（**0** 清除），或點擊單張檢視的星星。**↑ 不再切換書籤**（圖庫 ↑ 改為捲動；比較模式 ↑ 仍為提升候選）。圖庫請用底部**星級篩選**縮小範圍。
- 星級寫入 **XMP** 並顯示於圖庫縮圖徽章；圖庫可篩選**星級 ≥ N**，可與書籤篩選並用。

#### ⚡ 比 2.5 更快（冷啟動實測）
**相對 2.5 Lite 的重點結果（同一台 Windows、每次測試前清快取）：** 圖庫就緒 **8.6 秒 → 約 3 秒（約 2.7–2.9× 更快）**；RAW 全解析度導航中位數 **0.95 秒 → 約 0.6 秒（約 1.6–1.7× 更快）**。**Lite 與 Full 共用同一套 3.0 載入管線**，在篩片關鍵路徑上都明顯勝過 2.5；Full 可選 GPU demosaic（Windows CUDA 建置為 CuPy），在這些測試中速度與 Lite 同級。

- **Fast RAW 解碼**預設開啟：半尺寸與全感光元件層共用同一次 LibRaw unpack，色彩一致性經驗證（黃金 ARW/CR3 測試集 ±1 個 8-bit LSB）。
- 冷啟動圖庫縮圖預熱約快 **3×**；Canon CR3 內嵌預覽不再讀取整個檔案。
- 大型可選 ML 匯入延後至首次繪製之後；工作階段還原錯開全解析度解碼與預載，重啟即刻可用。
- **GPU demosaic 排程（完整版）：** 為畫面上的 CURRENT 圖保留最後一個 heavy 解碼槽、在 CURRENT 等待時搶佔鄰居 full、取消任務時立刻釋放槽位——修正鄰居預載佔住 `raw_limit=1` 導致當前檔永遠排不上 `stages=['full']` 的卡住。
- **LibRaw 不支援的 RAW（例如 Nikon HE/HE*）：** 僅對該檔使用內嵌預覽——不再把全應用工作流程切成 embedded JPEG（先前會讓資料夾後續所有檔都關掉 GPU demosaic）。
- RAW+GPU 下，當前 full 已在飛行中時會預熱 ±1 鄰居的感光元件 `full`（槽位保留仍優先 CURRENT）。CUDA demosaic 並發維持自適應預設（RTX 級通常為 **2**）；再提高並未讓混合格式套件更快。

##### 冷啟動套件對比 2.5（Windows，2026 年 7 月）
同一機器，**每次**測試前清除 `~/.rawviewer_cache`。圖庫：在約 6900 張的資料夾開啟一張 RAW，等 EXIF 排序後按住 **Up** 20 秒。RAW 導航：在約 260 張混合格式 RAW 資料夾開啟單檔，等感光元件級 full-res 繪製後再下一張（完整一圈）。

| 相對 2.5 基準 | 圖庫就緒 | 相對 2.5 | RAW 導航中位數 | 相對 2.5 |
|-------------|----------|----------|----------------|----------|
| **2.5 Lite** | 8.6 秒 | — | 0.95 秒 | — |
| **3.0 Lite 與 Full** | **約 3 秒** | **約 2.7–2.9× 更快** | **約 0.6 秒** | **約 1.6–1.7× 更快** |

Lite（CPU Fast RAW）與 Full（可解碼檔的 GPU demosaic）在冷啟動套件上的跑次差異僅數個百分點——兩者相對 2.5 皆屬同一量級。

| 相對 2.5 基準 | RAW 導航平均 | RAW 導航 p95 | 20s Up 縮圖數 |
|-------------|--------------|--------------|---------------|
| **2.5 Lite** | 1.20 秒 | 2.70 秒 | 1043 |
| **3.0 Lite 與 Full** | **約 0.7–0.8 秒** | **約 1.8–2.6 秒** | **約 940** |

**總結：** 從 2.5 升級到 3.0，在「開資料夾 → 進圖庫」與 RAW 高品質瀏覽上都有清楚的速度優勢。選 **Standard** 可得到最小安裝；選 **Plus** 可獲 AI 搜尋（Windows CUDA 另有 CuPy GPU demosaic）——在這些路徑上篩片速度同級。

#### 🖼️ 圖庫載入與捲動大改
- 圖庫填入時的主執行緒卡頓已消除（最嚴重卡頓 **11.7 秒 → 少於 0.6 秒**）：分批次填入縮圖、延後快取命中傳遞、外接磁碟不再逐格讀 sidecar。
- **錨點優先進入：** 從資料夾中段的相片開啟圖庫時，先載入該相片周圍的列。
- 滑鼠滾輪與觸控板捲動的速度與按住方向鍵一致，增益可調。
- 縮圖徽章（★ 星級／連拍 ×N／已編輯 ✎）與縮圖同時顯示。

#### 📷 格式
- **Nikon 高效率（HE／HE\*）NEF** 現可經內嵌 JPEG 瀏覽、篩片與評分——不再誤報「不支援或損毀」。在解碼器問世前，HE 檔案的 RAW 顯影維持停用。

#### 📦 更精簡的 Lite 版
- **Lite 保留完整 Adjust 編輯器**（CPU Fast RAW），但不含 PyTorch／kornia——安裝維持約 500 MB 等級。
- Full（CUDA）在後端可用時仍優先使用 GPU demosaic。

#### 🎨 設計
- 全新**暗房風格 App 圖示**（圖庫格＋色調曲線格）與高解析度啟動畫面資產。
- 所有元件與介面共用暗房色票。
- macOS 正式版內建 **OpenMP 版 LibRaw**，解碼可平行化。

### 🔧 自 2.5 以來的修正

- **方向：** 冷開啟／首次繪製的方向錯誤（橫躺、顛倒或首張 RAW 空白）已修正。
- **導覽競態：** 快速按方向鍵不再卡在過期影像或被取消的解碼上。
- **圖庫重建捲動：** 重建／中繼資料刷新時以進入點／當前圖為捲動錨點，不再跳到左上角。
- **GPU full 解碼飢餓：** 取消的 heavy RAW 任務會立刻釋放並發槽；快取命中不再把 ≥1024px 預覽當成已完成的感光元件解碼。
- **圖庫點擊縮放：** 點擊圖庫縮圖一律以「符合視窗」開啟，不再繼承前一視圖的縮放。
- **EXIF 快取競爭：** 讀取不再全部擠過同一把全域鎖（大型資料夾數秒導覽卡頓已修正）。
- **RAW 復原預覽（P）：** rawpy 邊界情況已修正。
- **篩片與介面細節：** 篩片縮放異常、Windows 啟動時工作列閃爍、丟棄相片無法返回、圖庫多選緩慢皆已修正。

### ⚠️ 重大變更：移除 macOS EDR

2.5 的 macOS EDR（HDR 顯示）路徑在 3.0 **移除**——它與新的快速載入管線不相容，會讓 RAW 解碼變得極慢。HDR 靜態影像（HEIC／HEIF／AVIF／HDR TIFF）改以 SDR 色調映射顯示。在不犧牲速度的前提下恢復 EDR 見 README 的[展望](README.zh-TW.md#展望)。

### 環境變數（新增／重要）

| 變數 | 預設 | 效果 |
|------|------|------|
| `RAWVIEWER_FAST_RAW_DECODE` | `1` | Fast RAW 路徑；`0` 回退至 rawpy |
| `RAWVIEWER_USE_PROCESS_POOL` | 自動 | 強制開／關 LibRaw process pool |
| `RAWVIEWER_SIDECAR_ADJUST` | `0` | 在瀏覽／全解析度像素套用已存 XMP 編輯（需啟用編輯）。預設關閉：瀏覽顯示原始、編輯在 Adjust 呈現 |
| `RAWVIEWER_UNPACK_STASH_SLOTS` | `3` | 保留幾份 LibRaw unpack 供半→全／A↔B 重訪（1–8） |

### 升級後建議測試

1. **既有使用者（建議一次）：** 安裝 v3 後清除快取再開啟資料夾。舊安裝在清除快取（或設 `RAWVIEWER_PERF_V2=1`）前仍使用舊版搜尋／索引效能模式。**Windows：** 安裝時勾選 **Clear existing cache**（或執行 `RAWviewer.exe` 旁的 `clear_cache.bat`）。**macOS：** 使用發行 zip 內的 **Clear Cache.command**／`clear_macos_cache.sh`。不會刪除相片或 XMP。
2. 開啟混合 ARW／CR3／NEF（含 HE\*）：方向鍵瀏覽、縮放至 100%、確認方向正確。
3. 以 **1–5** 評分、以星級篩選圖庫、確認 sidecar。
4. 開啟 Adjust（**E** 或滑桿按鈕）：試白平衡預設、裁切、Dodge/Burn、Heal、暈影／去霧、Creative LUT；儲存後確認 RAW 旁出現 XMP sidecar。

---

## 較早版本

2.5 及更早版本的發行說明請見英文版 [`RELEASE_NOTES.md`](RELEASE_NOTES.md)。
