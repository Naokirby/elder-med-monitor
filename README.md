# 長者用藥監測系統 v0.3

依《長者用藥監測系統：實作規格書》實作。攝影機偵測到長者手腕持續靠近藥物／食物時，擷取 **1 張關鍵影格**，
以個人化 RAG 檢索長者用藥的交互作用證據，再交給 VLM 輸出結構化風險判斷，最後提醒長者並通知家人。

```
鏡頭 ─▶ 模組一 Edge Vision Trigger ─▶ 模組二 Personalized RAG ─▶ 模組三 VLM ─▶ 通知
        YOLO11n / YOLO-World            BGE-M3 + ChromaDB          Gemini / GPT /     長者提醒
        + YOLO-Pose（手腕）              混合檢索 top-k (E1..Ek)     Qwen3-VL-4B /      家人通知
        連續 N 幀 < 門檻才觸發                                        規則推理（離線）    JSONL 紀錄
```

> 準確率、時間與樣本結果的完整評估：見 [EVALUATION_REPORT.md](EVALUATION_REPORT.md)（重跑：`python scripts/benchmark.py`）。

## 快速開始（Windows PowerShell）

```powershell
cd "專案資料夾路徑\長者用藥監測系統"   # 例如 $HOME\Desktop\長者用藥監測系統
.\.venv\Scripts\Activate.ps1          # 已建立好的虛擬環境（套件已裝好）
$env:PYTHONIOENCODING="utf-8"
```

重新安裝時：`python -m venv .venv`，再 `pip install -r requirements.txt`。

**開啟主畫面（有長者資料、提醒卡、語音的那個視窗）就用這行：**

```powershell
python -m elder_med_monitor app
```

（`demo` 是更早的純鏡頭視窗，沒有長者資料、語音和新增／編輯，現在不用它；說明見文件最後的[舊版](#舊版純-opencv-視窗demo)一節。）

| 指令 | 用途 |
|---|---|
| `python -m elder_med_monitor app` | **主畫面**：鏡頭＋長者資料＋提醒卡＋語音（見下方「開啟主畫面」） |
| `python -m elder_med_monitor app --source sim` | 主畫面，但不開鏡頭，播放合成情境 |
| `python -m elder_med_monitor offline --meds data/medications/elder_001.json --items 柚子 --json-only` | 離線原型（規格書建議第 1 步），輸出三欄位 JSON |
| `python -m elder_med_monitor offline --meds data/medications/elder_001.json --image 照片.jpg` | 用 YOLO 從照片偵測食物再判斷 |
| `python -m elder_med_monitor simulate` | 跑 14 個合成情境（不需鏡頭），印出完整流程結果 |
| `python -m elder_med_monitor evaluate` | 計算漏報率、誤報數、風險正確率、延遲，存到 `outputs/evaluation.json` |
| `python -m elder_med_monitor eval-videos` | 用真實拍攝的影片評估漏報、誤報、錯誤提醒、風險正確率（影片清單與拍攝建議見 `data/eval_videos/README.md`） |
| `python -m elder_med_monitor run --meds data/medications/elder_001.json --source 0` | 即時、不開視窗：結果只印在終端機（攝影機 0 或影片檔） |
| `python -m pytest` | 執行全部測試 |

共用參數：`--config config/default.json`、`--vlm rule|gemini|openai|qwen-local`、`--embedder auto|bge-m3|hashing`、
`--detector yolo-world|yolo11n`、`--no-save-keyframe`（完全不存影像）。

輸出約定：stdout 只放結果（JSON 或比對摘要），通知訊息與提示寫到 stderr，方便用 `> result.json` 存檔或交給其他程式。
用藥檔案不存在或格式錯誤時，會顯示是哪個檔案、哪一行／哪個欄位有問題（結束碼 2），不會直接噴出 traceback。

雲端 VLM 需先設定金鑰：`$env:GEMINI_API_KEY="..."` 或 `$env:OPENAI_API_KEY="..."`。

輸出範例（規格書格式）：

```json
{
  "risk_level": "high",
  "reason": "偵測到柚子，與長者的用藥「辛伐他汀 Simvastatin」有交互作用：降血脂藥（他汀類）血中濃度上升，增加肌肉痠痛、橫紋肌溶解的風險。建議：服用期間避免食用柚子、葡萄柚及其果汁",
  "evidence": ["E1", "E2"]
}
```

## 使用情境：一台裝置對應一位長者

依投影片的架構，系統裝在長者家中，安裝時就以 `--meds` 設定**這位長者的用藥檔案**（個人化 RAG 檢索的就是這份用藥）。
鏡頭只需要判斷「手拿的是什麼食物／藥物」，不做身分辨識，觸發後當下提醒。

`data/medications/` 裡的長者（王阿嬤、李阿公、陳奶奶、展示用長者）都是**合成的示範資料**，用來測試不同用藥組合；
實際使用時換成那位長者自己的用藥檔案即可。

**新增或修改長者**：在圖形介面上方按「＋ 新增」或「✎ 編輯」，填姓名、年齡、疾病、通知對象，再從清單選藥（清單是知識庫裡有的 26 種藥，系統用學名比對，藥物類別會自動帶入）。存檔後寫入 `data/medications/elder_<編號>.json`，監測立即改用新資料。清單外的藥也可以加，但會標示「系統不會針對它提醒」。

同一種食物對不同用藥的結果不同，例如綠花椰菜只和抗凝血劑 Warfarin 有交互作用：

| 指令 | 結果 |
|---|---|
| `offline --meds data/medications/elder_002.json --items 綠花椰菜`（有 Warfarin） | medium，提醒長者並通知家人 |
| `offline --meds data/medications/elder_demo.json --items 綠花椰菜`（沒有 Warfarin） | uncertain：「有偵測到綠花椰菜，但知識庫中沒有它與目前用藥的交互作用資料…」，只記錄、不提醒 |

uncertain 的理由會區分「沒偵測到食物」和「有偵測到，但和目前用藥無關」，避免誤以為是偵測失敗。

## 開啟主畫面（圖形介面＋語音提醒）

平常展示、實際使用都用這個指令，開出來的就是有「長者資料、提醒卡、今日紀錄、語音」的視窗：

```powershell
python -m elder_med_monitor app                                            # 開筆電鏡頭，預設長者＝展示用長者
python -m elder_med_monitor app --meds data/medications/elder_002.json     # 開鏡頭，一開始就選李阿公（之後也可在視窗上方切換）
python -m elder_med_monitor app --source sim                               # 沒有鏡頭／道具：播放合成情境
python -m elder_med_monitor app --source sim:pomelo_statin --meds data/medications/elder_001.json
```

關閉：直接按視窗右上角 ✕。

視窗內容：

| 區塊 | 內容 |
|---|---|
| 上方 | 長者選單（可直接切換，不用重開）、「✎ 編輯」「＋ 新增」長者、監測狀態、時間 |
| 鏡頭畫面 | 偵測框（藍＝食物、橘＝藥物）、手腕紅點、連線變綠代表夠近；只畫系統實際採用的偵測（信心 ≥ 0.35） |
| 提醒卡 | 風險等級（紅＝高、橘＝中、綠＝低、灰＝無法確定）、理由、相關用藥、依據的證據編號、觸發當下的影格縮圖 |
| 右側 | 長者資料與用藥、目前偵測（每個物品的連續幀數進度，判斷過的顯示「✓ 已判斷」）、今日紀錄（點一下可回顧） |
| 下方 | 來源、偵測模型、語意模型狀態、語音；距離門檻、連續幀數、語速（拖動立即生效） |

**啟動時間**：鏡頭畫面約 5 秒出現；模型載入、暖機完成後，上方狀態變成「監測中」（約 12～20 秒），之後手拿食物才會開始累積進度。
畫面 30 FPS，辨識每秒約 4 次，N=5 約 1.2 秒觸發。語意模型（BGE-M3）在背景載入的期間，系統先只用「長者用藥 × 食物」的精確比對來判斷，
不需要等待；評估顯示有效證據全部來自精確比對，所以風險結果相同。

預設長者是展示用長者 `data/medications/elder_demo.json`（降血脂藥、保鉀利尿劑、甲狀腺素、安眠藥），拿這些東西可看到不同結果：

| 拿起 | 預期結果 |
|---|---|
| 香蕉 | 中度風險（保鉀利尿劑） |
| 咖啡杯 | 中度風險（甲狀腺素） |
| 酒瓶 | 高風險（安眠藥） |
| 柳橙 | 低風險（只記錄，不通知） |
| 蘋果 | uncertain（沒有證據） |

小技巧：
- 鏡頭拍到「上半身＋桌面」，手肘到手腕要入鏡，YOLO-Pose 才找得到手腕。
- 光線充足、背景單純；物品不要太小。
- 拿著食物仍沒反應 → 下方滑桿放寬距離門檻或減少連續幀數；也可啟動時加 `--threshold 0.18 --n 3`。
- 太敏感（手只是經過就觸發）→ 收緊：`--threshold 0.08 --n 8`。
- 換成 COCO 模型（香蕉、蘋果、柳橙、杯子較穩）：`--detector yolo11n`。
- 外接鏡頭：`--source 1`；也可用影片檔：`--source 影片.mp4`。
- 換成雲端 VLM 判斷：先設 `$env:GEMINI_API_KEY="..."`，再加 `--vlm gemini`。
- 不要鏡像（畫面左右不翻轉）：`--no-mirror`。

語音提醒：
- 使用 Windows 內建的台灣中文語音（Microsoft Hanhan），離線運作，文字不會上傳。
- **只有高風險、中度風險會念出來**（「○○，請先暫停。偵測到…」，有通知家人時會加一句「已同時通知家人」）；低風險、無法確定只顯示與記錄。
- 按「✓ 我知道了」停止語音；沒有人確認時，15 秒後會再提醒一次（只再一次）。「🔊 再念一次」可重播。
- 下方「語音提醒」可隨時關閉；啟動時加 `--no-tts` 也可關閉。語速可在下方滑桿即時調整，或啟動時加 `--rate 0`（較慢）～`--rate 5`（較快），預設 2。
- 念不出中文時：Windows 設定 → 時間與語言 → 語音 → 新增「中文（台灣）」語音。

模型與快取：
- 模型都在本機，不會重新下載。終端機出現 `Loading weights 0/391` 是在把模型讀進記憶體，不是下載。
- YOLO-World 設定好類別的版本存在 `cache/`，知識庫向量存在 `cache/chroma`，不必每次重算。
- 修改知識庫或偵測類別時會自動重建快取；也可以直接刪除 `cache/` 資料夾，下次啟動會重新建立。

## 專案結構

```
elder_med_monitor/
  config.py            所有「待確認」參數（N、距離門檻、k、模型、通知管道）集中於此
  schemas.py           Detection / Person / TriggerEvent / Evidence / RiskAssessment
  edge/trigger.py      模組一：觸發規則（連續 N 幀、冷卻期、只保留 1 張關鍵影格）
  edge/detector.py     YOLO11n / YOLO-World / YOLO-Pose 介接
  edge/verify.py       交叉確認：要提醒前用 YOLO11n 再確認一次物品
  edge/labels.py       偵測類別 → 中文品項（藥盒、柚子…）
  rag/embedder.py      BGE-M3；沒有模型時退回字元 n-gram 雜湊嵌入
  rag/store.py         ChromaDB（本地端；設定 chroma_path 可持久化並重用）；備援為 numpy 記憶體版
  rag/retriever.py     模組二：混合檢索（用藥精確比對＋規則語意搜尋＋相似項目擴充）
  vlm/prompt.py        「醫療審查者」角色提示詞
  vlm/guard.py         防幻覺：移除不存在的證據編號、無有效證據強制 uncertain、等級不得高於證據
  vlm/backends.py      模組三：規則推理（離線）、Gemini、OpenAI、Qwen3-VL-4B 本地
  notify/notifier.py   長者提醒／家人通知（console、JSONL、webhook）
  system.py            串接整個流程；用藥檔案讀取與驗證
  profiles.py          新增／編輯長者：用藥清單（來自知識庫）、驗證、存檔
  profile_editor.py    介面上的「新增／編輯長者」表單
  simulation.py        合成情境（手腕軌跡＋偵測結果＋示意影格）
  video_eval.py        真實影片評估（eval-videos 指令）
  demo.py              舊版純 OpenCV 鏡頭視窗（demo 指令，備用）
  app.py               主畫面（app 指令，Tkinter）：鏡頭、長者資料、提醒卡、今日紀錄、語音
  tts.py               語音提醒：Windows 內建中文語音（離線）
  cli.py               命令列
data/
  medications/        合成用藥紀錄 3 位長者（E001 降血脂＋降血壓、E002 抗凝血＋糖尿病＋甲狀腺、E003 骨鬆＋安眠藥）
  knowledge_base/     藥物－食物交互作用知識庫 20 條、食物同義詞／相似項目表
config/default.json   預設設定
scripts/benchmark.py  產生評估數據（準確率、時間、真實影像）→ outputs/benchmark.json
cache/                啟動加速用的快取（YOLO-World 類別、知識庫向量），可隨時刪除
models/               已下載的 YOLO 權重
tests/                116 個測試
outputs/              測試結果、評估報告、通知紀錄、關鍵影格
```

## 規格書對照

| 規格書要求 | 實作 |
|---|---|
| 只在手腕持續靠近藥物或食物時觸發 | `TriggerRule`：手腕到物品框的正規化距離連續 N 幀 < 門檻 |
| 只擷取 1 張關鍵影格、不連續錄影 | 連續區間內只在記憶體保留「最佳 1 張」，觸發後交出並釋放；可用 `--no-save-keyframe` 完全不落地 |
| YOLO11n、YOLO-World、YOLO-Pose | `UltralyticsAnalyzer`，已以真實權重在 CPU 測試 |
| BGE-M3＋ChromaDB | 已實測 BGE-M3 + ChromaDB（本地端、關閉遙測） |
| 混合檢索、加入相似項目（柳橙↔柚子） | 用藥精確比對 + 語意搜尋 + `food_aliases.json` 的 similar 擴充 |
| top-k 證據標 E1、E2… | `Evidence.eid`；排序：命中層級 → 風險等級 → 語意分數 |
| VLM 輸出 risk_level / reason / evidence | 所有後端都經 `guard.validate()` 統一格式 |
| 沒有有效證據時回答 uncertain | 規則推理＋guard 雙重保證，雲端模型亂引用也會被擋下 |
| 醫療審查者提示詞 | `vlm/prompt.py` |
| 雲端 Gemini/GPT 與本地 Qwen3-VL-4B 比較 | 三個後端可用 `--vlm` 切換；雲端失敗時自動退回規則推理 |
| 低誤報 | 連續 N 幀、冷卻期、uncertain 不通知家人、相似項目只命中時回答 uncertain |
| 快速通知家人 | high / medium 通知家人，並標註「長者獨居」 |

## v0.3 更新紀錄

- 新增圖形介面＋語音提醒（`app` 指令）：圓角卡片、風險燈號、長者資料、偵測進度、今日紀錄。
- 鏡頭畫面與 YOLO 辨識分成兩條執行緒：筆電鏡頭畫面 30 FPS，辨識每秒約 4 次（見評估報告 5.4 節）。
- 語速預設改為 2，介面上可用滑桿即時調整。
- 開始監測前先讓 YOLO 暖機（約 5 秒），狀態顯示「監測中」後，手拿食物就會立刻累積進度。
- 測試不再寫入 `outputs/notifications.jsonl`（真實使用的紀錄）。
- **交叉確認**：即時模式（`app`、`demo`、`run`）要發出高／中風險提醒前，用 YOLO11n 再看一次關鍵影格；同一位置看到明顯不同的食物（例如 YOLO-World 說「酒」、YOLO11n 說「香蕉」）就不提醒，改記為無法確定。之前那次「香蕉 → 酒」的誤報可擋下，其他 7 張正確辨識不受影響（見評估報告 4.5 節）。可在設定檔用 `"detector": {"cross_check": false}` 關閉。
- 通知紀錄（`outputs/notifications.jsonl`）每筆標上來源 `source`（camera／video／image／sim／offline）與物品 `item`，分析時可以只看真實使用（camera、video）。v0.3 以前沒有來源的舊紀錄已封存為 `outputs/notifications_before_v0.3.jsonl`。
- `offline --image` 由 YOLO 偵測時，也和即時模式一樣做交叉確認。
- **真實影片評估**（`eval-videos`）：把拍好的影片放進 `data/eval_videos/`、在 `labels.csv` 寫上手上拿的物品，就能算出漏報、誤報、錯誤提醒次數與觸發時間，並產生可貼進報告的表格。影片含人臉，不會上傳 GitHub。
- **在介面上新增／編輯長者**：不用手動改 JSON；用藥從知識庫的藥物清單選，避免學名打錯而比對不到。

## v0.2 更新紀錄

- uncertain 的理由說清楚「有偵測到某食物，但與目前用藥無關」或「沒有偵測到食物」，避免誤以為偵測失敗。
- 修正：同一程序內建立第二個檢索器會刪掉第一個的 ChromaDB collection（`NotFoundError`）→ 每個實例使用獨立 collection。
- 修正：設定 `rag.chroma_path` 時每次啟動都清空重建 → 改以「知識庫內容＋嵌入模型」雜湊命名，內容沒變就直接重用。
- 用藥檔案驗證：檔案不存在、JSON 錯誤、缺欄位都顯示清楚的錯誤；可讀含 BOM 的檔案；多餘欄位不再造成崩潰。
- BGE-M3 已下載時直接從本機載入，不再連線 Hugging Face（居家離線可用）。
- 手腕與食物的距離門檻由 0.06 放寬為 0.12（實測拿著食物時常感應不到）。
- 即時模式在 BGE-M3 背景載入完成前，先只用精確比對判斷，不再等待（第一次提醒從約 38 秒縮短到約 15 秒）。
- 加快啟動（約 40 秒 → 14 秒）：YOLO-World 類別快取、知識庫向量預設存到 `cache/chroma`、即時模式在背景載入 BGE-M3。
- 通知訊息改寫到 stderr，stdout 保持乾淨的 JSON。

## 第一版的限制

1. **待確認參數用暫定值**：N=5、距離門檻 0.12（對角線比例；v0.1 為 0.06，實測拿著食物時常感應不到而放寬）、k=5、冷卻 90 幀。要用情境影片調整。
2. **真實影片還不多**：觸發機制主要用合成情境測試；真實影像目前只有 8 張照片與鏡頭實測（見評估報告 4.5、5.4 節）。
   `eval-videos` 工具已完成，要拍更多影片（見 `data/eval_videos/README.md`）才能算出可信的漏報率、誤報率。
3. **雲端 VLM 未實際呼叫**：沒有 API 金鑰，只用假 HTTP 驗證請求格式與回應解析。填入金鑰即可用。
4. **Qwen3-VL-4B 未執行**：程式已寫好，但需要 transformers 與 GPU，本機（無 NVIDIA GPU）未測。
5. **規則推理器看不到影像**：無法像 VLM 一樣分辨柚子與柳橙；遇到只能「相似命中」的情況會回答 uncertain。
6. **知識庫為示範資料**：20 條規則依常見交互作用整理，未經藥師審核，不可作為醫療建議。
7. **通知管道**：長者端有語音提醒（`app`）；家人端目前為終端機＋JSONL＋通用 webhook，LINE／App 待決定後再接。
8. **不做身分辨識**（設計決定）：一台裝置對應一位長者，用藥檔案在安裝時以 `--meds` 指定。

## 舊版：純 OpenCV 視窗（demo）

```powershell
python -m elder_med_monitor demo
```

這是做圖形介面（`app`）之前的展示視窗，只有鏡頭畫面和疊在上面的文字：沒有長者資料、提醒卡、今日紀錄、語音，也不能新增／編輯長者。
辨識流程和 `app` 相同（同樣有暖機與交叉確認），留著當作備用。左上顯示連續幀進度（例如 `香蕉：■■■□□ 3/5`），
觸發後下方出現風險提醒 6 秒。按 **q** 離開。參數和 `app` 一樣可用 `--meds`、`--source`、`--threshold`、`--n`。
