# 測試報告（v0.2，2026-12-14；v0.1 為 2026-11-30）

環境：Windows 11、Python 3.12.10、CPU（無 GPU）、ultralytics + torch CPU、chromadb 1.5.9、sentence-transformers（BGE-M3）

## 1. 自動化測試：83 / 83 通過

完整輸出：`outputs/test_results.txt`

| 檔案 | 數量 | 測什麼 |
|---|---|---|
| `tests/test_trigger.py` | 13 | 距離計算、剛好 N 幀觸發、中斷重算、手腕缺失／低信心、非目標類別、冷卻期、只保留 1 張影格並釋放、雙手、門檻邊界 |
| `tests/test_rag.py` | 16 | 嵌入、ChromaDB 與記憶體版一致、同義詞／相似項目、柚子＋他汀類為 E1、只用長者自己的用藥、top-k（ChromaDB 與記憶體兩種都跑） |
| `tests/test_vlm.py` | 14 | 三欄位輸出、無證據 → uncertain、相似命中 → uncertain、柳橙 → low、防幻覺（假編號、無證據、等級上限、格式錯誤）、Gemini/OpenAI 請求格式（假 HTTP）、失敗備援 |
| `tests/test_pipeline.py` | 22 | 14 個情境端到端、通知分級、每事件只存 1 張影格、隱私模式不存檔、JSONL 紀錄、離線原型、設定檔、評估指標、CLI |
| `tests/test_yolo.py` | 4 | 真實 YOLO11n、YOLO-Pose（偵測到手腕）、YOLO-World 開放詞彙在 CPU 執行，並接上觸發規則 |
| `tests/test_demo.py` | 5 | 鏡頭展示：中文疊圖與提醒橫幅、觸發進度、展示用長者各物品的風險、真實模型不開視窗執行（約 8 FPS） |
| v0.2 新增（分散在上列檔案） | 9 | 背景載入 BGE-M3（等待、失敗時改用備援並重建向量）、YOLO-World 類別快取（結果與即時計算相同）、兩個 ChromaDB 檢索器互不干擾、持久化 ChromaDB 重用、uncertain 理由區分「有偵測到但無關」與「沒偵測到」、用藥檔案錯誤訊息（不存在／JSON 錯誤／缺欄位／BOM／多餘欄位）、CLI stdout 為純 JSON、找不到用藥檔案時結束碼 2 |

## 2. 情境評估（BGE-M3 + ChromaDB + 規則推理）

指令：`python -m elder_med_monitor evaluate --config config/default.json --embedder bge-m3`（結果：`outputs/evaluation.json`）

| 情境 | 說明 | 預期觸發 | 實際 | 預期風險 | 實際 | 結果 |
|---|---|---|---|---|---|---|
| pomelo_statin | 服用降血脂藥的長者拿起柚子（規格書典型情境） | 1 | 1 | high | high | 通過 |
| pick_pill_pomelo_on_table | 長者拿藥盒，桌上有柚子 | 1 | 1 | high | high | 通過 |
| orange_statin | 服用降血脂藥的長者拿柳橙（與柚子區分） | 1 | 1 | low | low | 通過 |
| apple_no_evidence | 拿蘋果，知識庫無相關證據 | 1 | 1 | uncertain | uncertain | 通過 |
| spinach_warfarin | 服用抗凝血劑的長者拿菠菜 | 1 | 1 | medium | medium | 通過 |
| milk_levothyroxine | 服用甲狀腺素的長者拿牛奶 | 1 | 1 | medium | medium | 通過 |
| wine_lorazepam | 服用安眠藥的長者拿酒 | 1 | 1 | high | high | 通過 |
| coffee_alendronate | 服用骨鬆藥的長者拿咖啡 | 1 | 1 | medium | medium | 通過 |
| pomelo_no_interacting_med | 長者沒有服用會與柚子交互作用的藥 | 1 | 1 | uncertain | uncertain | 通過 |
| brief_pass | 手只短暫掠過柚子（少於 N 幀） | 0 | 0 | — | — | 通過 |
| flicker_contact | 手反覆短暫碰觸（每次 3 幀） | 0 | 0 | — | — | 通過 |
| hand_far_away | 手一直在遠處 | 0 | 0 | — | — | 通過 |
| pose_missing | 姿態偵測不到手腕 | 0 | 0 | — | — | 通過 |
| long_hold_once | 長時間拿著柚子 → 只觸發一次 | 1 | 1 | high | high | 通過 |

| 指標 | 數值 |
|---|---|
| 觸發召回率／漏報率 | 100% / 0% |
| 誤觸發（含重複觸發） | 0 |
| 負面情境正確 | 4 / 4 |
| 風險等級正確率 | 100%（10 / 10） |
| 觸發規則運算 | 約 0.016 ms／幀 |
| 觸發後整條流程（RAG＋推理＋通知，BGE-M3 on CPU） | 約 330 ms（v0.1）／414 ms（v0.2 重測，本機） |

## 3. 解讀與注意

- 以上結果來自**合成情境**（偵測結果是程式產生的），驗證的是邏輯正確；真實鏡頭下的辨識率、誤報率需要錄情境影片後再量。
- 延遲不含 YOLO 推論與 VLM 呼叫；雲端 VLM 通常再加 1–3 秒。
- 開發中修正的問題：(1) 同一層級的證據中，medium 規則曾排在 high 規則之前 → 改為「命中層級 → 風險等級 → 語意分數」排序；
  (2) 每個查詢句分開做嵌入導致 BGE-M3 延遲 736 ms → 改成批次嵌入後約 330 ms；(3) 模擬時關鍵影格檔名重複 → 改用時間戳記命名。

## 4. v0.2 實測

| 測試 | 指令 | 結果 |
|---|---|---|
| 情境評估（BGE-M3） | `evaluate --embedder bge-m3` | 14/14 通過，指標與 v0.1 相同 |
| 綠花椰菜照片（YOLO11n、YOLO-World 都測） | `offline --meds data/medications/elder_002.json --image outputs/keyframes/E002_…_綠花椰菜_f0.jpg` | 兩種偵測器都偵測到綠花椰菜 → medium（Warfarin） |
| 同一食物、沒有相關用藥的長者 | `offline --meds data/medications/elder_demo.json --items 綠花椰菜` | uncertain，理由寫明「有偵測到綠花椰菜，但…沒有交互作用資料」 |
| BGE-M3 離線載入 | `offline … --embedder bge-m3` | 不再出現 HF Hub 連線警告 |
| 鏡頭啟動時間 | `demo --source 圖片 --no-window --max-frames 1` | 約 14 秒（原本各階段合計約 42 秒：PyTorch 4 秒、YOLO-World 7.5 秒、BGE-M3 18.5 秒、知識庫向量 10 秒） |
| 啟動後立刻觸發 | 背景載入未完成時查詢 | 自動等待 BGE-M3 載完，結果正確（medium） |

v0.2 發現並修正的問題：
1. 同一程序內建立第二個 `PersonalizedRetriever`（ChromaDB 記憶體模式）會刪除第一個的 collection，第一個再查詢即 `NotFoundError`
   → 每個實例獨立 collection（`test_two_chroma_retrievers_do_not_clobber`）。
2. `chroma_path` 持久化模式每次啟動都會清空重建，等於沒有持久化 → 改以內容雜湊命名並重用（`test_persistent_chroma_reused`）。
3. `offline --json-only` 的 stdout 混有通知文字，無法直接當 JSON 解析 → 通知改寫到 stderr（`test_cli_stdout_is_pure_json`）。
