# 使用 Agentic LLM Pipeline 進行 Oracle 到 Trino 的 SQL 轉換

## 1. 專案目標

本專案旨在解決一個複雜的技術挑戰：將包含大量程序性 PL/SQL 邏輯的 Oracle SQL，自動化遷移至現代化的 Trino SQL 方言。

此解決方案的核心挑戰在於：
- **複雜性**：原始碼品質不一，且嚴重依賴 Oracle 特有的程序性邏輯（如 `CURSOR`, `DECODE`, `NVL` 等）。
- **環境限制**：缺乏可供比對的 Trino `ground truth`（真實標竿），也無法在開發或預備環境中執行測試。

為了應對這些挑戰，我們根據提供的研究報告，實現了一個基於 **Agentic AI Pipeline（代理式 AI 管線）** 的端到端解決方案。

## 2. Agentic Pipeline 架構

這個管線將複雜的轉換任務分解為一系列由專門化「代理」執行的結構化步驟，將一個模糊的翻譯問題，轉化為一個透明、可控的工程流程。

整個流程在 `main.py` 中實現，包含以下五個核心階段：

#### **階段 A: Pre-Normalize (預處理正規化)**
- **代理角色**: Oracle 分析器 (Analyzer Agent)
- **任務**: 解析原始的 Oracle SQL 腳本，使用正則表達式分離純粹的 `SELECT`, `UPDATE`, `INSERT` 等 SQL 語句和程序性的 `PL/SQL` 代碼塊（如 `FUNCTION`, `PROCEDURE`）。這一步驟為後續處理提供了乾淨、結構化的輸入。

#### **階段 B: Canonicalization (標準化)**
- **代理角色**: 重構策略師 (Refactoring Strategist)
- **任務**: 此階段的核心是「模式映射」。它會將 `Pre-Normalize` 階段輸出的 SQL 中所有 Oracle 特有的函式和語法，轉換為通用的 ANSI SQL 標準。這是一個基於規則的轉換，例如：
  - `NVL(a, b)` → `COALESCE(a, b)`
  - `DECODE(val, 'A', 1, 'B', 2, 0)` → `CASE val WHEN 'A' THEN 1 WHEN 'B' THEN 2 ELSE 0 END`
  - `SYSDATE` → `CURRENT_TIMESTAMP`
  - `ROWNUM` → `ROW_NUMBER() OVER ()`
- 這一步驟極大地降低了後續 LLM 的翻譯難度。

#### **階段 C: LLM-Translation (LLM 轉換)**
- **代理角色**: Trino 翻譯器 (Translator Agent)
- **任務**: 將標準化後的 SQL 作為輸入，調用一個本地部署的、基於 `transformers` 的大型語言模型（LLM）來生成 Trino SQL。Prompt 的設計包含了明確的指令、方言差異說明以及可選的資料庫綱要資訊，以引導 LLM 產出高品質的結果。

#### **階段 D: Self-Refinement (自我改進)**
- **代理角色**: 驗證代理 (Validation Agent) - *靜態分析部分*
- **任務**: 對 LLM 初步生成的 Trino SQL 進行靜態驗證。檢查點包括：
  - 是否還殘留 Oracle 的關鍵字。
  - 語法結構是否基本完整（如括號是否匹配）。
- 如果發現問題，它會構建一個新的、包含錯誤資訊的 Prompt，要求 LLM 進行修正，從而形成一個迭代改進的迴圈。

#### **階段 E: Feedback Loop & Metrics (回饋與評估)**
- **代理角色**: 驗證代理 (Validation Agent) - *品質評分部分*
- **任務**: 這是整個流程的品質保證環節。在沒有執行環境的情況下，我們使用一系列**量化指標**來評估最終轉換的品質。

## 3. 如何使用

### 3.1 環境設置

1.  確保您已安裝 Python 3.8+。
2.  安裝所有必要的套件：
    ```bash
    pip install -r requirements.txt
    ```
3.  如果您希望使用 GPU 加速，請確保已安裝與您的顯卡驅動相容的 PyTorch 和 CUDA 版本。

### 3.2 執行轉換

1.  打開 `main.py` 檔案。
2.  找到主執行區塊 (`if __name__ == "__main__":`) 中的 `MODEL_PATH` 變數。
3.  **將其值修改為您本地存放 LLM 的路徑**。例如：`MODEL_PATH = "C:/my_models/sql-llama"`。
4.  您可以修改 `sample_oracle_sql` 和 `schema_info` 變數來測試您自己的 SQL。
5.  執行腳本：
    ```bash
    python main.py
    ```

腳本將會依序執行五個階段，並在最後印出詳細的「最終轉換報告」。

## 4. 驗證指標解讀 (Metrics)

由於沒有可執行的 Trino 環境，我們採用報告中提出的多維度評估框架來量化轉換品質。`main.py` 腳本會計算以下核心指標，並匯總成一個 `overall_score`（綜合分數）。

-   **`Syntax Score` (語法分數)**
    -   **計算方式**: 靜態分析，檢查是否存在殘留的 Oracle 語法、括號不匹配等問題。
    -   **解讀**: 分數越高（滿分 1.0），代表生成的 SQL 在語法層面越乾淨、越符合 Trino 標準。

-   **`Semantic Similarity` (語意相似度)**
    -   **計算方式**: 比較轉換前後的 SQL 文本中，非通用關鍵字（如表名、欄位名）的 Jaccard 相似度。
    -   **解讀**: 這是一個語意等價的**代理指標**。分數越高，代表轉換後的 SQL 很可能保留了原始查詢的所有核心業務對象，沒有遺漏關鍵的表或欄位。

-   **`Function Conversion Rate` (函式轉換率)**
    -   **計算方式**: 計算原始 SQL 中的 Oracle 特有函式（`NVL`, `DECODE` 等）在轉換後被成功移除的比例。
    -   **解讀**: 1.0 代表所有已知的 Oracle 函式都已被成功轉換為 ANSI 標準，這是非常重要的成功標誌。

-   **`Code Quality Score` (程式碼品質分數)**
    -   **計算方式**: 一個簡化的指標，比較轉換前後的程式碼行數。如果行數減少或持平，則認為品質提升。
    -   **解讀**: 旨在量化程式碼是否變得更簡潔。將程序性的迴圈邏輯轉換為宣告式的集合操作，通常會使程式碼更精簡。

-   **`Overall Score` (綜合分數)**
    -   **計算方式**: 上述所有指標的加權平均值。
    -   **解讀**: 這是對單次轉換的最終量化評分。您可以設定一個**品質門檻**（例如 `0.85`），任何低於此分數的轉換都應被標記出來，交由開發人員進行人工審核。這套機制確保了大規模遷移的品質可控性。
