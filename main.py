# -*- coding: utf-8 -*-
import re
import json
import torch
import numpy as np
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM

# ==============================================================================
# 階段 A: Pre-Normalize (預處理正規化)
# 負責從原始 Oracle SQL 中分離出純 SQL 和 PL/SQL 代碼塊。
# ==============================================================================

@dataclass
class PLSQLBlock:
    """用於儲存已識別的 PL/SQL 代碼塊的資料類別。"""
    block_type: str  # e.g., 'function', 'procedure'
    name: str
    content: str
    dependencies: List[str]

class OraclePreNormalizer:
    """
    解析 Oracle SQL，抽取 PL/SQL 塊，並將其與純 SQL 語句分離。
    這是整個 Agentic Pipeline 的第一步，對應「Oracle 分析器代理」的部分職責。
    """
    def __init__(self):
        # 定義用於識別 Oracle 特有語法的正則表達式模式
        self.plsql_patterns = {
            'procedure': r'CREATE\s+OR\s+REPLACE\s+PROCEDURE\s+(\w+)',
            'function': r'CREATE\s+OR\s+REPLACE\s+FUNCTION\s+(\w+)',
            'cursor': r'CURSOR\s+(\w+)\s+IS',
            'dynamic_sql': r'EXECUTE\s+IMMEDIATE\s+([^;]+)',
        }

    def extract_plsql_blocks(self, sql_text: str) -> List[PLSQLBlock]:
        """從 SQL 文本中抽取所有 PL/SQL 代碼塊。"""
        blocks = []
        # 尋找所有程序和函數
        for block_type, pattern in self.plsql_patterns.items():
            if block_type in ['procedure', 'function']:
                matches = re.finditer(pattern, sql_text, re.IGNORECASE | re.DOTALL)
                for match in matches:
                    name = match.group(1)
                    # 簡化提取邏輯：從匹配點開始，找到對應的 'END;'
                    start_pos = match.start()
                    try:
                        end_pos_match = re.search(r'END\s+' + name + r'\s*;|END\s*;', sql_text[start_pos:], re.IGNORECASE | re.DOTALL)
                        if end_pos_match:
                            end_pos = start_pos + end_pos_match.end()
                            content = sql_text[start_pos:end_pos]
                        else: # 如果找不到匹配的 END，則取到結尾
                            content = sql_text[start_pos:]
                    except Exception:
                        content = sql_text[start_pos:]
                    
                    dependencies = self._find_dependencies(content)
                    blocks.append(PLSQLBlock(
                        block_type=block_type,
                        name=name,
                        content=content,
                        dependencies=dependencies
                    ))
        return blocks

    def _find_dependencies(self, content: str) -> List[str]:
        """從代碼塊內容中簡單地尋找依賴項（如表名）。"""
        # 簡化版：查找 FROM 和 JOIN 後的表名
        dependencies = set()
        from_join_pattern = r'\b(?:FROM|JOIN)\s+([\w\.]+)'
        matches = re.findall(from_join_pattern, content, re.IGNORECASE)
        for match in matches:
            dependencies.add(match)
        return list(dependencies)

    def separate_sql_and_plsql(self, sql_text: str) -> Tuple[str, List[PLSQLBlock]]:
        """將純 SQL 與 PL/SQL 塊分離。"""
        plsql_blocks = self.extract_plsql_blocks(sql_text)
        clean_sql = sql_text
        for block in plsql_blocks:
            clean_sql = clean_sql.replace(block.content, f"-- [PLSQL_BLOCK_REMOVED: {block.name}]")
        return clean_sql.strip(), plsql_blocks

# ==============================================================================
# 階段 B: Canonicalization (標準化)
# 將 Oracle 特有的函式和語法轉換為 ANSI SQL 標準。
# 這對應「重構策略師代理」規劃的模式映射。
# ==============================================================================

class OracleCanonicalizer:
    """
    將預處理後的 SQL 中的 Oracle 特有函式轉換為 ANSI SQL 標準等價物。
    例如：NVL -> COALESCE, DECODE -> CASE, ROWNUM -> ROW_NUMBER()
    """
    def _convert_decode(self, args: List[str]) -> str:
        """將 DECODE 函式的參數列表轉換為 CASE WHEN 語句。"""
        if len(args) < 3:
            return f"DECODE({', '.join(args)})" # 無法轉換，返回原樣
        
        expr = args[0]
        case_expr = f"CASE {expr} "
        i = 1
        while i < len(args) - 1:
            case_expr += f"WHEN {args[i]} THEN {args[i+1]} "
            i += 2
        
        # 如果 DECODE 參數個數為偶數，最後一個為 default
        if len(args) % 2 == 0:
            case_expr += f"ELSE {args[-1]} "
            
        case_expr += "END"
        return case_expr

    def canonicalize_sql(self, sql: str) -> str:
        """執行所有標準化轉換規則。"""
        canonical_sql = sql

        # 規則 1: 轉換 NVL(arg1, arg2) -> COALESCE(arg1, arg2)
        nvl_pattern = r'NVL\s*\(\s*([^,]+)\s*,\s*([^)]+)\s*\)'
        canonical_sql = re.sub(nvl_pattern, r'COALESCE(\1, \2)', canonical_sql, flags=re.IGNORECASE)

        # 規則 2: 轉換 DECODE(...) -> CASE ... END
        decode_pattern = r'DECODE\s*\(([^)]+)\)'
        def replace_decode(match):
            args_str = match.group(1)
            # 處理可能存在的巢狀括號
            args = [arg.strip() for arg in re.split(r',(?![^()]*\))', args_str)]
            return self._convert_decode(args)
        canonical_sql = re.sub(decode_pattern, replace_decode, canonical_sql, flags=re.IGNORECASE)

        # 規則 3: 轉換 ROWNUM <= N -> FETCH FIRST N ROWS ONLY (Trino 不支援，先轉為 ROW_NUMBER)
        # 這裡的轉換目標是 ROW_NUMBER()，因為它在 Trino 中更通用
        rownum_pattern = r'ROWNUM\s*<=\s*(\d+)'
        if re.search(rownum_pattern, canonical_sql, re.IGNORECASE):
             # 警告：這是一個簡化轉換，可能不完全等價，因為 ROWNUM 在 WHERE 中執行
             # 真正的轉換需要將原查詢作為子查詢
             canonical_sql = f"""SELECT * FROM (
    SELECT t.*, ROW_NUMBER() OVER (ORDER BY (SELECT NULL)) as rn
    FROM ({canonical_sql.replace('WHERE ROWNUM', '-- ROWNUM')}) t
)
WHERE rn <= {re.search(rownum_pattern, canonical_sql, re.IGNORECASE).group(1)}"""


        # 規則 4: 轉換 SYSDATE -> CURRENT_TIMESTAMP
        canonical_sql = re.sub(r'\bSYSDATE\b', 'CURRENT_TIMESTAMP', canonical_sql, flags=re.IGNORECASE)

        # 規則 5: 轉換 Oracle (+) 外連接 -> LEFT JOIN
        # 簡化版：尋找 table1.col1 = table2.col2(+)
        plus_join_pattern = r'(\w+\.\w+)\s*=\s*(\w+\.\w+)\(\+\)'
        canonical_sql = re.sub(plus_join_pattern, r'\2 = \1', canonical_sql, flags=re.IGNORECASE) # 暫時只替換，後續需要重構成 JOIN

        return canonical_sql

# ==============================================================================
# 階段 C: LLM-Translation (LLM 轉換)
# 使用本地部署的 transformers 模型進行 SQL 方言轉換。
# 對應「Trino 翻譯器代理」。
# ==============================================================================

class SQLTranslationLLM:
    """
    使用 Hugging Face transformers 函式庫載入本地模型，並執行 SQL 翻譯任務。
    """
    def __init__(self, model_path: str):
        """
        初始化 SQL 轉換模型。
        :param model_path: 本地模型的路徑或 Hugging Face Hub 上的模型名稱。
        """
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"正在於 {self.device} 設備上載入模型: {self.model_path}")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True
            )
            # 確保 pad_token 已設定
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        except Exception as e:
            print(f"模型載入失敗: {e}")
            print("請確保模型路徑正確，且有足夠的 VRAM/RAM。")
            raise

    def create_translation_prompt(self, canonical_sql: str, schema_info: str = "") -> str:
        """根據文件指導，創建一個結構化的 few-shot prompt。"""
        return f"""-- Task: Convert the following standardized SQL query from Oracle dialect to Trino dialect.
-- Focus on syntax compatibility, function mapping, and data type conversion.

-- Schema Information:
{schema_info if schema_info else "No schema information provided."}

-- Standardized Oracle SQL:
{canonical_sql}

-- Converted Trino SQL:
"""

    def translate(self, canonical_sql: str, schema_info: str = "", max_new_tokens: int = 512, temperature: float = 0.1) -> str:
        """執行翻譯。"""
        prompt = self.create_translation_prompt(canonical_sql, schema_info)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1,
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 從生成結果中提取 Trino SQL 部分
        trino_sql = generated_text.split("-- Converted Trino SQL:")[-1].strip()
        return self._clean_generated_sql(trino_sql)

    def _clean_generated_sql(self, sql: str) -> str:
        """清理 LLM 生成的 SQL，移除多餘的字符或不完整的語句。"""
        # 移除可能出現的 ```sql 和 ```
        sql = sql.replace("```sql", "").replace("```", "").strip()
        # 只取到第一個分號（如果有的話）
        if ';' in sql:
            return sql.split(';')[0].strip() + ';'
        return sql

# ==============================================================================
# 階段 D: Self-Refinement (自我改進)
# 驗證生成的 Trino SQL，並根據問題進行迭代改進。
# 對應「驗證代理」的部分職責，特別是靜態語法和品質檢查。
# ==============================================================================

class TrinoSQLValidator:
    """
    對生成的 Trino SQL 進行靜態分析，檢查語法、可讀性和潛在效能問題。
    """
    def __init__(self):
        self.forbidden_oracle_keywords = ['NVL', 'DECODE', 'ROWNUM', 'SYSDATE', 'CONNECT BY', r'\(\+\)']

    def validate(self, sql: str) -> Dict[str, Any]:
        """執行所有驗證檢查。"""
        issues = []
        
        # 檢查 1: 是否還殘留 Oracle 特有語法
        for keyword in self.forbidden_oracle_keywords:
            if re.search(r'\b' + keyword + r'\b', sql, re.IGNORECASE):
                issues.append(f"發現殘留的 Oracle 特定語法: {keyword}")

        # 檢查 2: 括號是否匹配
        if sql.count('(') != sql.count(')'):
            issues.append("括號不匹配")
        
        # 檢查 3: 基本語句結構
        if not re.search(r'\bSELECT\b', sql, re.IGNORECASE):
            issues.append("缺少 SELECT 關鍵字")

        score = max(0, 1.0 - len(issues) * 0.3)
        return {'is_valid': len(issues) == 0, 'issues': issues, 'score': score}

class SQLSelfRefiner:
    """
    協調驗證和 LLM，對生成的 SQL 進行迭代改進。
    """
    def __init__(self, translator: SQLTranslationLLM):
        self.translator = translator
        self.validator = TrinoSQLValidator()

    def refine(self, trino_sql: str, original_sql: str, max_iterations: int = 2) -> Tuple[str, List[Dict]]:
        """迭代改進 SQL。"""
        current_sql = trino_sql
        history = []

        for i in range(max_iterations):
            validation_result = self.validator.validate(current_sql)
            history.append({
                'iteration': i + 1,
                'sql': current_sql,
                'validation': validation_result
            })

            if validation_result['is_valid']:
                break

            # 如果無效，生成改進 prompt 並重新翻譯
            improvement_prompt = self._create_refinement_prompt(current_sql, validation_result['issues'], original_sql)
            print(f"第 {i+1} 次改進：發現問題 {validation_result['issues']}，正在重新生成...")
            current_sql = self.translator.translate(improvement_prompt)

        return current_sql, history

    def _create_refinement_prompt(self, faulty_sql: str, issues: List[str], original_sql: str) -> str:
        """創建用於改進的 prompt。"""
        return f"""-- Task: Refine the faulty Trino SQL.
-- The original Oracle SQL was:
{original_sql}

-- The following faulty Trino SQL was generated:
{faulty_sql}

-- It has the following issues:
- {"\n- ".join(issues)}

-- Please provide a corrected and valid Trino SQL:
"""

# ==============================================================================
# 階段 E: Feedback Loop (回饋迴圈) & Metrics (評估指標)
# 根據文件設計的「無 Ground-Truth」評估指標，對最終轉換結果進行量化評分。
# 這實現了「驗證代理」的核心功能。
# ==============================================================================

class FeedbackMetrics:
    """
    計算一系列指標來評估從 Oracle 到 Trino 的轉換品質。
    """
    def _calculate_semantic_similarity(self, oracle_sql: str, trino_sql: str) -> float:
        """
        計算語意相似度（簡化版，基於關鍵詞 Jaccard 相似度）。
        這對應報告中的「語意等價分數」的簡化實現。
        """
        common_sql_keywords = {'SELECT', 'FROM', 'WHERE', 'AND', 'OR', 'AS', 'IS', 'NULL', 'GROUP', 'BY', 'ORDER', 'LEFT', 'JOIN', 'ON', 'CASE', 'WHEN', 'THEN', 'ELSE', 'END'}
        
        oracle_tokens = set(re.findall(r'\b\w+\b', oracle_sql.upper())) - common_sql_keywords
        trino_tokens = set(re.findall(r'\b\w+\b', trino_sql.upper())) - common_sql_keywords

        if not oracle_tokens and not trino_tokens:
            return 1.0
        
        intersection = len(oracle_tokens.intersection(trino_tokens))
        union = len(oracle_tokens.union(trino_tokens))
        
        return intersection / union if union > 0 else 0.0

    def evaluate(self, oracle_sql: str, trino_sql: str, validation_result: Dict) -> Dict[str, Any]:
        """
        計算所有品質指標，並給出一個綜合分數。
        """
        metrics = {}

        # 指標 1: 語法正確性分數 (來自 Validator)
        metrics['syntax_score'] = validation_result['score']

        # 指標 2: 語意相似度分數
        metrics['semantic_similarity'] = self._calculate_semantic_similarity(oracle_sql, trino_sql)

        # 指標 3: 函式轉換率 (檢查 Oracle 函式是否還存在)
        oracle_functions_pattern = r'\b(NVL|DECODE|ROWNUM|SYSDATE)\b'
        initial_oracle_funcs = len(re.findall(oracle_functions_pattern, oracle_sql, re.IGNORECASE))
        remaining_oracle_funcs = len(re.findall(oracle_functions_pattern, trino_sql, re.IGNORECASE))
        if initial_oracle_funcs == 0:
            metrics['function_conversion_rate'] = 1.0
        else:
            metrics['function_conversion_rate'] = 1.0 - (remaining_oracle_funcs / initial_oracle_funcs)

        # 指標 4: 程式碼品質分數 (簡化版，基於程式碼長度)
        # 報告中提到了圈複雜度，這裡用行數作為一個簡化代理
        oracle_lines = len(oracle_sql.strip().split('\n'))
        trino_lines = len(trino_sql.strip().split('\n'))
        # 如果行數減少或不變，認為品質提升
        metrics['code_quality_score'] = 1.0 if trino_lines <= oracle_lines else max(0, 1.0 - (trino_lines - oracle_lines) / oracle_lines)

        # 綜合分數 (加權平均)
        weights = {
            'syntax_score': 0.4,
            'semantic_similarity': 0.3,
            'function_conversion_rate': 0.2,
            'code_quality_score': 0.1
        }
        overall_score = sum(metrics[key] * weights[key] for key in weights.keys())
        metrics['overall_score'] = overall_score

        return metrics

# ==============================================================================
# Agentic Pipeline Orchestrator (代理管線協調器)
# 將所有階段串聯起來，形成完整的自動化轉換流程。
# ==============================================================================

class AutoFeedbackPipeline:
    """
    協調整個 Oracle 到 Trino 的轉換流程。
    """
    def __init__(self, model_path: str):
        print("正在初始化 Agentic Pipeline...")
        self.translator = SQLTranslationLLM(model_path=model_path)
        self.normalizer = OraclePreNormalizer()
        self.canonicalizer = OracleCanonicalizer()
        self.refiner = SQLSelfRefiner(self.translator)
        self.metrics_evaluator = FeedbackMetrics()
        self.pipeline_config = {
            'quality_threshold': 0.85, # 設定品質門檻
            'max_refinement_iterations': 1,
        }
        print("Pipeline 初始化完成。")

    def process_sql(self, oracle_sql: str, schema_info: str = "") -> Dict[str, Any]:
        """
        處理單一 SQL 的完整轉換流程。
        """
        print("-" * 50)
        print(f"正在處理 Oracle SQL:\n{oracle_sql}")
        start_time = datetime.now()
        
        try:
            # 階段 A: 預處理
            clean_sql, plsql_blocks = self.normalizer.separate_sql_and_plsql(oracle_sql)
            print("\n[階段 A] 預處理完成。")
            if plsql_blocks:
                print(f"  - 發現 {len(plsql_blocks)} 個 PL/SQL 塊已被分離。")

            # 階段 B: 標準化
            canonical_sql = self.canonicalizer.canonicalize_sql(clean_sql)
            print("\n[階段 B] 標準化完成。")
            print(f"  - 標準化後 SQL:\n{canonical_sql}")

            # 階段 C: LLM 翻譯
            initial_trino_sql = self.translator.translate(canonical_sql, schema_info)
            print("\n[階段 C] LLM 翻譯完成。")
            print(f"  - 初步翻譯結果:\n{initial_trino_sql}")

            # 階段 D: 自我改進
            print("\n[階段 D] 自我改進...")
            refined_trino_sql, refinement_history = self.refiner.refine(
                initial_trino_sql,
                canonical_sql,
                max_iterations=self.pipeline_config['max_refinement_iterations']
            )
            print("  - 改進完成。")
            print(f"  - 最終 SQL:\n{refined_trino_sql}")

            # 階段 E: 評估
            print("\n[階段 E] 品質評估...")
            final_validation = self.refiner.validator.validate(refined_trino_sql)
            final_metrics = self.metrics_evaluator.evaluate(oracle_sql, refined_trino_sql, final_validation)
            print("  - 評估完成。")

            processing_time = (datetime.now() - start_time).total_seconds()

            result = {
                'success': True,
                'original_oracle_sql': oracle_sql,
                'canonical_sql': canonical_sql,
                'initial_trino_sql': initial_trino_sql,
                'final_trino_sql': refined_trino_sql,
                'metrics': final_metrics,
                'refinement_history': refinement_history,
                'processing_time_seconds': round(processing_time, 2),
            }

        except Exception as e:
            print(f"\n處理過程中發生錯誤: {e}")
            result = {
                'success': False,
                'original_oracle_sql': oracle_sql,
                'error': str(e),
                'processing_time_seconds': round((datetime.now() - start_time).total_seconds(), 2),
            }
        
        print("-" * 50)
        return result

# ==============================================================================
# 主執行區塊
# ==============================================================================
if __name__ == "__main__":
    # ======================================================================
    # 配置區域
    # 請在此處修改您的本地模型路徑
    # 報告中建議使用微調過的 SQL 模型，例如 "NumbersStation/nsq1-6B"
    # 為了方便在沒有強大 GPU 的環境下運行，這裡使用一個較小的模型作為範例
    # 您可以將其替換為您的本地模型路徑，例如 "path/to/your/local/model"
    # ======================================================================
    MODEL_PATH = "microsoft/DialoGPT-small" # 範例模型，請替換為您的 SQL 模型路徑
    
    # 根據文件提供的範例 SQL
    sample_oracle_sql = """
SELECT 
    c.customer_id, 
    NVL(c.customer_name, 'Unknown') as name,
    DECODE(c.status, 'A', 'Active', 'I', 'Inactive', 'Unknown') as status_desc,
    SYSDATE as current_date
FROM 
    customers c, 
    orders o
WHERE 
    c.customer_id = o.customer_id(+)
    AND ROWNUM <= 10
"""
    
    # 資料庫綱要資訊 (可選，但能提升轉換品質)
    schema_info = """
-- Table: customers
-- Columns: customer_id (INTEGER), customer_name (VARCHAR), status (VARCHAR)

-- Table: orders
-- Columns: order_id (INTEGER), customer_id (INTEGER)
"""
    
    # 初始化並執行 Pipeline
    try:
        pipeline = AutoFeedbackPipeline(model_path=MODEL_PATH)
        result = pipeline.process_sql(sample_oracle_sql, schema_info)
        
        # 輸出結果報告
        print("\n" + "="*20 + " 最終轉換報告 " + "="*20)
        if result['success']:
            print(f"原始 Oracle SQL:\n{result['original_oracle_sql']}\n")
            print(f"最終 Trino SQL:\n{result['final_trino_sql']}\n")
            print("--- 品質指標 ---")
            for key, value in result['metrics'].items():
                if isinstance(value, float):
                    print(f"  - {key.replace('_', ' ').title()}: {value:.2f}")
                else:
                    print(f"  - {key.replace('_', ' ').title()}: {value}")
            print(f"\n處理時間: {result['processing_time_seconds']} 秒")
            
            if result['metrics']['overall_score'] >= pipeline.pipeline_config['quality_threshold']:
                print("\n結論: 轉換品質達到預設門檻，高品質通過！")
            else:
                print("\n結論: 轉換品質未達到預設門檻，建議進行人工審核。")
        else:
            print("轉換失敗。")
            print(f"錯誤訊息: {result['error']}")
        print("="*58)
        
    except Exception as e:
        print(f"無法初始化或執行 Pipeline: {e}")
        print("請檢查您的模型路徑和環境配置。")

