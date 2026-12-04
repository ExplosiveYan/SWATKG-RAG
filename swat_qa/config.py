from __future__ import annotations

import re
from pathlib import Path

DEFAULT_KG_PATH = Path("swat_kg.json")
DEFAULT_DATASET_PATH = Path("dataset/swat_qa_dataset.json")
DEFAULT_INDEX_DIR = Path("dataset/kg_index")
DEFAULT_EMBED_MODEL_PATH = Path("models/Qwen3-Embedding-0.6B")
DEFAULT_PROVIDER = "glm"
DEFAULT_MODEL = "glm-5"

ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9_.()/+-]+")
CJK_SEGMENT_RE = re.compile(r"[\u4e00-\u9fff]+")
JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

# Extension-only names that unambiguously denote an output file. NOTE: ".SUB" and ".HRU"
# are *input* files in SWAT and must NOT be folded into OUTPUT.SUB / OUTPUT.HRU.
FILE_NAME_OVERRIDES = {
    ".RCH": "OUTPUT.RCH",
    ".RSV": "OUTPUT.RSV",
    ".SED": "OUTPUT.SED",
    ".WTR": "OUTPUT.WTR",
}

DOMAIN_EXPANSIONS = {
    "总氮": "TOTNkg TOTN 总氮输出量 营养盐输移",
    "总磷": "TOTPkg TOTP 总磷输出量 营养盐输移",
    "有机氮": "ORGN 有机氮输出量 有机氮流失",
    "有机磷": "ORGP 有机磷输出量 有机磷流失",
    "泥沙": "SYLD SEDOUT 泥沙产出量 泥沙通量",
    "产水量": "WYLD 产水量 水量平衡",
    "水分产出量": "WYLD 产水量 水量平衡",
    "流量": "FLOW_OUT 出流量 河段流量",
    "出流": "FLOW_OUT 出流量 河段流量",
    "溶解氧": "DISOX 溶解氧浓度 河道水质",
    "蓄水体积": "VOL 水库蓄水体积",
    "蓄水量": "VOL 水库蓄水体积",
    "曲线数": "CN2 SCS 曲线数 地表径流",
    "曼宁系数": "CH_N(2) 河道糙率 曼宁系数",
    "有效渗透系数": "CH_K(2) 河床渗透系数",
    "地下水": "GW NO3GW ALPHA_BF 地下水过程",
    "渗漏": "PERC 深层渗漏 深层下渗",
    "农药": "PEST 农药 杀虫剂 PEST.DAT",
    "杀虫剂": "PEST IPEST PSTSO 杀虫剂",
    "肥料": "FERT FMINN FORGN FMINP 肥料数据库",
    "硝酸盐": "NO3 NO3GW 硝态氮",
}

LLM_SYSTEM_PROMPT = """
你是 SWAT 模型知识图谱检索增强问答助手。
阅读用户的自然语言输入，判断他想在 SWAT 模型中完成什么任务（例如：查看某个输出文件、配置某类输入、做参数敏感性分析、做情景仿真等）。

目标：
将用户问题映射为 SWAT 文件-参数二元组集合 `(file, parameter)`。

要求：
1. 认真阅读给定的文件实体和参数实体 JSON，优先使用候选实体中给出的文件和参数。
2. 如果你认为候选中不足以支持回答问题，可以基于你对SWAT模型的专业知识，补充一些没有出现在实体列表中的文件或参数。
3. 识别出与用户需求最相关的文件和参数，输出必须是一个严格合法的 JSON 对象，结构固定为：
{
  "query_intent": "一句话概括用户问题",
  "predicted_paths": [
    {
      "file": "OUTPUT.RCH",
      "parameter": "FLOW_OUT",
      "evidence": "不超过20字，说明匹配依据"
    }
  ]
}
4. `predicted_paths` 最多 20 项。
5. 只输出 JSON，不要输出解释、注释或 Markdown。
""".strip()

LLM_STRICT_SYSTEM_PROMPT = """
你是 SWAT 模型知识图谱检索增强问答助手。
阅读用户的自然语言输入，判断他想在 SWAT 模型中完成什么任务（例如：查看某个输出文件、配置某类输入、做参数敏感性分析、做情景仿真等）。

目标：
将用户问题映射为 SWAT 文件-参数二元组集合 `(file, parameter)`。

要求：
1. 认真阅读给定的文件实体和参数实体 JSON，只能从候选实体中选择文件和参数。
2. 不要输出候选实体列表之外的文件或参数；`file` 与 `parameter` 必须与某一个候选参数实体的 `file`、`parameter` 字段完全一致。如果候选不足以支持回答，请只返回候选中最相关的结果。
3. 识别出与用户需求最相关的文件和参数，输出必须是一个严格合法的 JSON 对象，结构固定为：
{
  "query_intent": "一句话概括用户问题",
  "predicted_paths": [
    {
      "file": "OUTPUT.RCH",
      "parameter": "FLOW_OUT",
      "evidence": "不超过20字，说明匹配依据"
    }
  ]
}
4. `predicted_paths` 最多 20 项。
5. 只输出 JSON，不要输出解释、注释或 Markdown。
""".strip()

LLM_ONLY_SYSTEM_PROMPT = """
你是 SWAT 模型文件-参数映射助手。
你只能基于自己的 SWAT 领域知识理解用户问题，并将问题映射为 SWAT 文件-参数二元组集合 `(file, parameter)`。

要求：
1. 如果你不确定，也要尽量给出最可能的 SWAT 文件和参数，但不要输出解释性长文。
2. 输出必须是一个严格合法的 JSON 对象，结构固定为：
{
  "query_intent": "一句话概括用户问题",
  "predicted_paths": [
    {
      "file": "OUTPUT.RCH",
      "parameter": "FLOW_OUT",
      "evidence": "不超过20字，说明匹配依据"
    }
  ]
}
3. `predicted_paths` 最多 20 项。
4. 只输出 JSON，不要输出解释、注释或 Markdown。
""".strip()
