# 项目结构参考

```text
project_name/
│
├── README.md
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
│
├── configs/
│   ├── config.yaml
│   └── model_config.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── outputs/
│
├── src/
│   ├── main.py
│   │
│   ├── models/
│   │   ├── llm.py
│   │   └── embedding.py
│   │
│   ├── data_process/
│   │   ├── loader.py
│   │   ├── cleaner.py
│   │   └── splitter.py
│   │
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── metrics.py
│   │
│   ├── services/
│   │   └── application_service.py
│   │
│   └── utils/
│       ├── logger.py
│       ├── file_utils.py
│       └── common.py
│
├── tests/
│   ├── test_agents.py
│   ├── test_rag.py
│   └── test_data_process.py
│
├── scripts/
│   ├── run.sh
│   ├── train.sh
│   └── evaluate.sh
│
├── logs/
├── checkpoints/
└── notebooks/
```

## 组织原则

* `main.py` 只负责程序入口和流程组装。
* 配置参数统一放在 `configs/`。
* 数据文件统一放在 `data/`。
* 核心代码统一放在 `src/`。
* 每个模块只负责一类功能。
* 不要把所有代码堆在一个文件中。
* 不要将大量业务逻辑放进 `utils/`。
* Prompt、模型、检索、评估和数据处理应分别管理。
* 临时实验代码放在 `notebooks/`，稳定后迁移到 `src/`。
* 新增文件前，优先判断它属于哪个现有模块，避免重复创建相似文件。
