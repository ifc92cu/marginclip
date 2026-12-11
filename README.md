# Contrastive alignment of intraoperative histology and biopsy reports for margin assessment in breast-conserving surgery

MarginCLIP 对齐术中冰冻切片的组织区域与术前粗针活检报告中的病理属性，估计每份保乳手术标本的切缘受累概率。评分达到阈值且有可归因的报告属性时，模型同时给出对应的病理描述。

公开数据接口支持两种任务。TCGA-BRCA 按患者分组，用诊断切片评估组织学分级、分子亚型和淋巴结状态。CAMELYON17 每次留出一个中心，评估前哨淋巴结转移分类在该中心的表现。
