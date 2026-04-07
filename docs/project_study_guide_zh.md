# Project Study Guide

## 1. 这个项目到底是什么

这是一个本地运行的 PDF RAG 系统。用户上传 PDF 后，系统会把文档切成多个 chunk，写入 SQLite 和 Chroma，然后在提问时执行查询改写、混合检索、RRF 融合、重排和带引用回答生成。

如果用一句话介绍它：

“这是一个基于 FastAPI、LangChain、LangGraph 和 Qwen 的文档知识库问答系统，支持 PDF 入库、增量索引、混合检索、引用回答和基础评测。”

当前仓库里已经导入了一本 `Language Models Interview Handbook.pdf`，共索引 281 个 chunk，所以它现在很像一个“面试手册问答助手”原型。

## 2. 你面试时应该怎么讲主链路

可以按这条链路讲：

1. 用户上传 PDF 到 `/documents/upload`
2. 后端把原始文件落盘到 `data/uploads`
3. `MetadataStore` 在 SQLite 里登记文档信息
4. 调用 `/documents/{doc_id}/index` 开始索引
5. `PyPDFLoader` 按页提取文本
6. `RecursiveCharacterTextSplitter` 生成 chunk，并附带 `page`、`char_start`、`char_end`、`content_hash`
7. chunk 元信息写入 SQLite，向量写入 Chroma
8. 用户调用 `/qa` 提问
9. LangGraph 先做 query rewrite，再做 dense 检索和 BM25 检索
10. 两路结果用 RRF 融合，再用 qwen3-rerank 重排
11. 选出 top-k chunk 拼接上下文，最后由 Qwen 生成带 citation 的回答

## 3. 代码结构怎么理解

`src/api/main.py`
负责 FastAPI 接口、依赖装配、前端静态页面挂载。

`src/config/settings.py`
负责读取 `.env`，统一管理模型、存储、检索参数。

`src/ingest/pdf_loader.py`
负责 PDF 解析、文本归一化、文件 hash。

`src/ingest/chunker.py`
负责 chunk 切分、稳定 chunk_id、section_hint、content_hash。

`src/ingest/indexer.py`
负责把“加载 PDF -> 切 chunk -> 写向量库/元数据库”串起来，并支持增量索引和强制重建。

`src/storage/metadata_store.py`
SQLite 封装层，管理 documents 表和 chunks 表。

`src/storage/vector_store.py`
Chroma 封装层，管理向量写入、删除、相似度检索。

`src/retrieval/retriever.py`
核心检索逻辑。先 dense，再 BM25，再 RRF，再 rerank。

`src/graph/rag_graph.py`
LangGraph 工作流，把 rewrite、retrieve、generate 三个节点串起来。

`src/prompts/rag_prompts.py`
管理查询改写和回答生成提示词。

`src/eval/metrics.py`
定义 recall@k、MRR、citation hit rate、no-answer precision。

`scripts/evaluate.py`
通过调用 `/qa` 批量评测系统效果。

## 4. 这个项目的工程亮点

这几个点是你最该讲的：

- 它不是纯 notebook，而是完整的 API 服务 + 前端页面 + 本地持久化。
- 它不是只有向量检索，而是做了 dense + BM25 的混合检索。
- 它不是只返回答案，还返回 citation，能解释答案依据。
- 它考虑了增量索引，通过 `content_hash` 和稳定 `chunk_id` 减少重复写入。
- 它有基础评测指标，不是“感觉回答对了就算完成”。

## 5. 当前项目的局限

这些局限你主动讲出来，反而像你真的做过项目：

- 现在默认还是单机版，本地 SQLite + Chroma，更适合原型或小规模场景。
- 没有用户鉴权、权限隔离和多租户设计。
- 没有异步任务队列，文档索引仍然是同步接口触发。
- 评测脚本是离线 JSON 数据集方式，还没有接入更系统化观测。
- 中文支持原来比较弱，因为 BM25 tokenization 更偏英文；我已经把它补成了中英双语可用版本。

## 6. 怎么把它改成“你自己的项目”

不要只是改 UI 颜色，最好改业务场景。你可以选下面一种：

### 路线 A：AI 面试资料助手

最贴近当前样例数据，改造成本最低。

- 文档源换成你的面试八股、LLM 论文笔记、项目复盘
- 新增“按主题过滤”与“高频问题卡片”
- 增加“追问模式”和“模拟面试官”

简历标题可以写：

“基于 Qwen 与 LangGraph 的面试知识库助手”

### 路线 B：课程/论文知识库

很适合学生或转码背景。

- 文档源换成课程讲义、实验手册、论文 PDF
- 增加“章节导航”“公式/定义抽取”“考试重点总结”
- 做一个“基于引用的知识点串讲”

简历标题可以写：

“课程资料与论文问答系统”

### 路线 C：企业知识库/业务助手

最像生产项目，但改造量更大。

- 文档源换成产品文档、SOP、FAQ、需求文档
- 增加文档标签、部门权限、更新时间和版本管理
- 增加问答日志、命中率统计和失败问题回流

简历标题可以写：

“企业内部知识库检索问答平台”

## 7. 我建议你现在就这样定义自己的版本

如果你想尽快写进简历，建议你用这个版本：

“一个支持中英双语 PDF 入库、混合检索、引用回答和评测分析的个人知识库问答系统，主要用于面试资料、技术文档和课程资料检索。”

这个定义有三个好处：

- 不局限于一份样例 PDF
- 不会显得只是照着教程抄
- 能自然讲出你做过的增强点

## 8. 简历怎么写

### 版本一：保守写法

- 独立搭建基于 FastAPI、LangChain、LangGraph 与 Qwen 的 PDF RAG 问答系统，支持文档上传、分块索引、向量检索和带引用回答生成。
- 设计 dense + BM25 混合检索链路，引入 RRF 融合与 rerank，提高多类型问题下的检索召回与答案可解释性。
- 使用 SQLite + Chroma 落地文档元数据与向量持久化，并实现基于 content hash 的增量索引机制。

### 版本二：更像你自己的项目

- 设计并实现中英双语知识库问答系统，支持 PDF 文档入库、增量索引、混合检索、引用回答与离线评测。
- 优化稀疏检索流程，补充中文 tokenization 能力，提升中文问题在 BM25 与重排阶段的可用性。
- 基于 LangGraph 拆分 query rewrite、retrieve、generate 节点，便于调试检索效果、输出 debug 信息并支撑后续流程扩展。

## 9. 面试里 3 分钟讲解稿

你可以直接按这个版本讲：

“我做过一个文档知识库问答项目，核心目标是让系统基于 PDF 内容做可追溯回答。项目技术上用了 FastAPI 提供接口，前端做了一个简单工作台，用户可以上传 PDF、触发索引、查看 chunk 和直接提问。后台在索引阶段先用 PyPDF 逐页解析文档，再用文本切分器做 chunk，给每个 chunk 记录页码、偏移量、内容 hash 和稳定 ID，一份写到 SQLite 做元数据，一份写到 Chroma 做向量检索。

在问答阶段，我没有只用向量检索，而是做了 dense + BM25 的混合检索，因为语义相似和关键词匹配各有优势。两路结果先通过 RRF 融合，再交给 qwen3-rerank 做重排，最后把 top chunk 送给大模型生成答案，并在回答里附上 citation，保证答案能回溯到具体 chunk。

我后来又把这个项目改成了更适合自己使用的中英双语知识库版本，补了中文稀疏检索能力，并整理了评测指标，比如 recall@k、MRR 和 citation hit rate。这样它不只是一个 demo，而是能支持我自己的资料管理和面试准备。” 

## 10. 面试高频追问怎么答

### 为什么不用纯向量检索

答：
纯向量检索对语义问题效果不错，但对专有名词、缩写、精确关键词不够稳定，所以我把 BM25 加进来，再做 RRF 融合，兼顾召回率和精确匹配。

### 为什么要 LangGraph

答：
因为我不想把整个 QA 流程写成一坨函数调用。用 LangGraph 后，query rewrite、retrieve、generate 都是明确节点，后续想插入 query classification、self-reflection 或多轮对话会更自然。

### 为什么同时用 SQLite 和 Chroma

答：
Chroma 更适合存向量和做相似度搜索，但文档状态、chunk 元数据、更新时间这些结构化信息更适合 SQLite 管理，所以我把两者分开。

### 怎么保证回答可解释

答：
生成答案时我只把检索出的 chunk 作为上下文，并要求模型按 `[doc_id:p{page}:chunk_id]` 格式输出引用；接口还会返回 citation 列表和 preview，前端可以直接展示证据。

### 怎么做增量索引

答：
每个 chunk 都有稳定 chunk_id 和 content_hash。重新索引时会比较已有 hash，只更新变化的 chunk，并删除旧版本里已不存在的 chunk，避免重复计算和重复写库。

## 11. 你接下来最值得做的 5 个改造

1. 把项目名称和前端文案改成你的业务名字
2. 把默认样例 PDF 换成你自己的资料集合
3. 增加问答日志表，统计高频问题和失败问题
4. 增加文档标签、分类和来源字段
5. 补一份自己的评测数据集，用 `scripts/evaluate.py` 跑指标

## 12. 如果面试官问“哪些是你自己做的”

你可以这样回答：

“我不是停留在跑通 demo，而是重点做了三类工作：第一是把索引和检索链路读透，确认数据是怎么从 PDF 进入 chunk、向量库和元数据库的；第二是增强检索质量，比如混合检索、重排和中文可用性；第三是把项目重新包装成面向个人知识库/面试资料的场景，并补上评测和可解释性能力，让它能真正作为一个完整项目来讲。” 
