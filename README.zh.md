<div align="right">
  <a href="README.md">English</a> · <b>简体中文</b>
</div>

# 从零构建大语言模型（Build a Large Language Model (From Scratch)）

本仓库包含用于开发、预训练及微调类 GPT 大语言模型的完整代码，同时也是图书 [《Build a Large Language Model (From Scratch)》](https://amzn.to/4fqvn0D) 的官方配套代码仓库。

<br>
<br>

<a href="https://amzn.to/4fqvn0D"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/cover.jpg?123" width="250px"></a>

<br>

在 [*Build a Large Language Model (From Scratch)*](http://mng.bz/orYv) 一书中，您将通过从零开始、一步步亲手编码实现大语言模型（LLM），由内而外地透彻理解 LLM 的工作原理。在本书中，作者将手把手指导您构建属于自己的大语言模型，并结合清晰易懂的文字、图解与代码示例详细阐释每一个阶段。

本书介绍的以教学为目的、训练并构建小型但功能完备模型的方法，完整映射了打造 ChatGPT 背后大规模基础模型所采用的技术路径。此外，本书还包含加载更大规模预训练模型权重以进行微调的实用代码。

- 官方[源代码仓库链接](https://github.com/rasbt/LLMs-from-scratch)
- [Manning 出版社官方页面](http://mng.bz/orYv)
- [Amazon.com 图书购买页面](https://www.amazon.com/gp/product/1633437167)
- ISBN 9781633437166

<a href="http://mng.bz/orYv#reviews"><img src="https://sebastianraschka.com//images/LLMs-from-scratch-images/other/reviews.png" width="220px"></a>


<br>
<br>

如需下载本仓库副本，请点击页面上的 [Download ZIP](https://github.com/rasbt/LLMs-from-scratch/archive/refs/heads/main.zip) 按钮，或在终端中执行以下命令：

```bash
git clone --depth 1 https://github.com/rasbt/LLMs-from-scratch.git
```

<br>

（如果您是从 Manning 官网下载的代码压缩包，建议访问 GitHub 官方代码仓库 [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) 以获取最新更新。）

<br>
<br>


# 目录

请注意，本 `README.md` 文件为 Markdown（`.md`）格式。如果您从 Manning 官网下载了代码压缩包并在本地电脑上查阅，建议使用 Markdown 编辑器或预览器以获得最佳阅读效果；如果您尚未安装 Markdown 编辑器，免费开源的 [Ghostwriter](https://ghostwriter.kde.org) 是一个不错的选择。

您也可以直接在浏览器中访问 GitHub 仓库 [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) 查阅本文件及其他文档，GitHub 会自动为您渲染 Markdown。

<br>
<br>


> **提示：**
> 如果您正在寻找安装 Python 及相关依赖包、配置代码运行环境的指导说明，建议阅读位于 [setup](setup) 目录下的 [README.md](setup/README.md) 文件。

<br>
<br>

[![Code tests Linux](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml)
[![Code tests Windows](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml)
[![Code tests macOS](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml)

- [故障排查指南](./troubleshooting.md)


| 章节标题                                                   | 核心代码（快速访问）                                                                                                            | 全部代码 + 补充材料           |
|------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| [环境配置建议](setup) <br/>[本书高效阅读指南](https://sebastianraschka.com/blog/2025/reading-books.html)                            | -                                                                                                                               | -                             |
| 第 1 章：理解大语言模型（Understanding Large Language Models） | 无代码                                                                                                                          | -                             |
| 第 2 章：处理文本数据（Working with Text Data）             | - [ch02.ipynb](ch02/01_main-chapter-code/ch02.ipynb)<br/>- [dataloader.ipynb](ch02/01_main-chapter-code/dataloader.ipynb)（精简总结版）<br/>- [exercise-solutions.ipynb](ch02/01_main-chapter-code/exercise-solutions.ipynb) | [./ch02](./ch02)            |
| 第 3 章：编写注意力机制（Coding Attention Mechanisms）       | - [ch03.ipynb](ch03/01_main-chapter-code/ch03.ipynb)<br/>- [multihead-attention.ipynb](ch03/01_main-chapter-code/multihead-attention.ipynb)（精简总结版）<br/>- [exercise-solutions.ipynb](ch03/01_main-chapter-code/exercise-solutions.ipynb) | [./ch03](./ch03)             |
| 第 4 章：从零实现 GPT 模型（Implementing a GPT Model from Scratch） | - [ch04.ipynb](ch04/01_main-chapter-code/ch04.ipynb)<br/>- [gpt.py](ch04/01_main-chapter-code/gpt.py)（精简总结版）<br/>- [exercise-solutions.ipynb](ch04/01_main-chapter-code/exercise-solutions.ipynb) | [./ch04](./ch04)           |
| 第 5 章：在无标签数据上预训练（Pretraining on Unlabeled Data） | - [ch05.ipynb](ch05/01_main-chapter-code/ch05.ipynb)<br/>- [gpt_train.py](ch05/01_main-chapter-code/gpt_train.py)（精简总结版）<br/>- [gpt_generate.py](ch05/01_main-chapter-code/gpt_generate.py)（精简总结版）<br/>- [exercise-solutions.ipynb](ch05/01_main-chapter-code/exercise-solutions.ipynb) | [./ch05](./ch05)              |
| 第 6 章：针对文本分类进行微调（Finetuning for Text Classification） | - [ch06.ipynb](ch06/01_main-chapter-code/ch06.ipynb)<br/>- [gpt_class_finetune.py](ch06/01_main-chapter-code/gpt_class_finetune.py)<br/>- [exercise-solutions.ipynb](ch06/01_main-chapter-code/exercise-solutions.ipynb) | [./ch06](./ch06)              |
| 第 7 章：微调以遵循指令（Finetuning to Follow Instructions） | - [ch07.ipynb](ch07/01_main-chapter-code/ch07.ipynb)<br/>- [gpt_instruction_finetuning.py](ch07/01_main-chapter-code/gpt_instruction_finetuning.py)（精简总结版）<br/>- [ollama_evaluate.py](ch07/01_main-chapter-code/ollama_evaluate.py)（精简总结版）<br/>- [exercise-solutions.ipynb](ch07/01_main-chapter-code/exercise-solutions.ipynb) | [./ch07](./ch07)  |
| 附录 A：PyTorch 入门（Introduction to PyTorch）              | - [code-part1.ipynb](appendix-A/01_main-chapter-code/code-part1.ipynb)<br/>- [code-part2.ipynb](appendix-A/01_main-chapter-code/code-part2.ipynb)<br/>- [DDP-script.py](appendix-A/01_main-chapter-code/DDP-script.py)<br/>- [exercise-solutions.ipynb](appendix-A/01_main-chapter-code/exercise-solutions.ipynb) | [./appendix-A](./appendix-A) |
| 附录 B：参考文献与延伸阅读（References and Further Reading） | 无代码                                                                                                                          | [./appendix-B](./appendix-B) |
| 附录 C：习题解答（Exercise Solutions）                       | - [习题解答列表](appendix-C)                                                                                                    | [./appendix-C](./appendix-C) |
| 附录 D：为训练循环添加进阶技巧（Adding Bells and Whistles to the Training Loop） | - [appendix-D.ipynb](appendix-D/01_main-chapter-code/appendix-D.ipynb)                                                          | [./appendix-D](./appendix-D)  |
| 附录 E：使用 LoRA 进行参数高效微调（Parameter-efficient Finetuning with LoRA） | - [appendix-E.ipynb](appendix-E/01_main-chapter-code/appendix-E.ipynb)                                                          | [./appendix-E](./appendix-E) |

<br>
&nbsp;

下方的思维导图概括了本书涵盖的核心内容。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/mental-model.jpg" width="650px">


<br>
&nbsp;

## 先修要求

最重要的先修要求是具备扎实的 Python 编程基础。
掌握这一技能后，您就能从容探索大语言模型的奇妙世界，并轻松理解本书中的核心概念与代码示例。

如果您此前拥有一定的深度神经网络实践经验，理解许多概念时会更加得心应手，因为大语言模型正是构建在这些基础架构之上。

本书全部采用 PyTorch 从零实现所有代码，不依赖任何第三方 LLM 封装库。虽然精通 PyTorch 并非硬性门槛，但熟悉 PyTorch 基础知识定会大有裨益。如果您是 PyTorch 新手，附录 A 提供了简明扼要的 PyTorch 入门介绍；或者您也可以参考作者的另一部指南 [PyTorch in One Hour: From Tensors to Training Neural Networks on Multiple GPUs](https://sebastianraschka.com/teaching/pytorch-1h/)，快速掌握 PyTorch 核心精要。



<br>
&nbsp;

## 硬件要求

本书主体章节的代码均经过精心设计，无需任何昂贵的专用硬件，在普通笔记本电脑上即可在合理时间内顺利运行——这一设计旨在让最广泛的读者都能亲自动手参与学习。同时，如果当前设备配备了可用 GPU，代码也会自动启用 GPU 加速。（更多硬件配置建议请参阅 [setup](https://github.com/rasbt/LLMs-from-scratch/blob/main/setup/README.md) 文档。）


&nbsp;
## 视频课程

[一部长达 17 小时 15 分钟的配套视频课程](https://www.manning.com/livevideo/master-and-build-large-language-models)，作者在课程中带您逐章亲手编写全部代码。该课程的章节与小节编排与原书结构完全一致，既可作为图书之外的独立学习方案，也可作为跟着写代码的最佳配套资源。

<a href="https://www.manning.com/livevideo/master-and-build-large-language-models"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/video-screenshot.webp?123" width="350px"></a>


&nbsp;


## 姊妹篇 / 续作

[*Build A Reasoning Model (From Scratch)*](https://mng.bz/lZ5B) 虽是一部独立成书的作品，但也可视为 *Build A Large Language Model (From Scratch)* 的续篇。

它从预训练模型出发，逐步实现推理时扩展（inference-time scaling）、强化学习（reinforcement learning）以及知识蒸馏（distillation）等多种前沿推理技术，全面提升大模型的复杂推理能力。

与 *Build A Large Language Model (From Scratch)* 一脉相承，[*Build A Reasoning Model (From Scratch)*](https://mng.bz/lZ5B) 同样坚持“从零亲手实现”的实战路线。

<a href="https://mng.bz/lZ5B"><img src="https://sebastianraschka.com/images/reasoning-from-scratch-images/cover.webp?123" width="120px"></a>

- [Amazon 链接](https://amzn.to/4aAKiFY)
- [Manning 出版社链接](https://mng.bz/lZ5B)
- [GitHub 仓库](https://github.com/rasbt/reasoning-from-scratch)

<br>

&nbsp;
## 课后习题

全书每一章都配有若干练习题。题解汇总于附录 C，对应的代码 Notebook 也存放在本仓库各章主体目录下（例如 [./ch02/01_main-chapter-code/exercise-solutions.ipynb](./ch02/01_main-chapter-code/exercise-solutions.ipynb)）。

除了编程练习之外，您还可以前往 Manning 官网免费下载一份长达 170 页的 PDF 题库 [Test Yourself On Build a Large Language Model (From Scratch)](https://www.manning.com/books/test-yourself-on-build-a-large-language-model-from-scratch)，其中每章包含约 30 道测验题与详细解答，帮助您检验学习成果。

<a href="https://www.manning.com/books/test-yourself-on-build-a-large-language-model-from-scratch"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/test-yourself-cover.jpg?123" width="150px"></a>

&nbsp;
## 扩展与进阶资料（Bonus Material）

仓库中多个文件夹还收录了面向进阶读者的丰富拓展材料：
- **环境配置（Setup）**
  - [Python 环境配置技巧](setup/01_optional-python-setup-preferences)
  - [安装本书使用的 Python 包与依赖库](setup/02_installing-python-libraries)
  - [Docker 环境配置指南](setup/03_optional-docker-environment)

- **第 2 章：处理文本数据**
  - [从零实现字节对编码（BPE）分词器](ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb)
  - [主流字节对编码（BPE）实现横向对比](ch02/02_bonus_bytepair-encoder)
  - [理解嵌入层（Embedding Layer）与线性层（Linear Layer）的本质区别](ch02/03_bonus_embedding-vs-matmul)
  - [用简单数字直观理解 DataLoader 工作原理](ch02/04_bonus_dataloader-intuition)
  - [从零构建 BPE 分词器全解](ch02/05_bpe-from-scratch)
  - [SimpleTokenizerV3 变体](ch02/06_bonus_simple-tokenizer-v3)
  - [基于 PyTorch 张量视图的滑动窗口数据加载](ch02/07_bonus_efficient-data-loader)（基于 [Dmitry Labazkin 的提案](https://github.com/rasbt/LLMs-from-scratch/discussions/745)）

- **第 3 章：编写注意力机制**
  - [高效多头注意力（MHA）多种实现对比](ch03/02_bonus_efficient-multihead-attention/mha-implementations.ipynb)
  - [深入理解 PyTorch Buffers](ch03/03_understanding-buffers/understanding-buffers.ipynb)

- **第 4 章：从零实现 GPT 模型**
  - [FLOPs 计算量剖析](ch04/02_performance-analysis/flops-analysis.ipynb)
  - [KV 缓存（KV Cache）原理与实现](ch04/03_kv-cache)
  - [注意力机制替代方案（Attention Alternatives）](ch04/#attention-alternatives)
    - [分组查询注意力（Grouped-Query Attention, GQA）](ch04/04_gqa)
    - [多头潜在注意力（Multi-Head Latent Attention, MLA）](ch04/05_mla)
    - [滑动窗口注意力（Sliding Window Attention, SWA）](ch04/06_swa)
    - [门控 DeltaNet（Gated DeltaNet）](ch04/08_deltanet)
    - [DeepSeek 稀疏注意力（DeepSeek Sparse Attention, DSA）](ch04/09_dsa)
    - [跨层 KV 共享（Cross-Layer KV Sharing）](ch04/10_kv-sharing)
  - [混合专家模型（Mixture-of-Experts, MoE）](ch04/07_moe)

- **第 5 章：在无标签数据上预训练**
  - [权重加载替代方法](ch05/02_alternative_weight_loading/)
  - [在 Project Gutenberg 数据集上预训练 GPT](ch05/03_bonus_pretraining_on_gutenberg)
  - [为训练循环添加进阶实用技巧](ch05/04_learning_rate_schedulers)
  - [CPU 与 MPS 设备运行差异说明](ch05/19_cpu_mps_differences)
  - [预训练超参数调优指南](ch05/05_bonus_hparam_tuning)
  - [为预训练 LLM 搭建交互式用户界面](ch05/06_user_interface)
  - [将 GPT 架构转换为 Llama](ch05/07_gpt_to_llama)
  - [内存高效的模型权重加载方法](ch05/08_memory_efficient_weight_loading/memory-efficient-state-dict.ipynb)
  - [使用新 Token 扩充 Tiktoken BPE 分词器词表](ch05/09_extending-tokenizers/extend-tiktoken.ipynb)
  - [加速 LLM 训练的 PyTorch 性能优化技巧](ch05/10_llm-training-speed)
  - [从零实现主流 LLM 架构（LLM Architectures）](ch05/#llm-architectures-from-scratch)
    - [从零实现 Llama 3.2](ch05/07_gpt_to_llama/standalone-llama32.ipynb)
    - [从零实现 Qwen3 Dense 与混合专家模型（MoE）](ch05/11_qwen3/)
    - [从零实现 Gemma 3](ch05/12_gemma3/)
    - [从零实现 Olmo 3](ch05/13_olmo3/)
    - [从零实现 Tiny Aya](ch05/15_tiny-aya/)
    - [从零实现 Qwen3.5](ch05/16_qwen3.5/)
    - [从零实现 Gemma 4 E2B 与 E4B](ch05/17_gemma4/)
  - [使用其他 LLM 作为第 5 章即插即用替换模型（如 Llama 3、Qwen 3）](ch05/14_ch05_with_other_llms/)
- **第 6 章：针对文本分类进行微调**
  - [微调不同网络层与使用更大模型的补充实验](ch06/02_bonus_additional-experiments)
  - [在 50k IMDb 影评数据集上微调不同模型](ch06/03_bonus_imdb-classification)
  - [搭建基于 GPT 的垃圾邮件分类器交互式界面](ch06/04_user_interface)
- **第 7 章：微调以遵循指令**
  - [用于查找近似重复样本及构建被动语态条目的数据集工具](ch07/02_dataset-utilities)
  - [使用 OpenAI API 与 Ollama 评估指令微调响应效果](ch07/03_model-evaluation)
  - [构建用于指令微调的数据集](ch07/05_dataset-generation/llama3-ollama.ipynb)
  - [优化与改进指令微调数据集](ch07/05_dataset-generation/reflection-gpt4.ipynb)
  - [使用 Llama 3.1 70B 与 Ollama 生成偏好数据集](ch07/04_preference-tuning-with-dpo/create-preference-data-ollama.ipynb)
  - [用于 LLM 对齐的直接偏好优化（DPO）](ch07/04_preference-tuning-with-dpo/dpo-from-scratch.ipynb)
  - [搭建指令微调 GPT 模型的交互式对话界面](ch07/06_user_interface)

来自姊妹仓库 [Reasoning From Scratch](https://github.com/rasbt/reasoning-from-scratch) 的更多拓展资料：

- **Qwen3（从零实现）基础**
  - [Qwen3 源码逐行解析](https://github.com/rasbt/reasoning-from-scratch/blob/main/chC/01_main-chapter-code/chC_main.ipynb)
  - [优化版 Qwen3 实现](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch02/03_optimized-LLM)

- **模型评测（Evaluation）**
  - [基于验证器的评测（MATH-500）](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch03)
  - [多项选择题评测（MMLU）](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/02_mmlu)
  - [LLM 排行榜（Leaderboard）评测](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/03_leaderboards)
  - [基于 LLM-as-a-Judge 的评测](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/04_llm-judge)
- **推理时扩展（Inference Scaling）**
  - [自洽性（Self-Consistency）](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch04/01_main-chapter-code/ch04_main.ipynb)
  - [自我迭代精炼（Self-Refinement）](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch05/01_main-chapter-code/ch05_main.ipynb)

- **强化学习（Reinforcement Learning, RL）**
  - [从零实现基于 GRPO 的 RLVR](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch06/01_main-chapter-code/ch06_main.ipynb)


<br>
&nbsp;

## 提问、反馈与参与贡献


我们欢迎各类意见与反馈，建议优先通过 [Manning 论坛](https://livebook.manning.com/forum?product=raschka&page=1) 或 [GitHub Discussions](https://github.com/rasbt/LLMs-from-scratch/discussions) 进行交流。同样，如果您有任何疑问或想与他人探讨思路，也请随时在论坛发帖讨论。

请注意，由于本仓库的主体章节代码与已出版的纸质图书一一对应，作者目前无法接受会扩充主体章节代码内容的外部贡献，以免导致线上代码与纸质版出现偏差。保持两者高度一致有助于确保每位读者都获得顺畅的学习体验。


&nbsp;
## 引用方式

如果您认为本书或本仓库代码对您的科研工作有所帮助，欢迎在论文中引用。

Chicago 格式引文：

> Raschka, Sebastian. *Build A Large Language Model (From Scratch)*. Manning, 2024. ISBN: 978-1633437166.

BibTeX 条目：

```
@book{build-llms-from-scratch-book,
  author       = {Sebastian Raschka},
  title        = {Build A Large Language Model (From Scratch)},
  publisher    = {Manning},
  year         = {2024},
  isbn         = {978-1633437166},
  url          = {https://www.manning.com/books/build-a-large-language-model-from-scratch},
  github       = {https://github.com/rasbt/LLMs-from-scratch}
}
```

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月23日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
