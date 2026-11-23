## 数据加载
### 数据类整体处理流程
#### 写在前面
特别容易被忽略的点，不同训练方式的sample逻辑不同
| 对比项 | `sample_uniform` | `source_weighted` |
|---|---|---|
| 分配方式 | 统一打乱片段编号，再按 rank 轮流分配；不能整除时重复少量编号补齐 | 各 rank 独立抽样：先按权重选来源，再从来源中随机选片段 |
| 数量与比例 | 每次遍历分给各 rank 的片段数量相同 | 长期抽样次数近似符合来源权重，不保证每一步比例相同 |
| 是否重复 | 补齐和重新遍历时会重复；不同编号的窗口也可能重叠 | 同一 rank 或不同 rank 都可能抽到相同片段 |
| 数据耗尽时 | 未达到规定训练步数，就重新读取自己的那份数据 | 持续随机抽样，没有“读完一遍”的结束点 |

#### 整体概览 Causal-WAM 数据处理流程

数据先经过配置读取和片段索引建立，再在训练过程中反复读取样本、组包，最后交给模型。

```mermaid
---
config:
  markdownAutoWrap: false
---
flowchart TD
    A["读取配置：parse_causal_cosmos3_args()"]
    B["构建数据：CausalCosmos3Trainer._build_dataset()"]
    C["划分训练与验证：split_dataset_config()"]
    D["解析数据路径(roots/json)并创建数据集”：build_dataset() / resolve_source_roots()"]
    E["构建训练片段 segmented/frame_windows：LeRobotDataset._build_windows()"]
    F["进入训练循环，Sampler选择片段，按样本等概率或按数据源加权采样：外层采样器 或 WeightedMultiSourceDataset + UniformSource"]
    G["生成样本：ActionDataset.make_sample() / VideoDataset.make_sample()"]
    H["确定读取范围：plan_read_window() / plan_window()"]
    I["读取数据和视频：read_window() / decode_into()"]
    J["整理动作：ActionProcessor.__call__() / ActionTemplate55"]
    K["读取标注：prepare_sample() / format_prompt() / tokenize_prompt()"]
    L["计算样本大小：Geometry.token_layout() / video_token_layout()"]
    M["挑选样本组包：ActionBatchingStrategy / DynBszBuffer.get_samples()"]
    N["整理包的格式：collate_action_pack()"]
    O["凑齐一次更新所需的包：DynamicBatchSizeDataLoader.batch_data_generator()"]
    P["交给训练：DiTTrainer.forward_backward_step()"]
    Q["编码视频并准备模型输入：get_condition() / process_condition()"]

    A --> B
    B --> C
    C --> D
    B -->|不划分验证集| D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I -->|动作阶段| J
    J --> K
    I -->|纯视频阶段| K
    K --> L
    L --> M
    M --> N
    N --> O
    O --> P
    P --> Q
```
#### Cosmos3 数据模块目录

代码位置：`veomni/data/causal_cosmos3/`。

```text
causal_cosmos3/
├── readers/
│   ├── lerobot.py          定位文件，读取状态、动作和时间戳
│   ├── video.py            根据时间读取视频画面
│   └── observation.py      推理时读取初始观测等输入
├── transforms/
│   ├── layout.py           安排相机画面，组织文字提示
│   ├── action_template.py  定义统一的 55 维动作格式
│   ├── processing.py       转换动作数值，计算样本大小
│   └── tokenization.py     将最终文字提示转成编号
└── datasets/
    ├── dataset.py          建立片段列表，生成单条样本
    ├── pipeline.py         解析数据路径，创建数据集，配置取样和组批
    ├── split.py            按完整录制划分训练集与验证集
    └── validation.py       按固定规则遍历验证数据
```

三个目录的分工：

- **readers**：负责把视频或者action读取的函数，例如视频解码等。
- **transforms**：负责把数据整理成网络输入所需要的样子。
- **datasets**：负责决定取哪些片段、如何生成样本，以及怎样组合不同来源的数据。

## 第 1 步：解析数据路径并创建数据集

入口是 `datasets/pipeline.py` 中的 `build_dataset()`。

它读取配置中的 `sources`，确定使用哪些数据目录、哪些完整录制，再创建对应的数据集。

主要涉及三个函数：

| 函数 | 作用 |
|---|---|
| `resolve_source_roots()` | 将目录、通配符或 JSON 清单整理成明确的数据目录列表 |
| `source_read_options()` | 确定每个目录使用哪些 episode，以及其他读取选项 |
| `build_dataset()` | 为各个目录创建 Dataset，再按配置组合起来 |

这里的 **episode** 表示一次完整录制，例如机器人完成一次任务的全过程。

### 支持哪些路径写法？

- 直接指定数据目录。
- 使用通配符匹配多个目录。
- 使用 JSON 清单指定目录和 episode。

JSON 清单示例：

```json
[
  {
    "lerobot_path": "/data/robot_a",
    "episodes": [2, 4, 9]
  }
]
```

其中 `2、4、9` 是数据中真实的 episode 编号，不是列表中的位置。

### 创建哪一种数据集？

| 配置 | 创建的对象 | 读取内容 |
|---|---|---|
| `stage: action` | `ActionDataset` | 视频、文字、状态和动作 |
| `stage: video` | `VideoDataset` | 视频和文字，不要求动作统计文件 |

这一步确定“用哪些数据、由哪个 Dataset 管理”。创建 Dataset 时，会继续读取数据说明并建立片段列表，但不会一次性读取所有视频和动作。

## 第 2 步：建立可选片段列表

主要代码是 `datasets/dataset.py` 中的：

- `LeRobotDataset`
- `_build_windows()`

`LeRobotDataset` 是 `ActionDataset` 和 `VideoDataset` 共用的基础实现。

初始化时，它读取以下信息：

- 有哪些 episode。
- 每个 episode 有多长。
- 数据文件和视频文件在哪里。
- 使用哪些相机。
- 任务和子任务的文字描述。

随后建立 `windows` 数组。每一行表示一个可以读取的片段：

```text
[episode 在元数据中的行号, 片段起点, 有效帧间隔数, 文字编号]
```

例如，起点为 10、有效帧间隔数为 160，表示这段数据从第 10 帧开始，跨越 160 个帧间隔，需要起点及后续共 161 个状态时刻。

**这里保存的是片段的位置和长度，不是视频或动作内容。**

因此，`len(dataset)` 返回的是可选片段数量，不是 episode 数量，也不是视频帧数。

### 两种常用的片段生成方式

由 `CandidateConfig` 控制：

| 配置 | 行为 |
|---|---|
| `mode: frame_window` | 按固定步长移动起点，生成一段段窗口 |
| `mode: segmented` | 按子任务范围切段，较长范围继续拆分，并覆盖尾部 |

常用参数：

| 参数 | 含义 |
|---|---|
| `max_actions` | 一段最多包含多少个原始帧间隔；动作阶段对应动作步数 |
| `start_stride` | `frame_window` 模式下，相邻起点间隔多少 |
| `overlap` | `segmented` 模式下，切分长片段时的重叠长度 |
| `use_subtask` | 是否使用子任务范围和文字信息 |

需要注意：

- `frame_window` 可以跨越子任务边界，文字描述根据窗口起点选择。
- 较短的录制也会保留，读取时再补齐长度。
- `max_actions: -1` 表示不按最大长度继续切分；存在有效子任务时，保留的完整范围可能是一个子任务。
- 片段列表里记录真实长度，补齐由后面的读取步骤完成。

## 第 3 步：根据片段编号读取数据

外层取样逻辑选出一个编号后，Dataset 开始生成这一条样本。

主要调用顺序：

```text
__getitem__()
  → make_sample()
  → plan_read_window()
      → get_window_metadata()
      → plan_window()
  → read_window()
```

| 函数 | 作用 |
|---|---|
| `get_window_metadata()` | 查出片段所属的 episode、起点、真实长度和文字 |
| `plan_read_window()` | 根据动作或视频阶段，设置本次读取规则 |
| `plan_window()` | 算出文件位置、读取范围和补齐后的长度 |
| `read_window()` | 真正读取状态、动作、时间戳和视频 |
| `decode_into()` | 根据指定时间读取视频画面，放入输出图像 |

### 几个主要结构

| 结构 | 保存什么 |
|---|---|
| `CandidateConfig` | 如何生成片段，例如长度、步长和重叠 |
| `ActionColumns` | 使用哪些状态、动作和有效性字段，以及动作读取偏移 |
| `Camera` | 使用哪个相机，以及画面放在输出图像的哪个位置 |
| `Window` | 本次读取计划，包括文件位置、起点、真实长度和补齐后长度 |
| `Geometry` | 动作分组大小、视频取帧间隔、视频压缩比例等数量关系 |

`Window` 是读取计划，不是读取完成后的样本。

## 第 4 步：让视频、状态和动作在时间上对应

用默认动作配置举例：

```yaml
geometry:
  actions_per_block: 32
  video_stride: 4
  temporal_compression: 4
  spatial_compression: 16
  patch_size: 2
```

假设一条样本包含 160 个动作步：

| 内容 | 数量 | 原因 |
|---|---:|---|
| 原始状态记录 | 161 | 160 个动作步需要起点及后续状态 |
| 动作目标 | 160 | 每步一个 |
| 读取的视频画面 | 41 | `160 ÷ 4 + 1` |
| 视频编码后的帧数 | 11 | `1 + (41 - 1) ÷ 4` |
| 动作组数 | 5 | `160 ÷ 32` |
| 保留的组起点状态 | 5 | 每组取一个起点状态 |

代码把视频编码后的表示叫作 `latent`，可以理解为模型使用的压缩画面表示。

数据模块先计算压缩后的数量，真正的视频编码在模型准备阶段完成。

### 不足长度时怎么办？

例如真实片段只有 150 个动作步，而每组要求 32 步，读取器会将它补到 160 步：

- 状态和动作使用末尾值补齐。
- 视频末尾重复已有画面。
- 另外记录哪些动作步和视频位置是真实有效的。

需要区分两种长度：

| 长度 | 用途 |
|---|---|
| 补齐后的长度 | 让数据形状满足计算要求 |
| 真实有效长度 | 让后面的训练知道哪些位置不是实际记录 |

## 第 5 步：整理状态和动作

这一步用于动作阶段，主要由以下代码完成：

- `transforms/processing.py`：`ActionProcessor`
- `transforms/action_template.py`：`ActionTemplate55`

`ActionProcessor` 主要做三件事。

### 1. 对应到统一的 55 维格式

不同机器人的原始字段可能不同，需要将它们放入统一位置。

例如，哪些位置放左臂关节、右臂关节、夹爪和手部，由 `ActionTemplate55` 定义。

机器人没有的字段标记为无效；配置映射时，`-1` 表示缺少对应字段。

### 2. 将部分动作改成相对变化

大部分动作使用“相对这一组起点状态的变化”来表示。

需要注意：

- 参考的是这一组的起点，不是每一步都减去前一步。
- 夹爪和手部等指定字段保留绝对值。
- 旋转使用专门的计算方式，不能把所有字段都当作普通数字相减。

### 3. 调整数值范围

`normalize()` 使用实际数据统计结果，分别缩放状态和动作。

这样可以避免不同字段的数值大小相差过多。训练数据必须提供符合要求的实测统计结果。

### 处理后的主要字段

对于 160 个动作步、每组 32 步的样本，默认输出包括：

```python
{
    "action": ...,              # [160, 55]，处理后的动作
    "states": ...,              # [5, 55]，处理后的组起点状态
    "anchors": ...,             # [5, 55]，用于还原动作的组起点状态
    "action_mask": ...,         # [55]，哪些动作字段存在
    "state_mask": ...,          # [55]，哪些状态字段存在
    "action_valid_steps": ...,  # [160]，哪些步是真实记录
}
```

这里有两种不同的有效性标记：

- `action_mask`、`state_mask`：这个机器人有没有这一项数据。
- `action_valid_steps`：这一时刻的数据是不是真实记录，而不是补出来的。

## 第 6 步：决定样本用于什么任务，并添加文字

主要入口是：

- `ActionDataset.make_sample()`
- `VideoDataset.make_sample()`
- `LeRobotDataset.prepare_sample()`

### 动作阶段的任务类型

同一段视频和动作可以用于不同任务：

| `mode` | 已知内容 | 希望模型学习的能力 |
|---|---|---|
| `forward_dynamics` | 初始画面、动作等 | 做这些动作后，画面会怎样变化 |
| `inverse_dynamics` | 整段画面等 | 从画面变化推断动作 |
| `policy` | 初始画面、任务说明等 | 根据当前情况和任务生成动作 |
| `joint` | 按权重选择前三种之一 | 混合训练 |

Dataset 通过以下字段标记哪些内容作为已知条件：

```python
condition_frame_indexes_vision
condition_frame_indexes_action
```

纯视频阶段使用 `mode: video`，不生成动作字段。

### 添加文字说明

`prepare_sample()` 给样本添加来源、片段编号、帧率等信息，然后完成：

```text
选择任务或子任务描述
  → format_prompt() 组织最终文字
  → tokenize_prompt() 将文字转成数字编号
  → 保存为 text_token_ids
```

文字编号必须包含最终需要的特殊标记，后续计算样本大小时才不会少算。

### 计算样本大小

相关函数：

- 动作阶段：`Geometry.token_layout()`
- 视频阶段：`video_token_layout()`

主要结果：

```python
{
    "token_layout": ...,  # 各部分分别占多少
    "token_length": ...,  # 整条样本总共占多少
}
```

这里的 token 可以理解为模型处理的一个单位。

Cosmos3 的 `token_length` 不只是文字长度，还包含视频以及动作阶段的动作、状态等部分。后续凑包使用这个值估算样本大小。

## 第 7 步：决定从哪个来源取样

这部分由 `datasets/pipeline.py` 中的 `sampling` 配置控制。

| 配置 | 行为 |
|---|---|
| `sample_uniform` | 将所有候选片段接起来，由外层采样器安排读取 |
| `source_weighted` | 先按权重选择来源，再在该来源内部随机选择片段 |

### sample_uniform

使用 `StatefulConcatDataset` 组合各个数据集。

候选片段多的来源自然占得更多，不会因为来源数量相同就平均分配。

### source_weighted

主要使用：

- `WeightedMultiSourceDataset`：按配置权重选择来源。
- `UniformSource`：在选中的来源内部随机选择片段。

这种方式可以重复抽到同一条片段。

配置中的来源 `weight` 用于这种取样方式，不能理解为它在所有模式下都会生效。

## 第 8 步：按样本大小凑成一包

主要代码：

- `datasets/pipeline.py`：`ActionBatchingStrategy`
- `veomni/data/dynamic_batching.py`：`DynBszBuffer.get_samples()`

组包逻辑读取每条样本的 `token_length`，从缓冲区挑选能够放入预算的样本。

例如：

```text
一包预算：1000
样本大小：600、500、300

可能组成：
第一包：600 + 300
500 留给后面
```

### 超过预算的单条样本怎么处理？

当前实现会让它独占一包，不会自动截断。

因此，Cosmos3 中的 `data.max_seq_len` 是组包预算，不能理解为“任何输入都不会超过的绝对上限”。

### 一包整理成什么格式？

`collate_action_pack()` 只做简单包装：

```python
def collate_action_pack(samples):
    return {"samples": samples}
```

得到：

```python
{
    "samples": [样本A, 样本B]
}
```

这里没有将所有视频拼成一个大数组，样本仍然分别保存在列表里。

## 第 9 步：凑齐一次参数更新需要的数据

主要入口：

- `CausalCosmos3Trainer._build_dataloader()`
- `build_native_dataloader()`
- `DynamicBatchSizeDataLoader.batch_data_generator()`

假设每个训练进程在更新参数前需要处理两包，读取器输出的结构是：

```python
[
    {"samples": [样本A, 样本B]},
    {"samples": [样本C]},
]
```

各层含义：

| 层次 | 含义 |
|---|---|
| 单条 sample | 一段处理好的视频、文字和动作数据 |
| 一包 pack | 根据大小预算选出的若干条 sample |
| 外层列表 | 当前训练进程在一次参数更新前需要处理的几包 |

因此，在 Cosmos3 中：

- `micro_batch_size=1` 表示一个小批次是一包，不表示只有一条样本。
- `grad_accum_iter=2` 表示每个训练进程处理两包后更新参数。
- `global_batch_size` 按包计算，不能直接当作实际样本条数。
- 每包样本数量可以不同，每次更新使用的实际样本总数也可能不同。

## 第 10 步：交给模型准备代码

训练侧入口是 `DiTTrainer.forward_backward_step()`。

后续主要经过：

```text
get_condition()
  → 将视频像素编码成模型使用的压缩表示

process_condition()
  → 准备已知条件、需要预测的内容和噪声

模型计算
```

数据模块交出的主要是视频像素、处理后的动作、文字编号和相关说明。

它会提前计算视频压缩后的数量，但真正的视频编码发生在这里。

## 一些解释

| 名称或行为 | 当前代码的实际含义 |
|---|---|
| `len(dataset)` | 可选片段数量，不是完整录制数量 |
| `data.max_seq_len` | Cosmos3 的组包预算，超预算单条样本仍可能独占一包 |
| `micro_batch_size=1` | 一包，不一定是一条样本 |
| 数据读完 | 在达到指定训练步数前，读取器是有放回的重新读取 |

### 训练集与验证集如何分开？

`split_dataset_config()` 按完整 episode 划分，而不是随机拆分同一录制里的窗口。

这样可以避免同一段录制的相邻窗口同时进入训练集和验证集。

`iter_validation_batches()` 再按固定规则遍历验证片段，固定任务和随机选择，使验证结果更便于比较。

## 网络定义

## 配置约束