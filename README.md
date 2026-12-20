# 漫画 AI 自动汉化工具（便携分发版 v2.0）

一套面向漫威及美漫全彩合集的自动化 AI 汉化系统，集成 **CTD 文本检测 + RapidOCR 标题补检 + Qwen3-VL/Hybrid 高精度 OCR + 漫威术语库 + 大模型上下文精翻 + LaMa AI 补图与残留自动修复 + 自适应不压框排版 + CBZ/PDF/EPUB 一键导出**，并提供开箱即用的可视化中文 Web 界面。

---

## 效果预览（左：原版 / 右：AI 自动汉化成品）

> 以下 4 页均由本系统**全自动完成**（零人工修图改字），展示高密度对话气泡、连体双气泡、编辑注释、深色旁白框及场景横幅擦除重绘效果。

### 1. 高密度对话气泡 — *Secret Wars* (p139 · 20 块 / 354 字)
![Secret Wars Preview](docs/preview_secret_wars.jpg)

### 2. 连体气泡与黄色编辑注释 — *King In Black Omnibus* (p542 · 23 块 / 357 字)
![King In Black Preview](docs/preview_king_in_black.jpg)

### 3. 排版与样式升级前后对比 — *Dark Web Omnibus* (p541 · 17 块 · 优化前 / 优化后 v2)
![Dark Web Preview](docs/preview_dark_web.jpg)

### 4. 深色旁白框与复杂背景排版 — *A.X.E.: Judgment Day* (p199 · 19 块 / 407 字)
![A.X.E. Preview](docs/preview_axe.jpg)

---

## 实测批跑案例（7 本全彩合集全自动完成）

测试环境：**RTX 5070 Ti（16 GB）** · 20 核 CPU · 32 GB 内存 · `Qwen3-VL` OCR + 云端 API 翻译 + `render_workers=4` + `pipeline_overlap=true`：

- **总规模**：**7 本**漫画合集（原包合计 **7.8 GB**），共 **3,261 页 / 30,281 个文本块**；
- **总耗时**：**2 小时 09 分钟**（`7,759 秒`，开启跨书流水线重叠后**平均仅 39.7 分钟 / 1,000 页**，即 **2.38 秒 / 页**）；
- **自动质检与修复**：共自动二次修复 **227 处** 擦除残留，零任务报错中断。

| 书目 | 页数 | 文本块 | 原包大小 | 备注（含重叠等待） |
|---|---:|---:|---:|---|
| *Guardians / All-New X-Men: The Trial of Jean Grey* | 108 | 1,339 | 208.6 MB | 7.3 分钟（复用检测/OCR缓存） |
| *X-Men: Battle of the Atom* | 208 | 2,496 | 741.1 MB | 25.0 分钟 |
| *Cataclysm: The Ultimates' Last Stand* | 379 | 3,662 | 815.0 MB | 34.5 分钟 |
| *Age of Ultron* | 427 | 4,536 | 815.9 MB | 44.7 分钟 |
| *Infinity* | 866 | 5,969 | 1,031.5 MB | 55.3 分钟 |
| *Spider-Verse* | 608 | 6,976 | 1,039.9 MB | 50.7 分钟 |
| *Devil's Reign Omnibus* | 665 | 5,303 | 3,162.5 MB | 32.3 分钟 |
| **合计（流水线并行总挂钟）** | **3,261** | **30,281** | **7.8 GB** | **2 小时 09 分钟（39.7 分钟/千页）** |

*(注：每本书单列时间含跨书流水线后台等待上一本释放 GPU 的时间，因此真实总挂钟耗时 `129.3 分钟` 远低于 7 本单列时间相加。)*

---

## 一、环境要求
- **操作系统**：Windows 10 / 11（64 位）
- **显卡**：NVIDIA GPU，推荐 **12 GB 以上显存**（16 GB 可跑最高性能 `batch_size=16`）
- **Python**：3.10 ～ 3.13（推荐 Miniconda / Python 3.12+）
- **解压工具**：系统已安装 `7z`（7-Zip / NanaZip，用于解压 `.cbr` / `.rar` / `.7z`）

---

## 二、快速开始（只需 3 步）
1. **安装依赖**：双击 `1_安装依赖.bat`（自动安装 CUDA PyTorch、`onnxruntime-gpu` 与 FastAPI 依赖）。
2. **准备模型**：若 `models\` 目录为空，双击 `2_下载模型.bat` 自动下载三个模型（支持断点续传，合计约 8.6 GB）：
   - `models/comictextdetector.pt.onnx`（~90 MB）
   - `models/big-lama.pt`（~196 MB）
   - `models/Qwen3-VL-4B-Instruct/`（~8.3 GB）
3. **启动界面**：双击 `启动界面.bat`，浏览器会自动打开 `http://127.0.0.1:7860`。

---

## 三、可视化界面功能
1. **🚀 开始汉化**：
   - 支持单本/多本 `.cbz / .cbr / .zip / .rar / .7z` 或图片文件夹批量排队；
   - 支持「完整汉化」或「仅重渲打包（复用缓存 JSON）」；
   - 支持断点续跑（自动跳过已生成 `done.json` 的书目）、从小体积先跑、安全中止与实时日志。
2. **⚙️ 参数配置**：
   - **硬件自适应推荐**：启动时自动识别显卡显存、CPU 核数、内存与已下载模型，在新电脑或更换显卡首次启动时自动套用对应档位（旗舰独显 / 主流独显 / 轻显存独显 / 纯 CPU），并提供「按本机硬件一键推荐并应用」按钮；同一台电脑手动保存后不会再被覆盖；
   - 翻译引擎一键预设（OpenCode Go / DeepSeek 官方 / Gemini / OpenAI / Ollama / 纯本地 Qwen 0 费用）；
   - OCR 模式切换：**高精度 Qwen3-VL** / **均衡高速 Hybrid（提速 2~3 倍）** / **极速 RapidOCR**；
   - 字体、字号上限、行高、安全边距预设（`紧凑大字 / 标准 / 宽松`）、LaMa 补图、封面角标、漫威术语库优先级与 CBZ/PDF 导出画质。
3. **📖 术语库管理**：内置漫威术语总库（`glossary/marvel_glossary.json`），支持在线增删改本地覆盖词表。
4. **🔍 效果对比预览**：选择已汉化工作目录，同屏并排对比原图（`src/`）与汉化成品（`pages/`）。

---

## 四、命令行用法（可选）
```bash
# 单本汉化
python cli.py translate "D:\Comics\book.cbz" --out "D:\Comics_CN\book_CN"

# 批量汉化整个目录（可指定 --ocr hybrid 提速）
python cli.py batch "D:\Comics" --out "D:\Comics_CN" --ocr hybrid

# 修改 03_translate.json 或排版参数后快速重渲
python cli.py render "D:\Comics_CN\book_CN"
```

---

## 五、分发给他人使用说明
1. 分发前先双击 **`清理个人配置以便分发.bat`**，会自动清空 `config.yaml` 中的个人 API Key 和 `__pycache__`。
2. 直接复制/打包整个 `ComicTranslator_Dist` 文件夹即可：
   - **完整离线包**（含 `models\`，约 8.7 GB）：对方安装依赖后直接双击启动；
   - **轻量包**（排除 `models\`，仅数 MB）：对方双击 `1_安装依赖.bat` → `2_下载模型.bat` → `启动界面.bat` 即可使用。
   - *(注：本机开发目录中的 `models\` 使用 NTFS Junction 联接指向原模型目录以节省磁盘空间；使用压缩软件或复制到 U 盘时会自动拷贝真实模型文件。)*

---

## 六、本版内置性能优化（含实测数据）
1. **OCR 分桶 + SDPA + 自适应 Token + `batch_size=16`（核心提速）**：
   - 实测 `Qwen3-VL` 在 RTX 5070 Ti 上从旧版 `214～275 ms/块` 降至 **`103.2 ms/块`**（提速 **2.1～2.7 倍**），同时比整页级 RapidOCR（`362.6 ms/块`）**快 3.5 倍且准确率最高**。
2. **CBZ `ZIP_STORED` 极速打包 + 异步 JPEG 写入**：
   - 60 页实测打包时间从 `4.58s` 降至 **`0.30s`**（提速 **15.2 倍**，体积仅差约 3.7%）。
3. **检测结束后显存释放 (`unload_detector`)**：
   - `Stage 2A` 完成后立即释放 CTD + RapidOCR 的 CUDA 显存再加载 Qwen3-VL，彻底避免 16 GB 显卡 WDDM 显存抖动（实测 OCR 提速 **3.7 倍**）。
4. **翻译二分拆分并发重试 + 只读滑动上文窗口（`context_window=4`）**：
   - 每批（除首批外）自动附带前 `4` 条英文台词作为只读上文参考（无块 ID、不要求输出译文，并在解析层过滤非本批 ID），消除跨批切块边界的语境断层，同时保持全并发速度；单批超时或 JSON 异常时二分并发重试，重试分片也会携带紧邻的只读上文。
5. **整页级 RapidOCR / Hybrid 模式**：无大显存环境备用时，每页仅调用 1 次检测+识别，避免逐框 cuDNN 内核重搜。
6. **CPU + GPU 实时协同并行渲染（`render_workers`，默认 `4`）**：
   - 多进程并行处理纯平色气泡页，同时主进程 GPU 消费线程即时处理含 `text_free` / 需 CTD 复检的复杂页（不再等 CPU 全部结束再启动 GPU），并异步写入 JPEG。
   - 60 页真实漫威漫画（`A.X.E._-_Judgment_Day_CN` 第 5–64 页）实测：`workers=1` `31.66s` → `workers=4` **`28.28s`**（提速 **`1.12×`**，**像素误差 `max_mean_abs_diff=0.0000` 完全一致**；因该书 43/60 页含开放背景需 GPU LaMa/CTD 复检，纯气泡占比越高的漫画收益越大，且 500 页以上可完全摊薄进程启动开销）。
7. **跨书流水线重叠（`pipeline_overlap`，默认 `true`）**：
   - 批量使用云端 API（`openai_compatible`）翻译时，第 N 本书的 **Stage 3 云端翻译 / Stage 5 CBZ+PDF 打包** 与第 N+1 本书的 **Stage 1 解压 / Stage 2A 检测 / Stage 2B Qwen3-VL OCR** 并行执行；GPU 阶段通过 `gpu_lock` 严格互斥并在切换前自动卸载 `detector` / `qwen_vl` / `inpainter` 释放显存。
   - 双书端到端验证通过：云端翻译与下一本书的 GPU 检测/OCR 真实重叠，零显存冲突、零死锁。
8. **硬件自适应档位匹配（`auto_hardware_profile`，默认 `true`）**：
   - 旗舰独显（≥14.5 GB）：`qwen_vl`、`batch_size=16`、LaMa 开、跨书重叠开、`render_workers=4`（视 CPU/内存调整）；
   - 主流独显（9.5–14.4 GB）：`qwen_vl`、`batch_size=6`、LaMa 开、跨书重叠开；
   - 轻显存独显（5.5–9.4 GB）：`rapidocr`（防爆显存）、LaMa 开、跨书重叠开；
   - 纯 CPU / 低显存（<5.5 GB 或无 CUDA）：`rapidocr`、关闭 LaMa（OpenCV 极速补图）、关闭跨书重叠、`render_workers=1~2`；
   - 若本机未下载 `Qwen3-VL` 模型，自动安全回退到 `rapidocr`。命令行可用 `--no-auto-hw` 跳过启动时自动适配。

*(注：若未来想进一步压榨 Qwen3-VL 吞吐，可选方向是接入 `vLLM` / `SGLang` 批推理或 `AWQ/FP8` 量化引擎；对于 `12GB–16GB` 桌面显卡，当前 `PyTorch bf16 + SDPA + 分桶 + bs=16` 已是部署最简且性价比最高的方案。)*

---

## 七、免责声明
> 本工具仅用于个人学习与阅读辅助，不提供或分发任何版权漫画资源，请使用您自行合法获取的 `.cbz / .cbr / .zip / .rar / .7z` 文件或图片文件夹。

---

## 友情链接
- [LINUX DO](https://linux.do)
