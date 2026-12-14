# ScoreKit｜从歌曲到可返修的 SynthV 工程

把录音转成一份**可检查的草稿**，再按「哪一轨、哪几秒、哪个字」修订。新歌从 draft 开始，手上已有调过的 SVP 则从 window 开始。两条路径最后都要回读、对照原唱、用目标声库重渲染。

- 交给 Agent：先读 [AGENTS.md](AGENTS.md)，再读 [校订手册](docs/校订手册.md)。
- 复现排错：[《你是谁？》案例](docs/你是谁案例.md)。如本地有 `local/本机索引.md`，可用它定位素材与历史结果。公开仓库不包含个人路径、录音和模型权重。
- 换歌模板：[单人声](examples/song.json) · [双声部＋五类乐器](examples/duet.json) · [交接记录](examples/HANDOFF.md) · [给新 Agent 的任务模板](docs/派单模板.md)。

## 运行条件

在项目根目录执行以下 PowerShell 命令。Python 3.11.5 以上的 3.11，使用 uv 管理独立环境。所有文本为 UTF-8；路径使用双引号。首次同步需要取得锁文件中的依赖包。

~~~powershell
uv sync --locked --python 3.11
uv run --locked python -X utf8 -m scorekit --help
uv run --locked python -X utf8 -m unittest discover -s "tests" -v
~~~

测试使用合成信号和临时工程，不需要歌、模型或宿主。已有 SVP 的检查和校订不要求神经网络权重；如有伴奏引用，需让原路径可访问。换电脑请先在 SynthV 中重新链接伴奏并另存。

## 新歌：先跑最小闭环

1. 将 examples/song.json 复制到独立歌曲目录，例如 local/demo/song.json。配置内的相对路径从 **JSON 所在目录** 解析。命令行路径从当前目录解析。
2. 准备同一时间零点的 audio/lead.wav、audio/instrumental.wav 和 UTF-8 的 lyrics.lrc。没有伴奏可删掉 backing；没有词可删掉 lrc，得到「啦」占位音。声部文件即使只唱尾段，也要保留前面的静音。
3. 准备 models/rmvpe.onnx。可直接使用已有合法模型路径；需要的是接受 [1,128,1024] 对数梅尔谱、输出 [1,1024,360] 的版本，不是 .pt，也不是直接接收波形的版本。乐器识别另需 Basic Pitch 自带的 saved_models/icassp_2022/nmp.onnx。只扒人声或鼓不需要它。路径可为绝对路径；JSON 中建议用 /。
4. 先看节拍候选，确认速度、第一拍及弱起后把 bpm 和 beat_origin 填回配置。模板的 120 仅为示例。beat_origin 以秒计，只影响乐器量化；音频零点和歌词时间都不平移。

~~~powershell
uv run --locked python -X utf8 -m scorekit tempo "local/demo/audio/instrumental.wav"
uv run --locked python -X utf8 -m scorekit draft "local/demo/song.json" -o "runs/demo-d01"
uv run --locked python -X utf8 -m scorekit build "runs/demo-d01/score.json" -o "runs/demo-v01"
uv run --locked python -X utf8 -m scorekit audit "runs/demo-v01/vocals.svp"
~~~

**输出用新目录。** 如果中途失败，可能留下不完整目录，先读报错，换新版本号再试。不要清理用户已有成果。每轮 draft 的同级 cache/ 按音频、模型 SHA256 和处理版本复用分析。换模型或音频会重算，改分句、音区、时间窗不会重复跑相同音频推理。改变前端算法时也要升级缓存版本。

| 文件 | 用途 |
|---|---|
| input.json / review.json | 本轮配置和权重指纹；估算字头、低置信和跨休止延音候选 |
| score.json / voiceN.npy | 可编辑音符及其源音频指纹；每 10 ms 一帧的 MIDI 浮点音高、置信度、RMS。一起复制到新版本再改 |
| score.mid | 480 PPQ、UTF-8 歌词、分声部通道、鼓通道 10；包含配置的乐器，不包含原音频或连续 PIT |
| vocals.svp | SynthV 1 人声音符、中文、每轨独立 PIT，及可选零点伴奏引用。打开后选择声库 |
| audit.json / provenance.json | 回读、疑点、轨道计数及本次 build 的输入来源；警告数不等于错误数 |
| patch 结果 | 新 vocals.svp、仅人声的 vocals.mid、校订单副本与审计。不要拿它覆盖七轨总谱 |

## 输入选项

voices 至少一轨，最多八轨。name、audio 必填。lines 为 all（默认，全部行）、main（非括号行）、brackets（以中英文左括号开头的行）；括号是否代表第二声部必须先查歌词。也可每轨各用自己的 LRC 并选 all。每行一条时间戳或多条时间戳共用一句，支持毫秒 offset，按加法应用。数字、英文和假名须先写成实际唱词，译文、制作名单和非演唱标注应先移走。

- start / end：从歌曲零点计的秒数，限制该轨的发声范围；窗外整行不参加生成。low / high 是 MIDI 音区，默认 36–90；confidence 默认 0.19。join_ms 默认 110，仅桥接允许的短缺口，听过再改。
- line_starts：可选，例 {"253.406": 250.068}，键是原行含 offset 后的秒数，固定三位小数，值是新起点。改完重做该轨 align。timing 指向可选对齐 JSON。
- instruments：按需填写 piano、guitar、bass、other、drums 的完整分轨音频。other 是合并铺底。程序按十六分音符量化，鼓只估计底鼓、军鼓、闭镲三类。贝斯取低区强响应，仍要排查重叠和泛音。
- score.json 中 start、end 是绝对秒，key 为整数 MIDI，lyric 是单字或同一字的延音 "-"。可以给单个音加 phonemes 或 attributes。编辑时用同一浮点边界衔接前后音。已在 SynthV 内调过的工程不要再由 score.json 全量重建。

## 可选神经网络阶段

extras 有独立的 uv 项目和锁文件，避免为了修一个字安装 PyTorch。其目录不放业务代码。以下从 ScoreKit 根目录运行。模型首次获取、平台驱动和本地缓存视具体机器而定。只用已有可信权重。MMS_FA 使用 torchaudio 2.8 的旧对齐接口，暂勿直接升到 2.9。

~~~powershell
uv sync --locked --project "extras" --python 3.11
uv run --locked --project "extras" python -X utf8 -m scorekit separate "local/demo/mix.flac" -o "local/demo/stems"
uv run --locked --project "extras" python -X utf8 -m scorekit align "local/demo/song.json" --track 0 --weights "models/model.pt" -o "local/demo/times.json"
~~~

separate 调用 htdemucs_6s，默认 CPU，支持 --device cuda。若只有原曲，可先取 vocals.wav；若已有可靠的原唱干声和伴奏，推荐直接对伴奏分乐器。对伴奏分离出来的 vocals 通常是残留声。Demucs 可能首次下载权重，不能把混在一起的两个歌手自动分成两条旋律。没有独立第二轨时，先拿主唱做草稿并明确记录待拆声部。

align 读取本地 MMS_FA 的 model.pt，把中文转拼音，逐行 CTC 强制对齐；每行最多分析 25 秒，更长的行先拆分。输出为 {行秒数: [[字,起始秒,首 token 分数], ...]}。在 voices[0] 增加 "timing": "times.json" 后重跑 draft。每个声部各跑一次。未提供 timing 的行会按发声位置分配汉字并找能量谷，精度有限，必须核对。分数是诊断线索，不是字唱对的概率。

## 已有工程：局部修，不推倒重来

~~~powershell
uv run --locked python -X utf8 -m scorekit window "runs/demo-v01/vocals.svp" --track 0 --start 15 --end 19 --audio "local/demo/audio/lead.wav" --model "local/demo/models/rmvpe.onnx" -o "runs/demo-w01"
# 阅读 compare.csv，试听 reference.wav，修改 w01 的 patch.json，填写 reason。
uv run --locked python -X utf8 -m scorekit patch "runs/demo-w01/patch.json" -o "runs/demo-v02"
uv run --locked python -X utf8 -m scorekit window "runs/demo-v02/vocals.svp" --track 0 --start 15 --end 19 --audio "local/demo/audio/lead.wav" --model "local/demo/models/rmvpe.onnx" -o "runs/demo-w02"
uv run --locked python -X utf8 -m scorekit compare "runs/demo-w01" "runs/demo-w02"
~~~

时间仅为示例，先确认有音符。window 不带音频也能出校订单；compare 需要两次都指定相同的音轨、模型和原唱音频。可离线检查的范围是固定速度、4/4、单层 mainGroup、带唯一音符 UUID 的 SVP1，不支持变速、非零人声组偏移、编组引用或 SV2 音高控制。真实声库的渲染不能由工程参数模拟完全替代。

当前只把能迁移的转谱、对齐、校订和验证环节做成命令。旧版手填和弦表、排版 PDF、MusicXML、特定歌曲的双声部掩码、FCPE/CREPE 交叉实验、SVC 训练和宿主混音不在自动命令内。历史案例及证据路径见手册。

本机验证使用的 RMVPE ONNX SHA256 为 5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd，Basic Pitch nmp.onnx 为 2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec。用于识别已测版本，不是通用白名单。便携包只分发代码、依赖锁、测试和文档；音频、权重、本机配置另备。
