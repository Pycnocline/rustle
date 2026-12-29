# Rustle

简体中文 | [English](README_EN.md)

轻量级、**0 MB GPU 显存占用**的 Windows 原生 Mumble 语音客户端，使用 Rust + Slint 纯 CPU 软件渲染构建，单文件分发（`rustle.exe`）。

当前版本：`v1.4.3` · 最低 Rust 版本：`1.98` (Edition 2024) · 协议：[MIT](LICENSE)

<a href="https://slint.dev">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/slint-ui/slint/master/logo/MadeWithSlint-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/slint-ui/slint/master/logo/MadeWithSlint-logo-light.svg">
    <img alt="#MadeWithSlint" src="https://raw.githubusercontent.com/slint-ui/slint/master/logo/MadeWithSlint-logo-light.svg">
  </picture>
</a>

![Rustle 主界面预览](docs/assets/rustle-hero-cover.png)

---

## 核心特性

### 语音与实时 DSP（`mumble-dsp`）
- **Opus 1.6.1 纯 Rust 实现（`opus1`）**：集成 Deep PLC、OSCE（语音增强）、BBWENet BWE（带宽扩展）与 DRED（深度冗余），并与 Mumble 协议协商的码率上下限动态联动（兼容原版客户端的自适应 FEC / DRED）。
- **神经降噪与去混响（DeepFilterNet3）**：支持发送端（TX）前置降噪，以及接收端（RX）全局或按用户独立挂载。
- **Silero VAD v6.2 智能发言检测**：内置 16 kHz 推理权重与默认 `120 ms` 预录防吞字（可调 `0–150 ms`），支持连续灵敏度滑块、可调尾音保持与近场音量门槛，降低远场轻人声误触发。
- **说话人声纹与因果目标说话人提取（CAM++ & VoxLock v2）**：
  - 内置纯 Rust `int8` **CAM++**（192 维嵌入余弦相似度、双区间短句校准与引导录入），一次录制（约 5 秒）同时生成声纹特征与 3 秒参考干声（`voiceprint_ref.wav`）。
  - 可选 **VoxLock v2 因果目标说话人提取**：动态加载 ONNX Runtime（CPU INT8 与可选 DirectML FP16 GPU 加速），实现低延迟流式重叠人声分离并接管环境降噪；支持 **VoxLock + CAM++ 联合模式**在自由麦下进一步阻断独处旁人。
  - **自动直连 / 镜像选源与离线导入**：下载组件时留空自定义镜像即可自动测速判断（可直连时优先 `huggingface.co` / `api.nuget.org`，受限时自动切换 `hf-mirror.com` / 华为云 NuGet 镜像），并支持自定义 HTTPS 镜像前缀与 SHA-256 校验的 `.onnx` / `.dll` / `.nupkg` / `.zip` 离线导入。
- **回声消除与抖动缓冲**：集成 WebRTC AEC3 回声消除与 WebRTC NetEQ 思路的 WSOLA 不变调变速自适应抖动缓冲。
- **响度与听感保护**：按用户独立的门控响度标准化（Gated LUFS）+ 5–8 kHz 去齿音（De-esser）+ 软限幅（Soft Limiter）。
- **空间音频与多人混音**：
  - 轻量化颅外化（恒功率声相 + ITD 延迟 + 头部遮蔽高架衰减）与防跳变智能自动分座。
  - Dan Dugan 增益共享自动混音（Gain-Sharing Automixer）与动态频谱避让（Spectral Unmasking）。
  - 可选统一舒适底噪（Comfort Noise），消除降噪门限带来的瞬间死寂感。
- **提示音与语音播报**：13 种内置重新设计的提示音（支持开关与自定义 WAV 替换）及可选的 Windows SAPI 语音播报。

### 界面与桌面功能（`mumble-win`）
- **纯 CPU 软件渲染**：界面基于 Slint `renderer-software` + 自绘无边框窗口，**界面本身 0 MB GPU 显存占用**（仅在用户主动开启 VoxLock DirectML GPU 加速时调用显卡），最小化至系统托盘后极低驻留。
- **桌面集成与单实例保护**：支持单实例唤醒已有窗口、开机自启、静默启动到托盘、接管 `mumble://` 协议链接、断线重连指数退避（上限 60 秒）与便携模式（`portable.flag` + `rustle-data/` 一键迁移）。
- **多状态系统托盘图标**：三条竖线区分状态（说话亮绿 / 闭麦亮黄 / 拒听亮红 / 空闲白色 / 耳语亮青），录音时在右下角叠加红色圆点，并保留右上角连接中与异常告警角标。
- **主题、双语与弹窗体验**：Fluent Light / Dark 主题与简体中文 / English 双语切换；支持弹窗期间通过顶栏拖动窗口、偏好设置「确定 / 应用」分离、可拖动并持久化比例的左右分栏、独立「连接与通话统计」视图与频道删除二次确认。
- **频道拖放与富媒体编辑器**：频道树支持拖放（移动自身、移动用户、调整层级含防环校验、Shift/Ctrl 链接或取消链接频道）、搜索与隐藏空频道；个人签名与频道描述采用独立多行 Markdown/HTML 富文本编辑器（工具栏右侧同行切换 Markdown/HTML 与预览，支持滚动与内嵌图片）；聊天支持多媒体拖放/粘贴发送（可取消）、本地时区时间戳与图片灯箱缩放查看。
- **零依赖在线自动更新**：独立「关于」与「检查更新」弹窗，支持 GitHub Release 检查、下载进度展示、SHA-256 校验、ZIP 解压与 Windows 原地替换重启。
- **全部 6 组快捷键与服务器管理**：PTT、静音、拒听、耳语、按住静音、录音均支持预设与自定义按键绑定（含鼠标侧键/中键及 Escape 取消）；8 页偏好设置与内置 TOFU 证书校验、身份证书 PEM 导出备份/导入与注册、`Ctrl+K` 快捷连接、统一「服务器管理… / 频道属性与权限… / 用户属性与管理…」入口。

---

## 下载与运行

前往 [GitHub Releases](https://github.com/Pycnocline/rustle/releases) 下载 `rustle-v<版本>-windows-x86_64.zip` 与 `SHA256SUMS.txt`，解压后直接运行 `rustle.exe`。

- 仅依赖 Windows 系统自带 DLL，无需安装额外运行库（若启用可选的 VoxLock 因果声纹提取，可在设置页内一键下载或离线导入 ONNX Runtime 与模型）。
- 配置、证书、声纹与参考干声默认保存于 `%APPDATA%\rustle`（兼容旧版 `%APPDATA%\mumble-lite` 目录）；亦可在「偏好设置 → 快捷键与外观」中切换至便携模式，或直接传入 `--portable` / 在程序旁放置 `portable.flag` 保存于 `rustle-data/`。

---

## 从源码构建与测试

### 前置依赖
- Rust `1.98+`（Edition 2024），`opus1` 与 CAM++ 推理均为纯 Rust 实现，无需 C 编译器。
- Windows 原生构建（MSVC）：需要 Visual Studio Build Tools（含 `rc.exe` / Windows SDK）。
- Linux 下测试或交叉编译 Windows 二进制：
  ```bash
  sudo apt-get install -y pkg-config libfontconfig1-dev libxkbcommon-dev gcc-mingw-w64-x86-64 zip
  rustup target add x86_64-pc-windows-gnu
  ```

### 常用命令
```bash
# 运行全部工作区测试（含 Slint 软件渲染冒烟测试 ui_smoke）
cargo test --workspace --locked

# 在 Linux 上交叉检查 / 构建 Windows 单文件发布版
cargo check --target x86_64-pc-windows-gnu -p mumble-win --bin rustle --locked
cargo build --release --locked --target x86_64-pc-windows-gnu -p mumble-win --bin rustle

# 在 Windows (MSVC) 上构建发布版
cargo build --release --locked -p mumble-win --bin rustle
```

Release 输出位于 `target/<triple>/release/rustle.exe`（已启用 `opt-level = "s"`、DSP 热路径 `opt-level = 3`、Fat LTO、`codegen-units = 1` 与 `strip = true`）。

---

## 仓库结构

```text
crates/
  mumble-dsp/   # 实时音频 DSP（Opus 1.6.1、DeepFilterNet3、Silero VAD v6.2、CAM++、VoxLock v2 TSE、AEC3、NetEQ、空间混音、提示音）
  mumble-core/  # Mumble 协议会话、WASAPI 后端、配置与参考干声持久化、证书、头像与 Windows SAPI TTS
  mumble-win/   # Windows 桌面客户端（Slint 软件渲染、自绘窗口、多状态托盘、全局热键、8 页设置、TSE 下载/导入、自动更新）
.github/
  workflows/    # ci.yml（Linux 测试 + Windows MSVC 检查）与 release.yml（Tag 自动打包发布）
```

---

## 更新日志

详见 [CHANGELOG.md](CHANGELOG.md)。

---

## 协议与致谢

- 本项目代码采用 [MIT](LICENSE) 协议开源。
- 界面基于 [Slint](https://slint.dev) 构建，依据 Slint Royalty-free Desktop, Mobile, and Web Applications License 2.0 使用。
- 内嵌的 Silero VAD v6.2 16 kHz 模型权重来自 [snakers4/silero-vad](https://github.com/snakers4/silero-vad)，遵循 MIT 许可（详见 [`crates/mumble-dsp/assets/SILERO_VAD_LICENSE.txt`](crates/mumble-dsp/assets/SILERO_VAD_LICENSE.txt)）。
- 内嵌的 3D-Speaker CAM++（ZH/EN）量化权重源自 [modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker)（经 `k2-fsa/sherpa-onnx` 转换），遵循 Apache License 2.0（详见 [`crates/mumble-dsp/assets/CAMPPLUS_LICENSE.txt`](crates/mumble-dsp/assets/CAMPPLUS_LICENSE.txt)）。
- 可选因果目标说话人提取功能支持外部按需下载 [VoxLock v2](https://huggingface.co/arbazsiddiqui/voxlock) 模型与 [ONNX Runtime](https://github.com/microsoft/onnxruntime) DirectML 运行库（软件本体不包含相关外部权重与二进制）。
- 感谢 `opus1`、`deep-filter-rt`、`aec3`、`mumble-client-protocol` 与 `slint` 等开源项目。
