# Rustle

简体中文 | [English](README_EN.md)

轻量级、**0 MB GPU 显存占用**的 Windows 原生 Mumble 语音客户端，使用 Rust + Slint 纯 CPU 软件渲染构建，单文件分发（`rustle.exe`）。

当前版本：`v1.3.0` · 最低 Rust 版本：`1.98` (Edition 2024) · 协议：[MIT](LICENSE)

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
- **Silero VAD v6.2 智能发言检测**：内置 16 kHz 推理权重与默认 `120 ms` 预录防吞字（可调 `0–150 ms`），支持连续灵敏度滑块、可调尾音保持、近场音量门槛与说话人声纹门控，降低远场轻人声误触发。
- **回声消除与抖动缓冲**：集成 WebRTC AEC3 回声消除与 WebRTC NetEQ 思路的 WSOLA 不变调变速自适应抖动缓冲。
- **响度与听感保护**：按用户独立的门控响度标准化（Gated LUFS）+ 5–8 kHz 去齿音（De-esser）+ 软限幅（Soft Limiter）。
- **空间音频与多人混音**：
  - 轻量化颅外化（恒功率声相 + ITD 延迟 + 头部遮蔽高架衰减）与防跳变智能自动分座。
  - Dan Dugan 增益共享自动混音（Gain-Sharing Automixer）与动态频谱避让（Spectral Unmasking）。
  - 可选统一舒适底噪（Comfort Noise），消除降噪门限带来的瞬间死寂感。
- **提示音与语音播报**：13 种内置重新设计的提示音（支持开关与自定义 WAV 替换）及可选的 Windows SAPI 语音播报。

### 界面与桌面功能（`mumble-win`）
- **纯 CPU 软件渲染**：基于 Slint `renderer-software` + 自绘无边框窗口，零 GPU / D3D / OpenGL / Vulkan 依赖，最小化至系统托盘后极低驻留。
- **主题与多语言**：Fluent Light / Dark 主题与简体中文 / English 双语切换。
- **频道与富媒体聊天**：支持频道搜索/隐藏空频道、频道详情/备注悬停卡片（含多媒体与已读状态）、图片与多媒体拖拽/粘贴发送（可取消发送）、本地时区时间戳与图片灯箱缩放查看。
- **全部 6 组快捷键**：PTT、静音、拒听、耳语、按住静音、录音均支持预设与自定义按键绑定（含鼠标侧键/中键及 Escape 取消）。
- **8 页偏好设置与管理**：音频设备、麦克风、听感与混音、快捷键与界面、个人资料、提示音与播报、故障排查、网络设置；内置 TOFU 证书校验、身份证书注册、频道编辑、ACL 与封禁管理。

---

## 下载与运行

前往 [GitHub Releases](https://github.com/Pycnocline/rustle/releases) 下载 `rustle-v<版本>-windows-x86_64.zip` 与 `SHA256SUMS.txt`，解压后直接运行 `rustle.exe`。

- 仅依赖 Windows 系统自带 DLL，无需安装额外运行库。
- 配置与证书默认保存于 `%APPDATA%\rustle`（兼容旧版 `%APPDATA%\mumble-lite` 目录）。

---

## 从源码构建与测试

### 前置依赖
- Rust `1.98+`（Edition 2024），`opus1` 为纯 Rust 实现，无需 C 编译器即可编译编解码器。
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
  mumble-dsp/   # 实时音频 DSP（Opus 1.6.1、DeepFilterNet3、Silero VAD v6.2、AEC3、NetEQ、空间混音、提示音）
  mumble-core/  # Mumble 协议会话、WASAPI 后端、配置、证书、头像与 Windows SAPI TTS
  mumble-win/   # Windows 桌面客户端（Slint 软件渲染、自绘窗口、托盘、全局热键、8 页设置）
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
- 感谢 `opus1`、`deep-filter-rt`、`aec3`、`mumble-client-protocol` 与 `slint` 等开源项目。
