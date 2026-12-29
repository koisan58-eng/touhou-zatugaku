# Windows 11 ローカル環境セットアップガイド（リモート併用）

本リポジトリを **Windows 11 ローカルPC（WSL2 / ネイティブ）** と **Antigravity リモート環境** の両方で併用するための手順書です。

---

## 1. おすすめの使い分け（ハイブリッド運用）

- **ローカルPCが得意（高速・10分制限なし・¥0）**：
  - Python / Pillow / FFmpeg による多コア並列レンダリング
  - 4K実写素材・完成動画の SSD 上での即時再生確認
- **クラウドAPIのまま維持がおすすめ（NVIDIA GPU不要・低コスト）**：
  - 音声合成（Gemini 3.8 Flash TTS）
  - 立ち絵・補完画像生成（Gemini Image）
  - 背景透過（fal.ai BiRefNet）

---

## 2. おすすめルートA：WSL2（Ubuntu 24.04）＋ Antigravity App【最推奨】

リモート VM と同じ Linux 環境になるため、**フォント（`NotoSansCJK-Black` / `Bold` / `Regular`）・`ffmpeg`・Git 改行コード（LF）の再現性が 100% 一致**します。

1. **WSL2（Ubuntu 24.04）を導入**（管理者 PowerShell）：
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
   PC を再起動し、Ubuntu 画面で UNIX ユーザー名・パスワードを設定します。
2. **基本ツール＆GitHub 認証**（Ubuntu ターミナル）：
   ```bash
   sudo apt update && sudo apt install -y git python3-venv python3-pip gh
   git config --global user.name "<YOUR_GITHUB_USERNAME>"
   git config --global user.email "<YOUR_EMAIL>"
   gh auth login
   gh auth setup-git
   ```
3. **クローン＆一括セットアップ**（必ず Ubuntu 側の `~/projects` へ配置）：
   ```bash
   mkdir -p ~/projects && cd ~/projects
   git clone https://github.com/<YOUR_GITHUB_OWNER>/<YOUR_REPO_NAME>.git
   cd <YOUR_REPO_NAME>
   python3 -m venv .venv
   source .venv/bin/activate
   bash env-setup.sh
   ```
4. **動作確認**：
   ```bash
   pytest tests/test_pipeline_smoke.py tests/test_local_compat.py
   ```
5. **API キー登録（ローカルから TTS / 画像生成も実行する場合のみ）**：
   ```bash
   echo 'export GOOGLE_API_KEY="<YOUR_GOOGLE_API_KEY>"' >> ~/.bashrc
   echo 'export FAL_KEY="<YOUR_FAL_KEY>"' >> ~/.bashrc
   source ~/.bashrc
   ```
6. **Antigravity App で開く**：
   - デスクトップ版 Antigravity App の **Projects → New Project → Add Folder** から `\\wsl.localhost\Ubuntu-24.04\home\<ユーザー名>\projects\<YOUR_REPO_NAME>` を追加します。
   - リポジトリ同梱スキル（`.agents/skills/channel-production-workflow/SKILL.md`）が自動読み込みされ、`.venv` も優先使用されます。

---

## 3. ルートB：Windows 11 ネイティブ（PowerShell）

WSL2 を使わず Windows 上で直接動かしたい場合の手順です。

1. **必須ツールを導入**（PowerShell）：
   ```powershell
   winget install --id Git.Git -e
   winget install --id Python.Python.3.12 -e
   winget install --id Gyan.FFmpeg -e
   winget install --id GitHub.cli -e
   ```
2. **クローン＆セットアップ実行**：
   ```powershell
   git clone https://github.com/<YOUR_GITHUB_OWNER>/<YOUR_REPO_NAME>.git
   cd <YOUR_REPO_NAME>
   powershell -ExecutionPolicy Bypass -File scripts\setup_local_windows.ps1
   ```
3. **フォントをリモートと揃える場合**：
   Google Fonts から **Noto Sans JP（Regular / Bold / Black）** を Windows にインストールするか、環境変数 `STUDIO_FONT_BOLD` / `STUDIO_FONT_REGULAR` / `STUDIO_THUMB_FONT` で明示指定できます。
