# Commentary Video Studio Template

2人のキャラクターの掛け合いによる **YouTube 解説動画（1920×1080 / 30fps / -14 LUFS）** を、脚本先行型で半自動制作するための共通テンプレートリポジトリです。
Antigravity の **リモート環境（Linux VM）** と **ローカルPC（WSL2 Ubuntu 24.04 / Windows 11）** の両対応で動作します。

---

## 主な機能
- **脚本先行パイプライン** (`src/pipeline.py`)
  - `export-shotlist`: 台本 JSON からスマホ確認しやすい撮影リスト Markdown を自動出力
  - `match-media`: 実写写真・動画の自動照合（ファイル名ルール＋任意で Gemini Vision）
  - `estimate-cost`: 課金API実行前の完全オフライン見積（0円 dry-run）
  - `build-audio`: Gemini 3.8 Flash TTS（または MiniMax）＋ Praat/FFmpeg DSP（ピッチ・話速・ラウドネス均一化）
  - `gen-image`: Gemini Image による立ち絵・補完イラスト生成＆fal.ai BiRefNet 背景透過
  - `render`: 1920×1080 / 30fps / -14 LUFS 動画レンダリング（口パク・まばたき・字幕・章バッジ・情報カード・エリアマップ図解・任意OP・終了画面）
  - `build-youtube-kit` / `build-thumbnail`: 1280×720 サムネイル（2プリセット＋スマホ視認性シート）＆タイトル3案・概要欄・チャプター・カンマ区切りタグ一式を自動生成
- **同梱ワークフロースキル** (`.agents/skills/channel-production-workflow/SKILL.md`)
  - 初期セットアップ / 素材別ブラッシュアップ（専用ブランチ→PR自動作成） / マスタ管理（PR自動回収・世代交代・`_archive/`整理） / 各話制作を自動切替

---

## このテンプレートから新チャンネルを始める手順

### 1. GitHub で新リポジトリを作成
1. このリポジトリの右上にある緑ボタン **「Use this template」→「Create a new repository」** をクリック。
2. 新チャンネル用のリポジトリ名（例：`my-topic-commentary-studio`）を入力し、**Private** で作成します。

### 2. Google Drive フォルダを準備
Google Drive の `動画生成/` 配下に、新チャンネル専用の空フォルダを 1 つ作成します（他チャンネルのフォルダは混ぜないこと）。

### 3. Antigravity でプロジェクトを作成
* **リモートで始める場合**：`Create New Project` で手順 1 の新リポジトリと手順 2 の新 Drive フォルダだけを紐づけます。
* **ローカル（WSL2）で始める場合**：[docs/LOCAL_SETUP_WINDOWS.md](docs/LOCAL_SETUP_WINDOWS.md) の手順でクローン＆セットアップします。

### 4. 最初に差し替える設定ファイル（これだけで自分専用化できます）
最初のチャットで「**初期セットアップしたい**」と伝えるか、以下を編集します：
1. `config/project.yaml` — チャンネル名・サブタイトル・コンセプト・YouTubeタイトル雛形／基本タグ・Drive ID・権利表記（`compliance`）・音楽クレジット
2. `config/characters/` — `host_a.yaml` / `host_b.yaml` を自分のキャラクターID・口調・外見・確定 `voice_id` へ差し替え（`script_style_guide.md` のペア設定も調整）
3. `config/layout.yaml` — 配色・終了画面コピー・サムネプリセット・任意 OP 設定（地域チャンネルなら `map_card.polygon` や `thumbnail.watermark` も設定可能）
4. `docs/PRODUCTION_HANDOFF.md` — 確定設定・最新 Drive ID の引き継ぎ書

---

## ローカル動作確認（WSL2 / Linux）

```bash
python3 -m venv .venv
source .venv/bin/activate
bash env-setup.sh
pytest tests/test_pipeline_smoke.py tests/test_local_compat.py
```

詳しいローカル（WSL2 / Windows 11）構築・リモート併用手順は [docs/LOCAL_SETUP_WINDOWS.md](docs/LOCAL_SETUP_WINDOWS.md) を参照してください。
