---
name: channel-production-workflow
description: このリポジトリ配下の2人掛け合い解説動画制作プロジェクトでの実作業に使う汎用ワークフロー。「初期セットアップしたい」「マスタを世代交代したい」「PRを取り込んで」「サムネ／解説レイアウト／エンドカード／OP／立ち絵／音声／BGM・SE／台本をブラッシュアップしたい」「第N話を制作／レンダリングしたい」等の実作業指示で起動し、①初期セットアップ、②素材別ブラッシュアップ（専用ブランチ＆main向けPR自動作成）、③マスタ管理（PR自動回収・世代交代・_archive退避）、④各話制作を自動切替する。実作業を伴わない雑談・一般質問のみの場合は使用しない。
---
# 2人掛け合い解説動画スタジオ 統合ワークフロー（channel-production-workflow）

過去の会話履歴に頼らず、**現在のリポジトリの `main` ブランチ（`config/project.yaml`, `config/layout.yaml`, `docs/PRODUCTION_HANDOFF.md`）と、設定された Google Drive フォルダを唯一の正**として、ユーザーの短い指示から自動で役割を判定して作業を開始する。

---

## 1. 共通ブートストラップ（リモートVM／ローカルPC・WSL2両対応）

1. **リポジトリ＆Python環境の自動検出**：
   - ルートは `REPO_ROOT="$(git rev-parse --show-toplevel)"` で動的取得する（固定パスを決め打ちしない）。
   - リポジトリ直下に `.venv/bin/python`（Linux/WSL2/macOS）または `.venv/Scripts/python.exe`（Windows）が存在する場合は、**必ず `.venv` 内の Python / pytest を優先使用**する。
   - 作業開始時は `git fetch origin --prune` を実行し、最新の `origin/main` を基準にする。
2. **環境別の運用ルール**：
   - **リモートVM**：チャットごとに独立VMが立つため、開始時・再開時に必ず最新 `origin/main` を確認・反映する。
   - **ローカルPC（WSL2 / Windows / macOS）**：複数チャット並行時は **New Worktree モード**（または専用ブランチ）で作業ツリーを隔離する。`assets/` へ同期済みの確定素材は再利用可（Git 管理外）。
   - **APIキー（ローカル実行時）**：Gemini TTS/Image/Vision は `GOOGLE_API_KEY`、fal.ai 利用時のみ `FAL_KEY` を使用（`.env` 等の秘密情報は Git コミット厳禁）。
3. **必須参照ファイル（最小限だけ読む）**：
   - **全モード共通**：
     - `config/project.yaml`
     - `config/layout.yaml`
     - `docs/PRODUCTION_HANDOFF.md`
     - `docs/00_動画制作運用ルール.md`
   - **条件付き必読（台本・セリフ・テロップ・キャラ設定を扱うときのみ）**：
     - `config/characters/script_style_guide.md`
     - `config/characters/<出演キャラ>.yaml`
     - ※非台本作業（`thumbnail` / `layout` / `endcard` / `bgm_se` / 定例 PR 回収）では読み込まない。

---

## 2. モード自動判定

- **モード0：チャンネル初期セットアップ** — `config/project.yaml` が初期テンプレートのまま（`<YOUR_GITHUB_OWNER>` や `drive.project_root_id: ""` 等）の状態でチャンネル名・題材・キャラ・Drive ID を設定するとき
- **モードA：素材別ブラッシュアップ** — 解説レイアウト、OP、エンドカード、サムネ、立ち絵、音声、BGM/SE、台本・口調ルールの改善・調整
- **モードB：マスタ管理** — 「PRを取り込んで」「マージ依頼を確認」「マスタ世代交代」「`_archive/` 整理」
- **モードC：各話制作** — 第1話以降の台本作成・撮影リスト・素材照合・音声/画像生成・レンダリング・YouTube投稿キット作成

---

## 3. モード0：チャンネル初期セットアップ（初回のみ）

1. ユーザーから「チャンネル名（仮名可）・ジャンル／テーマ・メインキャラ2名・Google Drive ルートフォルダID」を確認する。
2. `config/project.yaml`（`project`, `youtube`, `drive`, `compliance`, `audio_policy`）、`config/layout.yaml`、`config/characters/<char_id>.yaml`、`docs/PRODUCTION_HANDOFF.md` を新チャンネル仕様へ更新する。
3. 必要に応じて Drive ルート配下に標準フォルダ（`素材/characters/`, `素材/audio/bgm/`, `素材/audio/se/`, `素材/templates/`, `撮影素材/`, `制作/`, `_archive/`）を作成し、ID を `config/project.yaml` と `docs/PRODUCTION_HANDOFF.md` へ記録する。
4. `pytest tests/test_pipeline_smoke.py tests/test_local_compat.py` 全パスを確認して `main` へ初期確定し、`master-v1` タグを打つ。

---

## 4. モードA：素材別ブラッシュアップ（専用ブランチ＋`main` 向けPR自動作成）

1. `main` への直接プッシュは禁止。最新の `origin/main` から `polish/<target>-YYYYMMDD` ブランチを切る。
2. 担当外ファイルおよび **`docs/PRODUCTION_HANDOFF.md`・`docs/00_動画制作運用ルール.md`** は編集しない（ドキュメント同期はマスタ専任）。
3. プレビュー画像／動画を生成してユーザー確認を得る（課金API利用時は必ず事前見積・承認を得る）。
4. 承認後、以下を確認してプッシュし、`gh pr create --base main` でマージ依頼 PR を作成する：
   - `pytest tests/test_pipeline_smoke.py tests/test_local_compat.py` 全パス
   - `git status` / `git diff --stat` でバイナリ未混入・担当外および `docs/` 未変更を確認
   - 新素材は Google Drive へ保存し、旧版・ボツ素材は自分で削除せず「ファイル名と Drive ID」を PR 本文の `_archive/ 退避候補` に記載する。

---

## 5. モードB：マスタ管理（PR自動回収・世代交代・`_archive/` 整理）

1. `git fetch origin --prune && git checkout main && git pull origin main`
2. `gh pr list --base main --state open --json number,title,headRefName,url,body` でオープン中 PR を一覧確認する。
3. 差分とガードレール（確定 `voice_id` 保護・バイナリ未混入・担当外未変更）を確認し、`gh pr merge <num> --merge --delete-branch` で順次統合する。
4. `pytest tests/test_pipeline_smoke.py tests/test_local_compat.py` 全パスを確認する。
5. `docs/PRODUCTION_HANDOFF.md` を有効な最新設定・最新 Drive ID のみへ簡潔同期して `main` へプッシュする。
6. PR 本文に `_archive/` 退避候補がある場合はユーザー承認のうえ Drive の `_archive/` 配下へ移動し、`素材/` 直下は常に最新版のみに保つ。
7. 「マスタを世代交代したい」時は未回収PRゼロ・ドキュメント簡潔化・テスト通過のうえ `master-vN` タグを打って旧マスタを卒業させる。

---

## 6. モードC：各話制作（EP01〜）

1. `config/project.yaml`, `config/layout.yaml`, `docs/PRODUCTION_HANDOFF.md` を読み込む（台本執筆・リライト時は `config/characters/script_style_guide.md` と `config/characters/<出演キャラ>.yaml` も必読）。
2. 共通基盤（`config/`・`src/`・`素材/`・`docs/PRODUCTION_HANDOFF.md`）は原則読み取り専用とし、共通仕様の変更はモードAへ切り出す。
3. **脚本先行型**で進める：一次情報リサーチ＆台本JSON/MD → 撮影リスト → 撮影素材照合 → **課金見積・承認後**に TTS / 補完画像生成 → レンダリング（`1920x1080 / 30fps / -14 LUFS`）→ YouTube投稿キット → Drive `制作/<NN>_<テーマ>/v1_draft/`（改版時は `v2_.../` 新設）へ保存。

---

## 7. 絶対厳守ガードレール

1. 確定済みの `voice_id` は絶対に削除・再作成しない。
2. `config/project.yaml` の `drive.project_root_id` 外（他チャンネルのフォルダ）には絶対に触れない。
3. 外部フリー音源・第三者著作物を AI 生成・編集・学習 API へ絶対に投入しない。
4. MP4・WAV・重いPNG・APIキー・認証情報は絶対に Git にコミットしない（Google Drive を正本にする）。
5. 課金を伴う API 実行前には必ず **回数・単価・概算コスト（USD/JPY）** を提示してユーザー承認を得る。
6. `config/project.yaml` の `compliance.disclaimer` や使用音楽クレジットを概要欄へ確実に反映する。
