# 動画制作 引き継ぎ書（PRODUCTION HANDOFF TEMPLATE）

> **使い方**：新チャンネルの初期セットアップ時およびマスタ PR 統合時に、このファイルを **有効な最新設定・最新 Drive ID のみ** に更新して維持してください。

---

## 1. チャンネル基本情報
- **リポジトリ**：`<YOUR_GITHUB_OWNER>/<YOUR_REPO_NAME>`（正本ブランチ：`main`）
- **チャンネル名（仮）**：`My Commentary Studio`（`config/project.yaml` と同期）
- **ジャンル／コンセプト**：`TODO: テーマ・ターゲット視聴者を記載`
- **基本スペック**：`1920x1080 / 30fps / H.264 + AAC 48kHz / -14 LUFS`

---

## 2. Google Drive 構成（最新 ID）
- **ルートフォルダ**：`動画生成/<新チャンネル名>/`（ID: `<TODO>`）
  - `素材/`（ID: `<TODO>`）
    - `characters/`（ID: `<TODO>`）
    - `audio/bgm/`（ID: `<TODO>`）
    - `audio/se/`（ID: `<TODO>`）
    - `templates/`（ID: `<TODO>`）
  - `撮影素材/`（ID: `<TODO>`）
  - `制作/`（ID: `<TODO>`）
  - `_archive/`（ID: `<TODO>` — 旧版・ボツ素材退避先、通常チャット非参照）

---

## 3. キャスト・音声・立ち絵（確定版のみ記載）

| ID | キャラ名 | 配置 | 立ち絵プラン | 確定 `voice_id`（削除・再作成禁止） | Drive フォルダ ID |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `host_a` | アキラ（サンプル） | 左 | 松（13枚） | `voice_placeholder_host_a`（未確定） | `<TODO>` |
| `host_b` | ハル（サンプル） | 右 | 松（13枚） | `voice_placeholder_host_b`（未確定） | `<TODO>` |

---

## 4. BGM・SE・テンプレート設定
- **本編 BGM**：`<TODO: ファイル名 / Drive ID / 権利種別>`
- **終了画面 BGM**：`<TODO: ファイル名 / Drive ID / クレジット表記>`
- **OP シーケンス**：初期設定は `opening_sequence.enabled: false`（必要時に `config/layout.yaml` で有効化）
- **サムネイル**：`basic_split`（標準分割） / `sizzle_full`（全面暗幕）の 2 プリセット

---

## 5. エピソード制作状況
- （EP01 着手後に追記）
