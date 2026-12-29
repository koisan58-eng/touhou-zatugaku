# 動画制作 引き継ぎ書（PRODUCTION HANDOFF）

> **正本ブランチ：`main`（マイルストーンタグ：`master-v1`）**
> 新しいチャットでは過去の会話履歴に頼らず、**まず本書と `config/project.yaml`・`config/layout.yaml`・`docs/00_動画制作運用ルール.md` を読むこと**。
> ワークフローは **`channel-production-workflow`** スキル（`.agents/skills/channel-production-workflow/SKILL.md`）で、素材別ブラッシュアップ（`polish/*` → PR）・マスタ管理・各話制作へ自動切替する。

---

## 1. チャンネル基本情報・確定方針

- **リポジトリ**：`koisan58-eng/touhou-zatugaku`（正本ブランチ：`main`）
- **チャンネル名（仮）**：`東方雑学解説`（サブタイトル：`進化と科学で読み解く身近な疑問`）
- **コアメッセージ**：**「この世界は、地球と生き物たちが紡いだ歴史の結果でできている」**
- **ジャンル／コンセプト**：食文化・人体の仕組み・薬や健康など誰もが一度は抱く「身近な疑問」を、現象のメカニズムだけでなく**進化の歴史（選択的進化［自然選択］・生存コスト［トレードオフ］）**と結びつけて、東方Projectキャラクターの自然な掛け合いで解き明かす。
- **必須4段階構成**：**「身近な疑問 → 科学的な仕組み → 進化上の理由（選択圧・生存コスト） → 現代の私たちへのつながり」**（単なる豆知識の羅列にしない）。
- **権利表記・医療免責方針**：
  - `compliance.cast_credit_suffix` / `compliance.disclaimer` にて **「東方Project」（上海アリス幻樂団）の二次創作である旨** を必ず明記（原作公式素材・原曲・第三者著作物の無断使用なし）。
  - 健康・薬・人体を扱う回では、**一般的な科学・進化生物学の教養解説であり医療アドバイス・診断・治療の推奨ではない旨（体調不良や服薬・副作用の判断は必ず医師・薬剤師などの専門家へ相談する旨）** を本編／`info_card`・概要欄の双方へ必ず含める。
  - 科学的な定説と進化仮説は明確に言い分ける。
- **基本動画スペック**：`1920x1080 / 30fps / H.264 + AAC 48kHz / -14 LUFS`
- **台本・演出ルール正本**：`config/characters/script_style_guide.md`（全キャスト共通＋§7ペア別モジュール）・`config/characters/<char_id>.yaml`・`config/project.yaml`

---

## 2. Google Drive 構成（最新 ID・ルート配下のみ操作）

- **ルートフォルダ**（`東方雑学解説/`）: `1PCyWNxPxMcRNBf_QlBWNhFYKQenNZTvE`
  - `素材/`（ID: `1D5umd0wY723XlqyZYm8_MSIzNoj5mjRt`）
    - `characters/`（ID: `1se91EeX2_nyK994vhnUVpHEksIne2tp2`）
      - `reimu/`（ID: `1Cdlr59zxNa4OK3tmeq4CA8xbab9cqJY4`）
      - `marisa/`（ID: `1aet8eotJ4AUdIayx4yebvErZ37mFiCBx`）
      - `yuyuko/`（ID: `16EfqHpApQOPZjDZx5Tl9RH4Rtvd31uHK`）
      - `youmu/`（ID: `1iZu07elNKuP3E94lI2aja3MdbIcxJaxY`）
    - `audio/`（ID: `1Fowsr7Ea-7n8XozuVsC7BQl4JobwSGD5`）
      - `bgm/`（ID: `1KZ5ILj209J0k2lBpuI7VoiY-Liqn-yVc`）
      - `se/`（ID: `12r8ykUoBGDcMQfj16wLvNiW9vtvILtrD`）
    - `templates/`（ID: `1mJS_WKTHJVAFmfG8El5uftLwhts5yb1M`）
  - `撮影素材/`（ID: `1Db0Hqzv6WL29uJcA-JDAEbkcT8ZaY382`）
  - `制作/`（ID: `1qELWyRik9VFhKOA4fFuHBVvhI7elEcAW`）
  - `_archive/`（ID: `1G2bTqdt3y_sOrPwcHbulxhOqeD-4xO1V` — 旧版・ボツ素材退避先、通常チャット非参照）

---

## 3. キャスト・確定音声・立ち絵設定（確定 `voice_id` 削除・変更禁止）

| ID | キャラ名 | 既定配置 | 立ち絵枠 | 確定 `voice_gemini38.voice_id` & DSP | 新 Drive フォルダ ID |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `marisa` | 霧雨魔理沙 | 左 | 松（`matsu`） | **`voice_vx0s6abcorjt`**（`Marisa_T5_RemixCalm15_b` / `ffmpeg_atempo_only`, `speed: 1.08`, `pre_gain_db: -1.0`, `-14 LUFS`） | `1aet8eotJ4AUdIayx4yebvErZ37mFiCBx` |
| `reimu` | 博麗霊夢 | 右 | 松（`matsu`） | **`voice_czgk4e74js58`**（`Reimu_DryWitCool_D2` / `praat_change_gender`, `pitch_scale: 1.050`, `formant_shift: 1.0`, `pre_gain_db: -3.0`, `speed: 1.00`, `-14 LUFS`） | `1Cdlr59zxNa4OK3tmeq4CA8xbab9cqJY4` |
| `youmu` | 魂魄妖夢 | 左 | 松（`matsu`） | **`voice_99t8slxvb3ts`**（`Youmu_EarnestAttendant_A` / `ffmpeg_atempo_only`, `speed: 1.00`, `pre_gain_db: -1.0`, `-14 LUFS`） | `1iZu07elNKuP3E94lI2aja3MdbIcxJaxY` |
| `yuyuko` | 西行寺幽々子 | 右 | 松（`matsu`） | **`voice_adwcn6nfcn6p`**（`Yuyuko_E20_BreezyInsight_D1` / `ffmpeg_atempo_only`, `speed: 1.00`, `pre_gain_db: -1.0`, `-14 LUFS`） | `16EfqHpApQOPZjDZx5Tl9RH4Rtvd31uHK` |

- アーカイブ保持（削除禁止・旧 MiniMax `voice_id`）：
  - `reimu`: `voice_01a289346fdf70409d494eb88ef087dd_b393f49d8b2bb6ae_d7ecd9ba30af05f0a80fa06bb170c5e6`
  - `marisa`: `voice_01a28934b73979d0bf91c520c6c906b4_604053d4d450b9a9_d4b7226f6375339ae1a4794f224cf7f8`
- 立ち絵・画像素材の格納：新チャンネルの各 `素材/characters/<char_id>/` へ配置予定（`art_spec`・`subtitle_style`・`expressions` 定義は移行済み）。
- 次期追加候補キャラ：`ran`（八雲藍）、`chen`（橙）（`config/characters/planned_roster.yaml`）。

---

## 4. レイアウト・BGM・SE・テンプレート設定

- **サムネイル**：`basic_split` / `sizzle_full` の 2 プリセット。既定キャラは **左 `marisa` ／ 右 `reimu`**、`default_tag: "進化×科学雑学"`、`default_subcopy: "科学と進化の歴史で解き明かす！"`。
- **終了画面**：既定キャラは **左 `marisa` ／ 右 `reimu`**、`subscribe_tagline: "地球と生命の進化から日常の「なぜ？」を解き明かす！"`。
- **OP シーケンス**：`opening_sequence.enabled: false`（必要時に別ブラッシュアップで設計・有効化）。
- **本編／終了画面 BGM・SE**：未選定（新チャンネルの `素材/audio/bgm/`・`se/` へ格納・確定後に `config/project.yaml` へ追記。東方原曲・第三者著作物の AI 投入禁止）。

---

## 5. 企画テーマ候補・エピソード制作状況

- **初期企画テーマ候補（未着手・¥0）**：
  1. なぜ、こんがり焼いたものは美味しいの？（メイラード反応×栄養・安全のシグナル）
  2. どうして人間はビタミンを食事から取らないといけないの？（合成能力の喪失×生存コストの節約）
  3. 人間はなぜ髪があるの？（体温調節・保護×進化のトレードオフ）
  4. 糖と脂肪を取ると、なぜ太るの？（飢餓への適応×現代環境とのミスマッチ）
  5. 痛み止めを飲むと、なぜ胃が痛くなるの？（生体防御システムと薬理作用の仕組み／医療免責必須）
- **エピソード進捗**：初期セットアップ完了（`master-v1`）。EP01 着手待ち。

---

## 6. 新規チャットの始め方

`channel-production-workflow` スキル導入済みのため、短い一言から作業を開始できます：
- **素材別ブラッシュアップ**：「立ち絵（／BGM・SE／サムネ／終了画面／OP／台本）をブラッシュアップしたい」（専用ブランチ `polish/*` → `main` 向け PR を自動作成）
- **マスタ管理**：「PRを取り込んで」「マスタを世代交代したい」
- **各話制作**：「第1話『こんがり焼いたものはなぜ美味しいの？』を制作したい」

（課金 API 実行前には必ず回数・単価・概算コストを提示してユーザー承認を得ること）
