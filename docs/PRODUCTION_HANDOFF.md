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
      - `reimu/`（ID: `1Cdlr59zxNa4OK3tmeq4CA8xbab9cqJY4`）→ `matsu_v1/`（ID: `1tICQ_s8l6KvQtW-4xlJUfbCXFzx8jKmB`・15枚完備）／ `voice_nopraat_v1/`（ID: `1Yi5Kuvb6jqX5qSaQJ85gUr4XwtY1TjK3`・新ボイス試聴確定）
      - `marisa/`（ID: `1aet8eotJ4AUdIayx4yebvErZ37mFiCBx`）→ `matsu_v1/`（ID: `16gyzbeNjryyxGi9wkgLcgb0_iCNtyndr`・15枚完備）
      - `yuyuko/`（ID: `16EfqHpApQOPZjDZx5Tl9RH4Rtvd31uHK`）→ `matsu_v1/`（ID: `1csOhYqMJz8Jd9sHulA2_nvqcXaBFq2wM`・15枚完備）
      - `youmu/`（ID: `1iZu07elNKuP3E94lI2aja3MdbIcxJaxY`）→ `matsu_v1/`（ID: `1LyafqJyjX5t6DmF0_Jk-7qXo5Am9WfEE`・15枚完備）
    - `audio/`（ID: `1Fowsr7Ea-7n8XozuVsC7BQl4JobwSGD5`）
      - `bgm/`（ID: `1KZ5ILj209J0k2lBpuI7VoiY-Liqn-yVc`）
      - `se/`（ID: `12r8ykUoBGDcMQfj16wLvNiW9vtvILtrD`）
    - `templates/`（ID: `1mJS_WKTHJVAFmfG8El5uftLwhts5yb1M`）
  - `撮影素材/`（ID: `1Db0Hqzv6WL29uJcA-JDAEbkcT8ZaY382`）
  - `制作/`（ID: `1qELWyRik9VFhKOA4fFuHBVvhI7elEcAW`）
    - `01_maillard_reaction/`（ID: `1ah36ePHKS5TL3KhXhHgZGd40ePz37Frw`）→ `v1_draft/`（ID: `1wPtF86tFnFsAk1bUx07K3UANR4ZNn1ae`）
  - `_archive/`（ID: `1G2bTqdt3y_sOrPwcHbulxhOqeD-4xO1V` — 旧版・ボツ素材退避先、通常チャット非参照）

---

## 3. キャスト・確定音声・立ち絵設定（確定 `voice_id` 削除・変更禁止）

| ID | キャラ名 | 既定配置 | 立ち絵枠（`matsu_v1/` ID） | 確定 `voice_gemini38.voice_id` & DSP | 親 Drive フォルダ ID |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `marisa` | 霧雨魔理沙 | 左 | 松（`matsu_v1`・15枚完備 / `16gyzbeNjryyxGi9wkgLcgb0_iCNtyndr`） | **`voice_vx0s6abcorjt`**（`Marisa_T5_RemixCalm15_b` / `ffmpeg_atempo_only`, `speed: 0.96`, `highpass 80Hz` + `afftdn` + `highshelf 7.5kHz -3dB`, `pre_gain_db: -1.0`, `blocked_tts_styles: ["dry", "deadpan", "thoughtful"]`, 2パス・リニア `-14 LUFS`） | `1aet8eotJ4AUdIayx4yebvErZ37mFiCBx` |
| `reimu` | 博麗霊夢 | 右 | 松（`matsu_v1`・15枚完備 / `1tICQ_s8l6KvQtW-4xlJUfbCXFzx8jKmB`） | **`voice_ix5o7z77myxj`**（`Reimu_C1_D2_Up6` / `base: voice_czgk4e74js58` / `ffmpeg_atempo_only`・Praat不使用, `speed: 0.95`, `pre_gain_db: -1.0`, `send_tts_style: false`, 2パス・リニア `-14 LUFS`） | `1Cdlr59zxNa4OK3tmeq4CA8xbab9cqJY4` |
| `youmu` | 魂魄妖夢 | 左 | 松（`matsu_v1`・15枚完備 / `1LyafqJyjX5t6DmF0_Jk-7qXo5Am9WfEE`） | **`voice_99t8slxvb3ts`**（`Youmu_EarnestAttendant_A` / `ffmpeg_atempo_only`, `speed: 1.00`, `pre_gain_db: -1.0`, `send_tts_style: false`, 2パス・リニア `-14 LUFS`） | `1iZu07elNKuP3E94lI2aja3MdbIcxJaxY` |
| `yuyuko` | 西行寺幽々子 | 右 | 松（`matsu_v1`・15枚完備 / `1csOhYqMJz8Jd9sHulA2_nvqcXaBFq2wM`） | **`voice_adwcn6nfcn6p`**（`Yuyuko_E20_BreezyInsight_D1` / `ffmpeg_atempo_only`, `speed: 1.00`, `pre_gain_db: -1.0`, `send_tts_style: false`, 2パス・リニア `-14 LUFS`） | `16EfqHpApQOPZjDZx5Tl9RH4Rtvd31uHK` |

- アーカイブ保持（削除禁止）：
  - `reimu`（旧 Gemini 3.8 Praat併用版・新ボイスのベース元・API 上も削除禁止）: **`voice_czgk4e74js58`**（`Reimu_DryWitCool_D2`）
  - `reimu`（旧 MiniMax）: `voice_01a289346fdf70409d494eb88ef087dd_b393f49d8b2bb6ae_d7ecd9ba30af05f0a80fa06bb170c5e6`
  - `marisa`（旧 MiniMax）: `voice_01a28934b73979d0bf91c520c6c906b4_604053d4d450b9a9_d4b7226f6375339ae1a4794f224cf7f8`
- **共通音声・台本ルール（PR #2・#3 統合後）**：
  - Gemini 3.8 の `prompted` ボイスは二重演技（ピッチ低下）防止のため、新規台本では原則 `tts_style: null`。
  - `pause_after_sec` 目安（前後無音 `0.02s` トリム前提）：短文ラリー `0.25s` ／ 通常 `0.40〜0.45s` ／ 要点・小転換 `0.60〜0.70s` ／ セクション切替 `0.85s`。
  - 長尺 `retryDelay`（`> 120s`）時は即時停止して例外送出。
- 立ち絵・画像素材：4 キャラ全員、`素材/characters/<char_id>/matsu_v1/` へ松プラン必須 15 枚配備確認済み（2026-12-29）。
- 次期追加候補キャラ：`ran`（八雲藍）、`chen`（橙）（`config/characters/planned_roster.yaml`）。

---

## 4. レイアウト・BGM・SE・テンプレート設定

- **サムネイル**：`basic_split` / `sizzle_full` の 2 プリセット。既定キャラは **左 `marisa` ／ 右 `reimu`**、`default_tag: "進化×科学雑学"`、`default_subcopy: "科学と進化の歴史で解き明かす！"`。**少し知的な色味へ調整予定**（`polish/thumbnail` で比較プレビュー→PR）。
- **終了画面**：既定キャラは **左 `marisa` ／ 右 `reimu`**、`subscribe_tagline: "地球と生命の進化から日常の「なぜ？」を解き明かす！"`。**既存の終了画面構成・お茶アニメ素材を流用し、音声のみ本チャンネル用に再作成する方針**（`素材/templates/`［`1mJS_WKTHJVAFmfG8El5uftLwhts5yb1M`］へ流用素材を配置後、`polish/endcard` で音声作成＆PR）。
- **OP シーケンス**：**当面保留**（`opening_sequence.enabled: false` のまま、後から追加）。
- **音声・BGM・SE 方針**（`audio_policy.mode: free_primary`）：
  - **キャラ音声**：確定済み Gemini 3.8 の 4 名（`voice_id` 変更不可）をそのまま継続利用。
  - **BGM・SE**：主に商用利用可のフリー音源から新規調達予定（未選定）。候補確定後に `素材/audio/bgm/`（`1KZ5ILj209J0k2lBpuI7VoiY-Liqn-yVc`）・`se/`（`12r8ykUoBGDcMQfj16wLvNiW9vtvILtrD`）の Drive ID・クレジット表記・URL を `config/project.yaml` へ登録する。
  - **厳守**：外部フリー音源・東方原曲・第三者著作物の AI API 投入は厳禁（クレジット必須表記の省略禁止）。

---

## 5. エピソード制作状況・企画テーマ候補

- **EP01（`01_maillard_reaction`）**：
  - テーマ：**「なぜ、こんがり焼いたものは美味しいの？」**（メイラード反応×栄養・安全のシグナル）
  - 出演ペア：`marisa × reimu`（霧雨魔理沙×博麗霊夢）
  - ステータス：**確定台本 v4（97行・10カット・`info_card` 9枚・字幕3,024字／TTS 3,106字）＆撮影リスト追加済み**（`episodes/01_maillard_reaction/`、Drive `v1_draft/`: `1wPtF86tFnFsAk1bUx07K3UANR4ZNn1ae`、PR #1 にて v2 音声向け `pause_after_sec` / `tts_style` 調整も取り込み済み）。
- **EP02 以降の企画テーマ候補**：
  1. どうして人間はビタミンを食事から取らないといけないの？（合成能力の喪失×生存コストの節約）
  2. 人間はなぜ髪があるの？（体温調節・保護×進化のトレードオフ）
  3. 糖と脂肪を取ると、なぜ太るの？（飢餓への適応×現代環境とのミスマッチ）
  4. 痛み止めを飲むと、なぜ胃が痛くなるの？（生体防御システムと薬理作用の仕組み／医療免責必須）

---

## 6. 新規チャットの始め方

`channel-production-workflow` スキル導入済みのため、短い一言から作業を開始できます：
- **素材別ブラッシュアップ**：「立ち絵（／BGM・SE／サムネ／終了画面／OP／台本）をブラッシュアップしたい」（専用ブランチ `polish/*` → `main` 向け PR を自動作成）
- **マスタ管理**：「PRを取り込んで」「マスタを世代交代したい」
- **各話制作**：「第1話『こんがり焼いたものはなぜ美味しいの？』を制作したい」

（課金 API 実行前には必ず回数・単価・概算コストを提示してユーザー承認を得ること）
