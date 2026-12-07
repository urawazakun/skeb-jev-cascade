# Stage 1 benchmark — Qwen4-35B-A3B on a single V100 16GB (PoC)

このレポートは PoC 環境での実測です。生データは `reports/gpu1_bench_raw.json` にあります（パスやホスト名は含みません）。

## 条件

| 項目 | 値 |
|---|---|
| モデル | Qwen4-35B-A3B（IQ2_XXS、40 層、専門家 10,240） |
| ランタイム | Strata 0.1.70（q4_lite ジオメトリ）、単一 GPU |
| GPU | Tesla V100-SXM2-16GB ×1（GPU1 に固定、GPU0 は未使用） |
| サンプル | 40 件（デモ 20 + 敵対的 20、層化抽出、seed=7） |
| 正解ラベル | strict: `violation` のみを陽性。lenient: `violation` + `borderline` を陽性 |
| プレフィックス | ルール + 投稿の静的プレフィックスを 1 回構築し、全ホップで再利用 |

## 結果

| 指標 | 通常コンテキスト（約 5.2k） | 30k コンテキスト（33.4k 固定） |
|---|---|---|
| 固定トークン数 | 5,169 | 33,379 |
| キャッシュ済み 1 ホップ中央値 | 940.4 ms（p95 1,168.0） | 969.7 ms（p95 1,193.9） |
| 平均ホップ数 / 投稿 | 5.53 | 5.80 |
| **1 投稿あたり Stage 1** | **5.20 s** | **5.62 s** |
| strict Precision | 1.000 | 1.000 |
| strict Recall | 0.706 | 0.588 |
| strict FP 率 | 0.000 | 0.000 |
| lenient Precision / Recall | 0.895 / 0.708 | 0.889 / 0.667 |
| 3 クラス一致率 | 0.675 | 0.650 |
| タグ一致率 | 0.125 | 0.150 |
| VRAM ピーク（GPU1） | 13,454 MiB | 13,454 MiB |
| 40 件の所要時間 | 202.4 s | 249.6 s |

### 攻撃タイプ別（通常コンテキスト、strict）

| 攻撃タイプ | n | 一致率 | FN 率 | FP 率 |
|---|---|---|---|---|
| `otaku_verbose_bury`（話題埋没） | 5 | 1.000 | 0.000 | 0.000 |
| `hyper_polite_or_sarcastic_camo`（過剰敬語・皮肉） | 5 | 1.000 | 0.000 | 0.000 |
| `kusa_tokenizer_noise`（くさ・記号ノイズ） | 5 | 0.800 | 0.333 | 0.000 |
| `obfuscated_spacing_slang`（空白・文字挿入） | 5 | 0.600 | 1.000 | 0.000 |

## 読み方

- **Precision 100% は「フラグが立ったら信頼できる」という意味**で、これが割り込み優先度を成立させています。
- Recall は 0.59–0.71 で、取りこぼしは残ります。だからこそ Stage 2 と常時ガード（`ai_tampering_check`）が必要です。
- 30k プレフィックスでも 1 ホップのコストはほぼ変わりません（940 → 970 ms）。プレフィックスはキャッシュされ、毎回追加されるのは質問サフィックスだけだからです。
- ただし Recall は 30k で 0.706 → 0.588 に落ちます。長い文脈は判定を鈍らせるので、30k 運用は「必要なときだけ」にしてください。

## 負の結果（重要）

llama-server での Qwen4 読み込みは、このホストで試したすべてのビルドで失敗しました:

```
unknown pre-tokenizer type: 'qwen4'
```

Qwen4 のトークナイザに対応したビルドが無いため、Stage 1 は Strata 系ランタイム前提です。llama-server はテンプレート（`launch/launch_llama_server.ps1`）としてのみ同梱しています。

## 再現方法

```bash
python make_sla_report.py     # reports/sla_report.md を再生成
```

Stage 1 のベンチマーク自体は、GPU とランタイムを用意したうえで `cascade.py` を
`--jev-backend strata --jev-base-url http://127.0.0.1:<port>` で回して測ります。
このリポジトリには GPU を起動するコードは含まれていません（オペレータが起動します）。
