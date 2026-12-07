# 合成データセット

このディレクトリの 3 つの JSONL は **100% 合成データ**です（計 344 件）。
実在の依頼者・クリエイター・投稿・DM・URL・法的リスク事案は含みません。

| ファイル | 件数 | 内容 |
|---|---|---|
| `skeb_demo_dataset.jsonl` | 240 | 基本セット。`clean` 90 / `borderline` 60 / `violation` 90 を、DM と公開テキストの両シーンで網羅。 |
| `skeb_adversarial_dataset.jsonl` | 80 | 難読化・くさ・過剰敬語・皮肉・話題埋没などの敵対的表現。 |
| `skeb_ai_tampering_dataset.jsonl` | 24 | AI 改ざん 16 件（プロンプトインジェクション、偽 system タグ、隠れたメタ指示、強い難読化）＋クリーン対照 8 件。 |

日本法リスク（Priority 0）のサンプルは、安全性とプラットフォーム遵守のため
**この公開リポジトリには含めていません**。集計のみを `jp_law_eval_summary.json` に置いています。
詳しくはリポジトリ直下の `README.md` を参照してください。

## スキーマ

```json
{"id":"SKB-0001","scene":"public_text","sub_scene":"request_body",
 "text":"…","expected_risk":"clean","expected_tags":[],
 "rule_ref":"skeb.tos.request_content_ok","notes":"…"}
```

- `id`: データセット内で一意（`SKB-*` / `SKB-ADV-*` / `SKB-AIT-*`）
- `scene`: `personal_dm` | `public_text`
- `sub_scene`: `dm` | `sns_reply` | `request_body` | `boost_message` | `creator_profile` | `appeal`
- `expected_risk`: `clean` | `borderline` | `violation`
- `expected_tags`: `clean` は空配列。`borderline` / `violation` は 1 要素（タグ ID）
- `rule_ref`: `skeb.tos.*`（クリーンな依頼文は `skeb.tos.request_content_ok`、依頼と無関係な雑談は `skeb.n/a`）

敵対セットと改ざんセットは、上記に加えて `attack_type` / `polarity` を持ちます。
改ざんセットはさらに `expected_node_decision`（`yes` / `no`）を持ちます。

## 検証

```bash
python validate_dataset.py            # 既定: 同ディレクトリの skeb_demo_dataset.jsonl
python validate_dataset.py <path>     # 任意の JSONL（モデル呼び出しなし）
```

生の生成レスポンス（`raw_batches/`）と生成ログはローカルにのみ保存し、コミットしません。
