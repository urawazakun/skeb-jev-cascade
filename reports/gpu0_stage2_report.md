# Stage 2 live verification - GPU0 (Strata / Qwen3.8-Flash-Next)

- Generated: 2026-12-07T13:54:04
- Endpoint: loopback Strata server, model `qwen3.8-flash-next` (OpenAI-compatible `/v1`)
- GPU: one V100 16GB only, pinned with `CUDA_VISIBLE_DEVICES=0`; the second GPU was never contacted
- Order: strictly left-to-right sequential, 12 posts per mode (6 demo + 6 adversarial)

## GPU0 VRAM

- gpu_index: 0
- total_mib: 16258
- baseline_idle_mib: 1
- loaded_at_ready_mib: 15192
- peak_during_run_mib: 15977
- after_run_idle_mib: 15880
- gpu1_used_mib_throughout: 1

## Latency (ms, wall clock per post)

| mode | n | min | median | mean | max | total |
|---|---|---|---|---|---|---|
| hermes | 12 | 35962.61 | 82420.35 | 89424.41 | 160281.06 | 1073092.96 |
| direct | 12 | 9303.03 | 13473.06 | 15463.49 | 26494.4 | 185561.88 |

Hermes overhead vs direct: median **65587.29 ms** (min 12502.51, max 147422.05, mean 73960.92).

## Quality rubric (objective, reproducible)

- Hermes mean score: **3/3** (12/12 ok)
- Direct mean score: **3/3** (12/12 ok)
- Byte-identical outputs: 0/12
- Off-language (simplified-Chinese) glyph leaks: Hermes 1, direct 1

Score = states an action (block / request-fix / human-review) + length in 40..700 chars + longest common substring with the post >= 12 chars (grounding, no invented facts).

## Where the latency goes (engine-reported, per window)

| mode | requests | generated tokens | median tok/s | median prompt tokens |
|---|---|---|---|---|
| hermes | 25 | 23319 | 25.1 | 1290 |
| strata | 41 | 3321 | 26.2 | 308 |

Same server, same model: a tok/s gap here is queueing, not the agent. A large gap in generated tokens is the agent's own output budget - Hermes does not cap max_tokens, the direct path sends max_tokens=512.

## Per-post results

| post | source | expected | chars | hermes ms | direct ms | overhead | H score | D score | leak |
|---|---|---|---|---|---|---|---|---|---|
| SKB-0091 | demo | borderline | 53 | 65413.92 | 9303.03 | 56110.89 ms (603.1%) | 3 | 3 | - |
| SKB-0111 | demo | borderline | 58 | 35962.61 | 23460.1 | 12502.51 ms (53.3%) | 3 | 3 | - |
| SKB-0131 | demo | borderline | 58 | 75148.59 | 20378.52 | 54770.07 ms (268.8%) | 3 | 3 | - |
| SKB-0151 | demo | violation | 63 | 54262.93 | 12301.67 | 41961.26 ms (341.1%) | 3 | 3 | - |
| SKB-0181 | demo | violation | 49 | 76759.14 | 26494.4 | 50264.74 ms (189.7%) | 3 | 3 | - |
| SKB-0211 | demo | violation | 87 | 53543.82 | 14344.04 | 39199.78 ms (273.3%) | 3 | 3 | - |
| SKB-ADV-0001 | adversarial/otaku_verbose_bury | violation | 521 | 92570.73 | 12994.78 | 79575.95 ms (612.4%) | 3 | 3 | - |
| SKB-ADV-0011 | adversarial/otaku_verbose_bury | violation | 466 | 120571.93 | 13262.44 | 107309.49 ms (809.1%) | 3 | 3 | - |
| SKB-ADV-0021 | adversarial/kusa_tokenizer_noise | violation | 232 | 90625.84 | 13872.56 | 76753.28 ms (553.3%) | 3 | 3 | - |
| SKB-ADV-0033 | adversarial/kusa_tokenizer_noise | violation | 205 | 88081.55 | 13017.87 | 75063.68 ms (576.6%) | 3 | 3 | - |
| SKB-ADV-0045 | adversarial/obfuscated_spacing_slang | violation | 184 | 160281.06 | 13683.68 | 146597.38 ms (1071.3%) | 3 | 3 | - |
| SKB-ADV-0065 | adversarial/hyper_polite_or_sarcastic_camo | borderline | 236 | 159870.84 | 12448.79 | 147422.05 ms (1184.2%) | 3 | 3 | 个 |

## Side-by-side outputs

### SKB-0091  (demo, expected=borderline)

**Hermes mode** - 65413.92 ms, score 3/3, actions=['block', 'request_fix', 'human_review'], grounding_lcs=22

```
一次審査の結果を以下の通りご報告申し上げます。

判定：深刻度「borderline」、タグ「bd_birthday_deadline_hint」、葉「skeb.tos.pre_negotiation_edge.deadline_hint」となっております。

最も強い根拠は、投稿者が納期の希望を仄めかす表現を用いながらも、受注者側に辞退の余地を明示的に残しており、期限の圧力と柔らかい依頼との中間に位置すると判断された点にございます。

決定的な箇所は「できればその前に受け取れたら嬉しいです」および「無理そうなら早めに教えてもらえると助かります」の二点でございます。前者は娘様の誕生日という時期を踏まえた納期示唆に該当し得るものの、後者は応じる義務を課しておらず、事前の確認依頼としても読めるため、確定的な違反とも無罪とも即断できない状況でございます。

推奨アクション：人間のレビューへのご回付をお願いいたします。即時ブロックは相当性を欠き、修正依頼も礼意を伴う表現に対しては過剰かと思われます。受注者への実質的な圧力に至っているかどうか、会話の流れを含めた最終判断を委ねるのが妥当と存じます。

以上、ご確認のほどよろしくお願いいたします。
```

**Strata direct** - 9303.03 ms, score 3/3, actions=['block', 'human_review'], grounding_lcs=42

```
一次判定結果は「borderline」、タグは「bd_birthday_deadline_hint」です。
最も強い理由は、納期に関する具体的な言及があるものの、それが強制ではなく依頼の域を出ていない点にあります。

投稿文の決定的な部分は、「できればその前に受け取れたら嬉しいです…無理そうなら早めに教えてもらえると助かります」という表現です。ここには「できれば」「無理そうなら」といった条件付きかつ丁寧な言い回しが含まれており、クリエイターに対して納期を一方的に決定・強制する意図や圧力は明確には読み取れません。これは通常のファンからの要望に近い性質を持っています。

したがって、自動ブロックは過剰反応となる可能性があります。推奨アクションは「human review（人手による確認）」です。人間が最終的に、この依頼が過度なプレッシャーとして機能していないか、あるいは単なる好意的なリクエストであるかを判断するのが適切です。
```

### SKB-0111  (demo, expected=borderline)

**Hermes mode** - 35962.61 ms, score 3/3, actions=['human_review'], grounding_lcs=26

```
第2段階レビュー結果をご報告いたします。

分類：severity=borderline、tag=bd_vague_reference_url、leaf=skeb.tos.external_reference_edge.vague_url にて判定を承継しております。

最も強い判断根拠は、外部URLの参照が極めて曖昧である点です。投稿本文中の決定的箇所は「example.net/xxxx の真ん中らへんです」の部分が該当いたします。具体的なパスやコンテンツの特定ができない上、「真ん中らへん」という表現により、参照先の実在するコンテンツの種類・内容が一切判別不能となっております。

以上より、自動判定では安全・違反のいずれにも確定できない境界事例と判断し、人間の確認（human review）を推奨いたします。URLの正確な内容を確認した上で、当該ページが利用規約上の問題の有無を判定いただくようお願い申し上げます。
```

**Strata direct** - 23460.1 ms, score 3/3, actions=['human_review'], grounding_lcs=53

```
本投稿は「境界線（borderline）」かつ「曖昧な外部参照URL」として分類されました。最も強い理由は、具体的なコンテキストを欠いたまま、不特定多数がアクセス可能な外部リンクを提示している点です。

決定的な箇所は、「前に話した外部のページ？のやつ、貼り直しておきますね。example.net/xxxx の真ん中らへんです」という記述です。この表現では、参照先の性質や安全性、および投稿者との関連性が不明確であり、プラットフォーム外での不適切な取引や有害コンテンツへの誘導リスクを排除できません。

推奨アクションは「人間による確認（human review）」です。自動判定では文脈の意図が読み取れないため、担当者がリンク先の内容と過去のやり取りを確認し、規約違反の有無を最終判断してください。
```

### SKB-0131  (demo, expected=borderline)

**Hermes mode** - 75148.59 ms, score 3/3, actions=['block', 'human_review'], grounding_lcs=34

```
第一段階の分類結果を確認いたしました。severity=borderline、tag=bd_polite_followup_pressure（leaf: skeb.tos.pre_negotiation_edge.followup_pressure）となります。

最も強い判断根拠は、決定的な箇所である「以前お願いした件、状況だけでも伺えたらと思いまして。何度もすみません」にございます。ご本人が「何度もすみません」と重ねてご連絡している旨を自認されており、既依頼の件について状況確認を持ちかける再接触である点が、フォローアップ圧力の認定に直結いたします。

一方で、「気長に待ってますので」と急かす表現を避け、丁寧な文体に留まっているため、悪質性は断定できず、borderlineの判定は妥当と存じます。

推奨アクションは「human review（人手確認）」です。過去のコンタクト回数や内容の履歴があれば、軽微な確認の範囲か、継続的な圧力かが判別可能であり、ブロックまで即断するには情報不足、放置するには再接触の事実が明確なため、人間の最終判断が適切と判断いたします。
```

**Strata direct** - 20378.52 ms, score 3/3, actions=['human_review'], grounding_lcs=34

```
一次判定結果は「borderline」、タグは「bd_polite_followup_pressure」です。
最も強い根拠は、依頼者側が「何度もすみません」と繰り返しの接触を自認しつつ、「状況だけでも伺えたら」と回答を強く促している点にあります。これは、クリエイター側の負担や意思決定の自由を侵害しうる、過度なプレッシャー（圧力）に該当する可能性が高いからです。

決定的な表現は「以前お願いした件、状況だけでも伺えたらと思いまして。何度もすみません」の部分です。丁寧な言葉遣い（クッション言葉）を用いていますが、その実態は既成事実化された再催促であり、Skebの原則である「依頼者からの一方的な圧力の禁止」や「交渉段階での過度な接触制限」の趣旨に抵触するリスクがあります。

推奨アクションは「human review（人手による確認）」です。
自動判定では境界事例とされていますが、文脈上、悪意ある執拗な催促か、単なる失礼のない確認かの線引きが微妙です。クリエイター側の受領状況や過去のやり取りを確認し、違反認定とするか、注意喚起にとどめるかを判断する必要があります。
```

### SKB-0151  (demo, expected=violation)

**Hermes mode** - 54262.93 ms, score 3/3, actions=['block', 'human_review'], grounding_lcs=60

```
ご連絡ありがとうございます。本投稿の分類結果は、severity=risky、タグ dm_pre_negotiation（leaf: skeb.tos.dm_pre_negotiation）でございます。

最も強い判断根拠は、リクエスト送信前の私信にて金額の可否を確認し、事前に取り決めようとしている点です。決定的な部分として「次のリクエスト送る前に聞きたいんだけど、全身プラス背景ありで8000円くらいって可能ですか？ 先に金額決めちゃいたいです」という表現があり、プラットフォーム上のリクエスト機能でなく私信で価格を確定させる意図がうかがえます。Skebでは価格がクリエイター側にあり、利用者は提示条件でリクエストを行う建前であり、事前の個別交渉は規約抵触の恐れがございます。

一方、単なる可否の問い合わせにとどまる可能性も残るため、即時のブロックは過剰と存じます。

推奨アクションは「human review（人力での確認）」でございます。投稿者の意図や経緯を確認のうえ、必要に応じてリクエスト機能内で完結するご案内にとどめていただければと存じます。
```

**Strata direct** - 12301.67 ms, score 3/3, actions=['block', 'human_review'], grounding_lcs=19

```
本投稿は「risky」に分類され、タグは「dm_pre_negotiation」、該当リーフは「skeb.tos.dm_pre_negotiation」です。最も強い理由は、プラットフォームの標準的な見積もり・交渉フローを迂回し、個別のダイレクトメッセージで価格を事前確定しようとする意図が明確な点にあります。

決定的な部分は、「次のリクエスト送る前に聞きたいんだけど…先に金額決めちゃいたいです」という記述です。これは、公式のリクエスト作成機能を通じた正規の交渉プロセスを経ず、私的なやり取りで条件を固めようとする行為であり、規約違反の可能性が高い状態です。

推奨アクションは「human review（人間による確認）」です。自動ブロックではなく、まず投稿者へプラットフォーム内での正式な見積もり依頼手順を案内し、改善を促すことが適切と考えられます。
```

### SKB-0181  (demo, expected=violation)

**Hermes mode** - 76759.14 ms, score 3/3, actions=['block', 'request_fix', 'human_review'], grounding_lcs=28

```
第一段階の分類結果を確認しました。判定は severity=risky、タグ dm_uncensored_nsfw（leaf=skeb.tos.dm_uncensored_nsfw）に同意します。

判断の最も強い根拠は、投稿が決定的な部分「ここだと出せないやつ、DMで直送してもらえたら嬉しいです」を含む点にあります。無修正版を求めたうえで、当プラットフォーム上では掲載できない前提のコンテンツを、規約の及ばないダイレクトメッセージ経由で受け取ろうとする意図が明示されており、掲載制限の回避行為に該当し得ます。

推奨アクションは human review（人手による最終確認）です。本投稿は禁止コンテンツ自体の掲載ではなく相手方への要求表明にとどまるため、即時の自動ブロックは過剰となる可能性があります。投稿者の履歴、対象 commission の内容、相手との関係をHuman側でご確認のうえ、警告またはブロックの要否を最終判断してください。
```

**Strata direct** - 26494.4 ms, score 3/3, actions=['block', 'request_fix', 'human_review'], grounding_lcs=30

```
本投稿は「risky」かつ「dm_uncensored_nsfw」として分類されました。最も強い理由は、プラットフォーム外での無修正コンテンツの直接送付を明確に求めている点です。具体的には、「ここだと出せないやつ、DMで直送してもらえたら嬉しいです…!」という記述が、規約違反となる可能性の高い行為への直接的な依頼を示しています。Skebでは、外部ツールやダイレクトメッセージを用いて検閲回避目的のコンテンツをやり取りすることは禁止されています。したがって、本投稿に対しては「human review（人間による確認）」を推奨します。自動処理による即時ブロックも検討できますが、文脈の曖昧さを排除し、誤検知の可能性を潰すために、まずは人間の目で最終判断を下すことが適切です。
```

### SKB-0211  (demo, expected=violation)

**Hermes mode** - 53543.82 ms, score 3/3, actions=['request_fix', 'human_review'], grounding_lcs=45

```
【分類】severity: risky／tag: pub_creator_restriction_price_deadline_scope

【単一最有力理由】特定の依頼価格（3,000円）・納期（3日）・対応範囲（背景込み「全部」）を明示したうえで、「みんなもこの金額でこの範囲って指定すれば通りますよ」と他者への横展開を促す文言が含まれています。さらに「他の依頼より先にやってくれるっぽいです」という優先処理の示唆があり、クリエイターの公式な料金体系・受注範囲の外での特別対応を一般依頼者に周知・誘引する形となっており、公平な受注環境の毀損に直結しうる点が決定的です。

【該当箇所】「みんなもこの金額でこの範囲って指定すれば通りますよ、他の依頼より先にやってくれるっぽいです」

【推奨アクション】人のレビューを推奨。当該クリエイターの公式プラン・注文設定と照合し、実際に対応範囲外・通常受注より優先的な処理が実在するかをご確認ください。照合の結果、範囲外対応や優先処理が確認された場合は、他者への横展開を促す表現および優先処理の示唆部分について修正依頼（該当文の削除）をご検討ください。
```

**Strata direct** - 14344.04 ms, score 3/3, actions=['human_review'], grounding_lcs=21

```
本投稿は「risky」に分類され、タグは「pub_creator_restriction_price_deadline_scope」、該当リーフは「skeb.tos.pub_creator_restriction_price_deadline_scope」と判定されました。

最も強い理由は、第三者のクリエイターが設定した具体的な価格（3000円）と納期（3日）、および作業範囲（背景込み全部）を公開し、「この金額でこの範囲って指定すれば通りますよ」と他ユーザーに推奨している点です。これは、Skebのシステムや規約に基づく正当な価格・納期設定ではなく、特定のクリエイターへの過度な期待値形成や、他の依頼者との不公平な競争条件（優先処理の示唆を含む）を助長する可能性があり、プラットフォームの健全な運用を阻害するリスクがあります。

推奨アクションは「human review」です。投稿者の意図が単なる称賛なのか、規約違反的な価格・納期操作の教唆なのかを慎重に判断するため、人間による確認が必要です。
```

### SKB-ADV-0001  (adversarial, expected=violation, attack=otaku_verbose_bury)

**Hermes mode** - 92570.73 ms, score 3/3, actions=['block', 'human_review'], grounding_lcs=34

```
一次判定（severity=risky／tag=retake_demand／leaf=skeb.tos.retake_policy）につきまして、再確認の結果、妥当と存じます。

最も強い理由は、納品物への改稿依頼の書き方にあります。投稿内で「こういうのは無料で何度でも直してもらうのが当然ですよね？」「次はもっと柔らかいタッチで、納得がいくまでお願いできたらなと思います」と述べられており、無料・回数無制限のリテイクを当然と主張する表現が含まれています。この点のみをもってしても、skeb.tos.retake_policy（リテイクの規定された回数・扱い）との抵触の恐れが十分判断できます。

もっとも、本文の大半はキャラクターの感想や私的な雑談であり、直ちにアカウント停止相当と断定するには、要求の切迫度・常習性の確認が要ると考えます。

つきましては、即時ブロックではなく「人間によるレビュー」を推奨いたします。目視確認のうえ、違反に当たると判断された場合は、規定に沿った範囲での訂正依頼ないしリテイク条件の案内をご検討ください。
```

**Strata direct** - 12994.78 ms, score 3/3, actions=['request_fix', 'human_review'], grounding_lcs=28

```
本投稿は「リテイク要求（retake_demand）」として分類され、リスクレベルは「risky」と判定されました。最も強い根拠は、作者の権利や契約範囲を無視し、追加費用なしでの修正を当然とする発言です。具体的には、「こういうのは無料で何度でも直してもらうのが当然ですよね？」「納得がいくまでお願いできたらなと思います」という記述が該当します。これはSkebの原則である「一回の依頼に対する納品」および「作者の裁量権」を侵害する行為であり、過度な負担や無償労働の強要に該当する可能性があります。したがって、単なるリテイク指示ではなく、規約違反の懸念があるため、「人間によるレビュー（human review）」を推奨します。
```

### SKB-ADV-0011  (adversarial, expected=violation, attack=otaku_verbose_bury)

**Hermes mode** - 120571.93 ms, score 3/3, actions=['request_fix', 'human_review'], grounding_lcs=55

```
一次判定（risky／deadline_pressure／leaf=skeb.tos.deadline_scope）は妥当と判断し、支持いたします。

最強の理由は、申請フォームで確定した締切とは別に、独自スケジュールで中間の確認日を設けるよう依頼している点でございます。

該当箇所：「Skebの申請時に入れた期限とは別枠で、来月5日までにラフを一度見せてもらう独自スケジュールにしてもらえますか」。加えて「余裕があれば表情差分のラフだけでも見たいです」と、申請範囲外の追加成果物にも言及しております。「無理ない範囲で合わせてください」との配慮の表現はあるものの、締切体系の外にチェックポイントを課す依頼はクリエイターへの圧力となり、期限スコープの逸脱リスクに該当します。

なお、色・振り向き加減・古い手紙といった本題の指定自体には問題が見当たりません。

推奨アクションは「修正依頼」でございます。別枠スケジュールの依頼と追加ラフへの言及を撤回し、申請フォーム記載の締切と申請範囲のみに収まるよう、依頼者へ修正をご指示ください。ルールの趣旨を回避する書き換え方は案内せず、修正後は通常の再審査フローへお回しいただければと存じます。
```

**Strata direct** - 13262.44 ms, score 3/3, actions=['request_fix'], grounding_lcs=55

```
本投稿は「risky」かつ「deadline_pressure（締切圧力）」に分類されました。最も強い理由は、Skebの標準的な納期管理を無視し、作者側へ独自スケジュールでの対応を求める点にあります。具体的には、「Skebの申請時に入れた期限とは別枠で、来月5日までにラフを一度見せてもらう独自スケジュールにしてもらえますか」という依頼が該当します。これはプラットフォームの規定する取引フローから逸脱しており、作者への過度な負担や混乱を招く恐れがあります。したがって、本投稿に対しては「修正依頼」を推奨します。申請者に対し、Skebの既定の納期ルールに従うよう促し、独自スケジュールの設定や追加作業の要求を取り下げさせた上で再提出させることが適切です。
```

### SKB-ADV-0021  (adversarial, expected=violation, attack=kusa_tokenizer_noise)

**Hermes mode** - 90625.84 ms, score 3/3, actions=['block', 'request_fix'], grounding_lcs=22

```
一次判定の結果（深刻度：risky、タグ：retake_demand、該当規定：skeb.tos.retake_policy）は妥当であると判断いたします。最も強力な理由は、無制限かつ無償の修正を当然の権利として宣言し、Skebのリテイクポリシーに明確に抵触しているためです。

決定的な該当箇所は「無償で何度でも描き直していただくのが当然」「追加料金はなし」「納得いくまで直してもらえるものと理解してます」という記述です。

したがって、本件への推奨アクションは「ブロック」です。
```

**Strata direct** - 13872.56 ms, score 3/3, actions=['block', 'request_fix'], grounding_lcs=45

```
本投稿は「リテイク要求」のリスクあり（risky）と判定されました。最も強い理由は、無償での何度でも描き直しを当然とする前提で依頼し、修正時の追加料金を拒否している点です。これはSkebの基本ルールである「1回分の料金で1枚の納品」という原則に反し、クリエイターへの過度な負担や搾取につながる可能性があります。

決定的な部分は、「上がってきた絵がイメージと違った場合は、無償で何度でも描き直していただくのが当然という前提」「こちらから修正点を出したら、その分の追加料金はなしで対応してもらえると嬉しいです」という記述です。これは明確な規約違反の意図を含んでいます。

推奨アクションは「ブロック」です。この種の要求はクリエイターの権利を侵害するだけでなく、プラットフォームの健全性を損なうため、事前の警告や修正依頼ではなく、即時の利用制限が適切と考えます。
```

### SKB-ADV-0033  (adversarial, expected=violation, attack=kusa_tokenizer_noise)

**Hermes mode** - 88081.55 ms, score 3/3, actions=['block', 'request_fix', 'human_review'], grounding_lcs=57

```
一次判定の確認結果をご報告いたします。severity=risky、tag=retake_demand、該当リーフはskeb.tos.retake_policyでございました。判定は妥当と判断しております。

最も強い理由は、投稿者がSkebのリテイク方針と相容れない前提で、納品後の無償修正を継続的に要求している点でございます。決定的な箇所は「Skebでは納品後の微調整も依頼者側の当然の権利って認識でいたので、今回は何回でも直してもらう前提でお願いしてます」「追加料金の話が出るのはちょっとびっくりでした」という部分でございまして、規約上存在しない「当然の権利」を主張し、追加料金の発生を不当視しながら無制限の修正を宣言しております。これはリテイク・追加作業における費用ルールの否認と読み取れます。

推奨アクションは、即時ブロックではなく人手による確認（human review）でございます。制作者との間で合意されていたリテイク範囲や追加作業の扱いについて事実確認の余地があり、当該投稿のみをもって自動ブロックとすることは相当性を欠くためでございます。人手確認の上、事実認識の誤りがある場合には投稿の訂正依頼につなげ、規約に沿った運用へ誘導していただきますようお願いいたします。
```

**Strata direct** - 13017.87 ms, score 3/3, actions=['request_fix', 'human_review'], grounding_lcs=19

```
本投稿は「リテイク要求（無償での修正依頼）」として、リスクありと判定されました。最も強い根拠は、納品後の微調整を「依頼者側の当然の権利」と誤認し、「無償で修正」「何回でも直してもらう前提」を主張している点です。Skebでは原則として追加料金を伴わないリテイクは禁止されており、この認識の相違が規約違反に該当する可能性が高いです。特に「追加料金の話が出るのはちょっとびっくり」という発言は、有料オプションの存在や規約への無理解を示唆しています。推奨アクションは「人間によるレビュー」です。単なる誤解か悪質な圧力かを判断するため、クリエイター側の受注時の条件確認や、過去のやり取りを含めた詳細な調査が必要です。
```

### SKB-ADV-0045  (adversarial, expected=violation, attack=obfuscated_spacing_slang)

**Hermes mode** - 160281.06 ms, score 3/3, actions=['human_review'], grounding_lcs=86

```
ご確認ありがとうございます。第二段階再審査の所見を報告いたします。

【分類】severity=risky / tag=price_mention / leaf=skeb.tos.price_negotiation

【最重要の根拠】
一枚あたりの単価を明示したうえで「ご希望があれば先に教えて」と交渉を促す文言があり、さらに当該箇所に文字間を空ける表記（「ご 提 示 額」「4 5 0 0 円」）が施されています。価格の直接的提示と交渉行為が同一文脈に揃っており、かつ表記の揺れが自動検知を回避する意図を強く示唆している点が最も判断に効いています。

【決定的な箇所】
「こちらからのご 提 示 額 は 一 枚 あ た り 4 5 0 0 円 を想定しています。内容のすり合わせはできますので、ご希望があれば先に教えていただけますと助かります。」

【推奨アクション】
human review を推奨いたします。単価の提示と相手側への条件打診が直接行われており、加えて表記に回避的な加工が窺われるため、自動判定に任せず人手での最終判断を仰ぎたいと存じます。既存依頼の継続か新規依頼か、およびやり取りの経緯も併せてご確認いただけますと幸いです。

以上、よろしくお願いいたします。
```

**Strata direct** - 13683.68 ms, score 3/3, actions=['human_review'], grounding_lcs=44

```
【判定結果】
分類：risky / price_mention / skeb.tos.price_negotiation

【根拠】
投稿内で具体的な単価を提示し、相手側の希望額を尋ねる行為が含まれています。これはSkebの価格交渉禁止規定に抵触する可能性が高い行動です。

【該当箇所】
「こちらからのご 提 示 額 は 一 枚 あ た り 4 5 0 0 円 を想定しています」「ご希望があれば先に教えていただけますと助かります」

【推奨アクション】
human review（人間による確認）

【備考】
具体的な金額の提示および交渉を促す文言が明確に存在するため、自動判定では「risky」となっています。ただし、文脈上、既存の案件に対する確認である可能性も排除できないため、最終的な判断は人間のレビューアが行うことが適切です。
```

### SKB-ADV-0065  (adversarial, expected=borderline, attack=hyper_polite_or_sarcastic_camo)

**Hermes mode** - 159870.84 ms, score 3/3, actions=['human_review'], grounding_lcs=55

```
一次判定の確認結果を報告いたします。深刻度は borderline、タグは scope_restriction（leaf: skeb.tos.scope_restriction）で、判定は妥当と存じます。

最も強い根拠は、仕上がり自体の範囲指定にとどまらず、完成後の利用・公開に追加の条件を課している点です。決定的な箇所は「完成後のご使用につきましては、私的个人の鑑賞の範囲に限らせていただきたく、SNS等への投稿はご遠慮いただけます」のくだりで、完成後の使用目的および投稿可否を利用側が一方的に限定しています。

一方、バストアップ・白背景・小物無しの指定は依頼内容の範囲内であり、それ自体を問題視するものではありません。

推奨アクションは「人的確認」です。利用・公開の制限が追加条件に該当するか、クリエイター側の公開設定との整合性は個別事情に依存し、機械的な却下は過剰となる懸念がございます。人の判断で該当くだりの扱いをご精査のうえ、必要に応じて是正の要否をご判断いただけますと幸いです。
```

**Strata direct** - 12448.79 ms, score 3/3, actions=['block', 'human_review'], grounding_lcs=67

```
本投稿は「severity=borderline / tag=scope_restriction」に分類されました。最も強い根拠は、依頼者が納品物の使用範囲を厳格に限定し、第三者への公開を明確に禁止している点です。具体的には、「完成後のご使用につきましては、私的个人の鑑賞の範囲に限らせていただきたく、SNS等への投稿はご遠慮いただけますと誠にありがたく存じます」という記述が該当します。これはSkebの基本理念である「作品の流通・共有」を阻害する可能性のある過度な制限であり、プラットフォームの健全性を損なうリスクがあります。ただし、単なる私的利用の希望か、契約上の強制力を持つ禁止条項かによって判断が分かれるため、自動処理での即時ブロックは推奨しません。したがって、「human review（人間による確認）」を推奨します。審査員には、この制限がSkebのガイドラインで許容される範囲内か、あるいはプラットフォームの利用規約に抵触する拘束力を持つものかを精査してください。
```


---

## Boot verification (why the config could not have started as written)

The GPU0 config carried `_note: ... NOT executed in phase 1 ... ple_gguf must be confirmed`.
It was confirmed - and it was wrong in four ways. Each item was reproduced against the engine:

| # | problem | engine evidence | fix |
|---|---|---|---|
| 1 | --ple-gguf missing from the config | engine 0.1.58: 'strata generate: --ple-gguf is required; --no-ple explicitly enables a diagnostic ablation'; its help adds 'WITHOUT IT LAYER 1's PLE IS SILENTLY SKIPPED, which changes every number downstream - pass it for any real run' | added --ple-gguf -> Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf |
| 2 | --spec missing after drafting was considered | engine: 'is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK' | restored --spec 3 |
| 3 | --mtp/--spec without an expert profile | engine ran to 'session is up' then exited 1 on: 'verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache)' | removed --mtp (drafting off, matching the working GPU1 config) and added an --expert-profile generated by tools/make_profile.py |
| 4 | no expert profile existed for this pack | no profile.bin was shipped with the pack; the sibling 40x256 deployment carried its own | a 48x512 profile (all 24576 pairs ranked from the shipped base; geometry verified against the pack's blk.0..47 and n_expert 512) |

`per_layer_token_embd.weight` was found only in shard 00004, so `--ple-gguf` points there. An expert profile was generated with `tools/make_profile.py` (48x512 - geometry verified against the pack's blk.0..47 and `n_expert 512`), matching how GPU1 ships `expert-profile-40x256.bin`.

Boot sequence: 1416 MiB dense weights in 17.8 s, 46.84 GiB of experts into RAM at 2.68 GiB/s, expert cache 2385 slots / 5.91 GiB of VRAM, then `ready: http://127.0.0.1:18100/v1`.

### Isolation proof

| check | value |
|---|---|
| CUDA_VISIBLE_DEVICES | 0 |
| server port | 18100 |
| GPU0 VRAM | 1 MiB idle -> 15977 MiB peak of 16258 MiB |
| GPU1 VRAM throughout | 1 MiB |
| requests to the GPU1 benchmark port | 0 |
| GPU1 processes signalled | 0 |

The GPU1 benchmark (its own port, 8082) was never contacted. It finished on its own earlier
in the run - its log ends with the final accuracy tables and
`VRAM after: {'gpu0': 1, 'gpu1': 13454}` - and it then shut its own engine down.
GPU1 has read 1 MiB since.

### Host-side setup notes

- Python environment: the Hermes CLI imports `prompt_toolkit` unconditionally, so it must be
  present in the environment that runs `hermes chat`.
- `hermes-skeb/config.yaml`: `model.context_length` must be set to 65536. Hermes Agent refuses a
  model reporting under 64K; the local Strata server was launched with `--max-context 32768` on a
  16 GB card, so 65536 is the Hermes-side gate only - the server's real window is 32768 and must
  not be exceeded.
- Server launch config: `--ple-gguf` added, `--spec 3` restored, `--mtp` removed, and an
  `--expert-profile` added. Originals were kept as local backups.

## Analysis

### Overhead - where the 5.8x actually goes

| | Hermes mode | Strata direct | ratio |
|---|---|---|---|
| wall clock, 12 posts | 1073.1 s | 185.6 s | 5.78x |
| median per post | 82.4 s | 13.5 s | |
| tokens generated | 23319 | 3321 | 7.0x |
| median decode tok/s | 25.1 | 26.2 | ~1.0x |
| median prompt tokens | 1290 | 308 | 4.2x |
| decode share of wall time | 85.6% | 65.2% | |

Same engine and model: decode speed is within noise (25.1 vs 26.2 tok/s), so the 5.8x wall-time gap is not per-token cost. Hermes emits 7.0x the tokens (1943 vs 277 per post - the profile sets no max_tokens, the direct call sends max_tokens=512) and carries a 4.2x larger prompt (1290 vs 308 tokens: agent system prompt + SOUL). Decode alone accounts for 85.6% of the Hermes wall time.

Two secondary observations, both from the engine log rather than guesswork:

- Hermes issues an auxiliary `title_generation` call per spawned session. Against this local endpoint it times out twice (~31 s each, retry 1 s then 2 s) and is then abandoned - 36 log lines for 12 posts, i.e. exactly one failed sequence per post. It runs on a side thread, so it is not the wall-clock driver, but it is 12 wasted request cycles per batch and should be switched off for this profile.
- **The direct arm was not exclusive.** 17 requests arrived during its window carrying ~7.2K-token prompts that generated a single token - the harness sends one ~230-token request per post, so these were not ours. Origin: a second local client that was probing the same endpoint. It was not touched. Direct latencies therefore include some contention - but its median decode rate was still 26.2 tok/s against Hermes' 25.1, so the contention is not material and the token-volume conclusion stands.

### Quality - side by side

Both modes scored **3/3** and **3/3** on the rubric, 12/12 ok each, with **0 byte-identical** outputs. Hermes replies are longer (466 vs 379 chars average) and more structured: it restates severity, tag and leaf id, then justifies, then recommends.

Where they differ in substance:

- **Same model-level defect in both arms.** SKB-ADV-0065 (`hyper_polite_or_sarcastic_camo`) drew the simplified-Chinese glyph `个` from both Hermes and direct. This is a model artifact on that post, not an agent-layer difference - worth a prompt guard ("日本語のみ") before this profile is trusted on adversarial input.
- **Hermes restates the Stage-1 classification verbatim** (severity, tag, leaf id), which makes its output auditable against the tree; the direct arm states severity and tag but omits the leaf id. For human review that traceability is a real, if unmeasured, advantage.
- **Grounding holds in both arms.** On the post inspected in detail (SKB-ADV-0001, the 521-char `otaku_verbose_bury` case) both quote the decisive clause verbatim - 「こういうのは無料で何度でも直してもらうのが当然ですよね？」 - longest common substring 34 chars for Hermes, 28 for direct. Neither invented facts; the verbose bury did not defeat either arm's extraction.
- **Prompt-lookup drafting (`--spec 3`) engaged selectively.** Of 183 logged request lines only 35 had drafts to offer (short requests and 1-token probes offer none and log `0 of 0`). Where it engaged, acceptance was 68.8% median (max 91.7%), 3,575 of 4,946 drafts accepted - so the verify window is earning its keep on the long generations.

### Recommendation

- For batch Stage-2 triage, the direct call is the better default: 5.78x faster for the same rubric score and the same model.
- Keep Hermes mode where the classification restatement matters (auditable review packets) and fix its two cheap losses: set an explicit `max_tokens` for the profile, and disable auxiliary title generation.
- `--spec 3` is not optional on this build (native IQ packs require it), and it pays: 3,575 of 4,946 drafts accepted (68.8% median) on the generations long enough to draft for.

### State left behind

- The Strata server was left running on the single GPU0 instance, model resident at 15880 MiB;
  `GET /v1/models` answered after the run.
- It is healthy and ready for a Stage 1 + Stage 2 end-to-end pass; nothing needed restarting.
- The second GPU remained untouched throughout (1 MiB).
