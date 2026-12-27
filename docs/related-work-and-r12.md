# 関連研究とR12への引き継ぎ

## 関連する研究・実装

以下は関連する考え方を確認するためのリンクであり、本実験と同条件の優劣比較ではない。タイトル・概要は2026-12-27時点の提供元ページで確認したもの。

- [Loyal Puli 1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) — R4が参照した公開形式。三値化・局所倍率補正・回転。R4では局所gainを独自方式に取り込んだ。
- [Optimizing LLM Personas for the Two-Agent Divergent Association Task](https://arxiv.org/html/2612.11008v1) — Hiroya Makino, Hiroyuki Sakai (Toyota Central R&D Labs.); 二者のペルソナ組み合わせと発想課題を最適化する研究。R12での対話実験の参考。圧縮差がペルソナに相当するかは別途検証する。
- [Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning](https://arxiv.org/abs/2612.41432) — 反復ブロックにアルゴリズムを重みとして記述する研究。既存モデルの圧縮・蒸留とは異なる設定だが、重みの役割と反復計算という観点で関連する。
- [Neural Network of Transformers](https://www.alphaxiv.org/abs/2612.nnt) — Transformerセル間で内部状態を交換するアーキテクチャ。独立状態と共有計算の構成を考える参考。
- [LastKV: Last Layer KV Cache is All You Need](https://zefancai.com/LastKV.github.io/) — 最終層の履歴を層間共有するKV設計。重みの静的圧縮とは異なる、動的な記憶領域の削減研究。
- [weightsmith](https://github.com/matt-quant-heads-io/weightsmith) — 重み操作分野の実装候補。関連性の精査はR12で行う。
- [moe-expert-forecast](https://github.com/grdi1/moe-expert-forecast) — MoEのexpert先読みとキャッシュ評価を扱う実装。R13候補でありR1–R11の評価対象外。

## R12：圧縮個体差と協調（未実施）

目的は、一つの原モデルから異なる圧縮・補正を施した個体が、単独モデルでは得られない補完性を持つかを検証すること。R10.6で分野別の増減に差が見られたが、これだけで専門性は立証されない。

1. 原モデルと複数の圧縮個体を固定し、同一プロンプト・seed・出力予算で単独性能を測る。各個体のcapacityと実行時メモリを記録。
2. 元モデル＋圧縮個体、圧縮個体同士、同一モデル同士の対話を比較。単独反復・同じtoken/計算予算の対照を設ける。統合役の順序とモデルを反転して役割依存性を切り分ける。
3. 共通課題に対する誤答相関・得意不得意、正答の相補性、統合成功率を評価する。PPLに加え課題正答、制約遵守、停止成功、応答時間、生成総量を測る。可能な範囲で評価問題は校正から独立させる。
4. 圧縮後の個体別補正が小さな差分として切り替えられるかを別に検討。共有ベースの一度の格納と差分の実バイト・切替コストを明示。
5. 小型クラスターとしての統合モデル（作業名 MoCRE / Myrmex）を試作するなら、外部の会話オーケストレーション、共有ベース＋交換可能な補正、単一モデル内部のexpert routingを区別する。既存denseをMoEへ変換したという主張には、内部の選択機構と計算経路を備えた成果物・評価が必要。

R12の以前の詳細な依頼（5個体比較、会話ごとの差分切替、統合試作）とR13は、R11終了時点では保留。ここでは構想と判定条件のみを記録する。

## 公開に向けて

R1–R11の資料と実測比較を公開用に整理した後、R12の実験結果を別文書に追記する。GitHubは資料・再現用コード、Hugging Faceはライセンスとモデル形式を確定してから実モデルを載せる。圧縮・復元の方式を公開しても、元のモデルの配布条件、評価原文の権利、システム固有情報の扱いは別に確認する。
