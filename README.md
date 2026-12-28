# Myrmex v0.1 · Research preview

[Hugging Face](https://huggingface.co/fffsum/Myrmex-v0.1) · [Apache 2.0](LICENSE) · [Attribution](NOTICE) · [Citation](CITATION.cff)

Qwen3.5-2B-Base のテキスト重みを INT3/INT4 に圧縮し、汎用補正の上に一般・小説・対話・コードの専門補正を手動で切り替える研究用モデルです。

## Myrmex v0.1 の検証状況

研究・開発 Makoto Seno

以下は実験担当からの報告値。R11までの集計と検証範囲が異なる。重みは Hugging Face で配布し、このリポジトリには復元 CLI と直接推論の検証コードを収録する。R19の圧縮コアは汎用補正と4種の専門補正を含めて835,806,829 B。下記の常駐重みはR20で別途計測した。

- R12–R15では個体ごとに正解する位置が異なった。単一推論の自動選択で最良の固定個体を上回る効果は確認できなかった。
- R16での専門補正単独の評価を経て、R17–R18では汎用補正を残して専門補正を補間した。未知文書で次トークン正答率が0.281ポイント改善した一方、768件の生成評価では制約遵守と分野別品質の改善を確定できなかった。人手評価は未実施。
- R19–R20では手動選択式の4種の専門補正とINT3/INT4直接推論を試作した。常駐重みは826,489,536 B、復元版は3,763,655,360 B。総VRAMとは異なる。デコードはそれぞれ19.8、27.7 token/sで、直接推論の方が遅かった。

### 位置情報に関する訂正

R20.1の監査でR19の復元CLIにおけるRoPE初期化不良が判明した。R19の当該生成・評価とR20のattempt2旧基準値は使用しない。監査報告ではR20の最終比較とR19のGGUFは影響範囲外。R20.2で初期化を修正し、全バッファが元モデルと完全一致すること、補正を元に戻せること、切替時にKVキャッシュが無効化されることを確認した。

### R21 デコード測定

| 経路 | 常駐重み（B） | デコード（token/s） |
|---|---:|---:|
| 圧縮直接推論（CUDA Graph） | 826,489,536 | 76.6 |
| BF16復元 | 3,763,655,360 | 61.7 |

R21内での速度差は約24.1%。常駐重みの削減率は約78.0%。プロンプト処理を含む総所要時間やピークVRAMの改善率はこの表からはわからない。R20とR21は実行条件が異なるため、各試験内で比較する。

## Run the research preview

Download the [compressed model](https://huggingface.co/fffsum/Myrmex-v0.1/tree/main) into a separate folder named `model` under the GitHub checkout. Use Linux, CUDA-enabled PyTorch, NumPy and Transformers with Qwen3.5 support. R21 also uses Triton and nvidia-smi. Select a GPU with CUDA_VISIBLE_DEVICES if needed. The scripts use the first visible CUDA device.

```bash
(cd model && sha256sum -c checksums.sha256) || exit 1
export MYRMEX_PACKAGE="$PWD/model"
python myrmex_working_cli.py --cassette novel --prompt "昔々、" --max-new 32
python myrmex_working_cli.py --interactive
```

The [CLI](myrmex_working_cli.py) restores BF16 weights. In interactive mode use `/cassette dialogue 0.25`, `/cassette none` for general correction only, or `/quit`. Switching resets the KV cache. The four residuals use strengths 0.25 (general), 0.50 (novel), 0.25 (dialogue) and 0.25 (code).

For the separate [R21 benchmark](runtime/direct_inference_r21.py), run `python runtime/direct_inference_r21.py` with the same environment. It imports the [packed Triton kernels](runtime/direct_inference_r20.py), compares direct and restored paths and writes to a fresh `MYRMEX_RESULTS` directory (default `./myrmex-results`). Preflight requires 30 GB of free disk space. The 76.6 tokens/s figure applies to the original CUDA Graph decode benchmark. The Hugging Face CLI passed a clean-directory GPU smoke test for generation and cassette switching. The GitHub scripts passed compilation checks. The smoke test did not rerun this GitHub benchmark.

[CPU block codec](tools/block_codec.py) demonstrates signed INT3/INT4 compression and restoration with FP16 scales per 128 values. Run `python tools/block_codec.py` for round-trip tests. This reference encoder does not reproduce the original allocation, UV fitting or full checkpoint creation pipeline.

## English summary

Myrmex combines mixed-precision text weights from [Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) with a general correction and four manually selectable residuals. R20.2 corrected rotary initialization and verified buffer parity, reversible switching and KV cache invalidation. In R21, packed CUDA Graph decoding reached 76.6 tokens/s versus 61.7 for BF16 reconstruction. Resident weight storage fell by 78.0%. These are experiment-specific measurements. The 768-generation evaluation did not establish an improvement in generation quality. This repository hosts the research record and inference code. See Hugging Face for distribution details.


## R11までの到達点

対象は Qwen3.5-2B-Base のテキスト重み（BF16 3,763,655,360 B、1,881,827,680 パラメータ）。全INT4＋低ランク補正の980,415,859 B版は、元の重み容量から約73.95%削減し、同一評価位置のmain PPLが12.2989から14.7460、tail PPLが10.5371から12.4812になった（受領JSON・系列別集計・算術検算済み）。

R11で定めたmain PPLの悪化20%以内を満たしたが、生成終了率などには劣化が残る。R11の評価は圧縮パックからBF16へ復元したモデルで行われ、R11当時は直接推論・実メモリ節約・高速化を未検証。全体1.5–2 bpwでの実用品質維持も未達。

- [R1–R11 研究記録・実験結果・失敗と限界](docs/compression-r1-r11.md)
- [全テキスト重みの容量・評価表（CSV）](results/full-text-comparison.csv)
- [R11 分野別評価（CSV）](results/r11-by-domain.csv)
- [添付成果物の照合状況・再現性](docs/evidence.md)
- [関連研究とR12への引き継ぎ](docs/related-work-and-r12.md)
- [集計表の算術検算](tools/check_results.py)

