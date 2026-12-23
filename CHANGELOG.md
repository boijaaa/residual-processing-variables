# CHANGELOG

## [0.2.2] — 2026-12-23 (JST)

- 0.2.1 で入った誤りの修正。簡易バックエンドで、「からだが弱い」「はだが荒れる」の「だが」を逆接と数えていた。

## [0.2.1] — 2026-12-23 (JST)

不具合の修正。9変数の計算式と processing_priority の重みは変更していない。語彙の検出が変わるため、C・P・L・K・R・T と processing_priority の数値は 0.2.0 と異なる場合がある。

### 語彙の検出

- 簡易バックエンドで「AIはできない」「規則のみを」のように助詞が付いたひらがなの観測マーカーを見落としていた。
- 「には」「では」「とは」を内容語として数えていた。
- 「取り組みを」「学びの」のように、送り仮名で終わる参照語彙の直後に助詞があると、参照欠落で不在と判定していた(簡易バックエンド)。
- 「らーめん」のような、ひらがな語中の長音符で語が分断されていた(簡易バックエンド)。
- don't と don’t、open-weight と改行なしハイフン(U+2011)等の表記違いを別の語とみなし、R の欠落に数えていた。

### 分析結果

- 射影が6件以上のとき、L の証拠から射影間のばらつきの行が消えていた。
- reference_aliases に「AI」と「ai」のような同一語のキーがあると、先の別名が失われていた。
- 文字列でない source_text を ValueError にする。

### CLI

- BOM 付き UTF-8 の入力を読めるようにした。
- 入力JSONのキー重複をエラーにする(以前は先のセクションが黙って消えていた)。
- 書き込めない出力先、形式の誤った reference_aliases と projections を、トレースバックではなくエラー文で報告する。
- 日本語を表示できない文字コードの標準出力では、エスケープしたJSONを出力する。

### 検証

- tests/test_regressions.py を追加。CI は Python 3.10・3.13 と、Sudachi を導入した環境でも実行する。

## [0.2.0] — 2026-12-04 (JST)

### 更新情報

- 更新日: 2026年12月4日
- 対象: residual-processing-variables / main
- 旧版: 0.1.0
- 新版: 0.2.0
- 実装コミット: [7241c4d](https://github.com/boijaaa/residual-processing-variables/commit/7241c4d420049e6ac38b25eac648a6d3ada28779)
- 更新前コミット: d49c2347c7331f476a55c4fd3f242b859a93a821

### 変更目的

日本語トークンの破壊、英語の部分一致による誤検出、機能語の混入を改善する。既存の9変数では観測できない原文未記述の語彙を参照集合に基づいて別途検出し、単一長文のセクション分析にも対応する。

### ファイル別変更箇所

| ファイル | 種別 | 追加行 | 削除行 | 内容 |
|---|---|---:|---:|---|
| src/residual_processing_variables/text.py | 修正 | 112 | 30 | 助詞の無差別分割を廃止。日本語保護語彙、文字種分割、Sudachi対応、内容語抽出、Unicode・空白正規化を追加。 |
| src/residual_processing_variables/analyzer.py | 修正 | 76 | 61 | 共通マッチャー利用、R・K・Tの内容語集合、TF-IDF入力正規化、参照依存の欠落、セクション分析、証拠順序の安定化。 |
| src/residual_processing_variables/cli.py | 修正 | 16 | 6 | sections / projections の入力切替、expected_terms、reference_aliases、reference_id、日本語バックエンド指定。 |
| src/residual_processing_variables/lexicons.py | 新規 | 56 | 0 | 観測語彙辞書の分離、明示的な活用形・別名辞書。 |
| src/residual_processing_variables/matching.py | 新規 | 38 | 0 | 単語・トークン列単位の照合と別名の集約。 |
| src/residual_processing_variables/reference.py | 新規 | 40 | 0 | 参照語彙の欠落率、原文・投影双方の不在、投影別の検出結果。 |
| src/residual_processing_variables/__init__.py | 修正 | 1 | 1 | バージョンを0.2.0へ更新。 |
| tests/test_revision.py | 新規 | 98 | 0 | 語彙処理・参照欠落・セクション分析等の回帰テスト。 |
| pyproject.toml | 修正 | 2 | 1 | パッケージバージョン更新、japanese 任意依存関係を追加。 |

計9ファイル。追加439行、削除99行（実装コミットのGitHub差分に基づく。本履歴ファイルは含まない）。

### 修正前後の観測仕様

- 日本語: 「できない」「しかし」「たとえば」等の保護。1文字の重要語彙も保持する。簡易バックエンドは同一文字種の連続語を完全には分割できない。
- 英語: norm / normal、graph / paragraph、order / border、but / attribute のような部分一致を回避する。必要な派生語は明示的な別名として扱う。
- ストップワード: R・K・T の語彙集合から機能語を除く一方、制約・対比等の観測マーカーは保持する。
- TF-IDF: NFC、全角・半角の限定的な正規化、空白統一、casefold を適用する。全文への無条件なNFKCは避ける。
- Reference omission: expected_terms を与えた場合のみ参照に対する語彙不在を評価し、metadata.reference_omission に記録する。参照未指定時の score は null。既存Rおよび processing_priority に混合しない。
- Section analysis: analyze_sections() を追加し、metadata.analysis_mode で section と projection を区別する。セクションを独立生成された投影と同一視しない。

### 維持した仕様

既存の9変数 D, G, R, S, C, P, L, K, T の計算枠組みと processing_priority の重みは維持する。観測処理変更により旧版と新版の数値は変わり得る。旧版との比較ではバージョン、バックエンド、参照集合を記録する。README、既存モデル、既存テスト、CI設定は実装コミットでは変更していない。

### 検証状況（2026-12-04）

- 修正版パッチ対象の8ファイルはGitHub上のblob SHAと一致。
- GitHub Actions: Tests / run #2 — success。 [実行結果](https://github.com/boijaaa/residual-processing-variables/actions/runs/47316862871)
- Sudachiバックエンドの動作検証は未完了。任意依存関係は `pip install -e ".[test,japanese]"` で導入可能。
- 参照集合に依存する語彙不在は、意味上の不在や意図的な排除を証明しない。
- ConstraintComparison（制約量・主体・例外の自動比較）は今回の実装範囲外。
- エッセイ本文、実験結果ファイルは今回の実装コミットに含めていない。

### 再検証コマンド

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

日本語形態素解析も検証する場合:

```sh
python -m pip install -e ".[test,japanese]"
python -m pytest -q
```
