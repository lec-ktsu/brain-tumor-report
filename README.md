# 脳腫瘍 MRI のセグメンテーションから日本語の所見文まで (知識蒸留つき)

脳腫瘍の MRI から腫瘍の領域を抽出し、その結果から日本語の画像所見を作る一連のシステムのコードです。公開データセット (MSD Task01 BrainTumour) と GPU 1 枚 (RTX 5090) で実装しました。知識蒸留を 2 か所で使っています。

1. **セグメンテーション**: 3D の nnU-Net (約 3,100 万パラメータ) を教師にし、チャネル数を 1/4 にした生徒 (約 195 万パラメータ) に蒸留します (Hinton 型、CWD、FitNets)。
2. **所見文の生成**: DeepSeek API を教師にし、ローカルで動く小さな LLM (TinySwallow-1.5B、Sarashina2.2-3B) に LoRA で系列レベルの蒸留をします。

数値と判定はすべてマスクからの計測で決め、言語モデルは文章にするだけにしています。生成した文は規則で計測値と照合します。

手法の解説と結果は Qiita の連載にまとめています。

1. [全体像と結果のまとめ](https://qiita.com/marecho/items/64e95c9d1c52a13ef5f6)
2. [BraTS と MSD Task01：データ、評価指標、重複症例の発見](https://qiita.com/marecho/items/b087cc517da736ac9a75)
3. [教師モデル nnU-Net の学習と評価](https://qiita.com/marecho/items/9cfb23ed927e4343fc5b)
4. [BraTS の優勝手法を調べて、効いた工夫を試す](https://qiita.com/marecho/items/4863bc4aba08cdf3423d)
    - [番外編：GAN で合成腫瘍を作る (GliGAN)](https://qiita.com/marecho/items/d69e8aa59dd0882d6c5a)
    - [番外編 2：セグメンテーションのネットワークで画像を生成する (Swin UNETR と GliGAN)](https://qiita.com/marecho/items/10c7e4fc1904a540d453)
5. [3D セグメンテーションの知識蒸留：KD・CWD・FitNets の比較](https://qiita.com/marecho/items/2d5cb3a8c8a4b12547fa)
6. [CWD はなぜ発散したか：正規化の前の重みが育ち、fp16 があふれる](https://qiita.com/marecho/items/acf6ea0ae3b30058b78d)
7. [予測マスクから構造化所見へ：体積、脳葉、正中偏位](https://qiita.com/marecho/items/84e788201c9f14089d84)
8. [所見文を書く小さな LLM を DeepSeek から蒸留する](https://qiita.com/marecho/items/1de0c148890550d1e60f)
9. [画像から所見文までの通しの評価と、このシステムの限界](https://qiita.com/marecho/items/ccd50183eb4a40269563)

> **注意**: このコードは研究・学習のためのもので、診断に使うことはできません。所見文は AI が生成したもので、誤りや欠落を含みえます。

## フォルダの構成

```
src/
├── nnunet_kd/nnUNetTrainerKD.py   # nnU-Net の学習クラスの拡張 (教師の学習、生徒の 4 通りの蒸留、CWD の診断用)
├── findings/                      # マスク → 構造化所見 → 事実の一覧 → 所見文 (教師 API、生徒 LLM)
│   ├── orientation_qc.py          # 全症例の画像の向きの一貫性の確認
│   ├── measure.py, measure_all.py # 体積、径、左右、正中線、多発、リング状の造影
│   ├── lobes.py, add_lobes.py     # SRI24 アトラス (LPBA40) による脳葉の判定
│   ├── report_facts.py            # 事実の一覧と、所見文の規則による検査
│   ├── build_facts.py             # 学習用・検証用の事実の一覧
│   ├── teacher_deepseek.py        # 教師 (DeepSeek API) による所見文の生成
│   ├── student_llm.py             # 生徒 LLM の LoRA による蒸留と評価
│   └── compare_findings.py, analyze_reports.py, stress_facts.py
└── eval/                          # Dice・HD95、後処理のしきい値、重複症例の検出、計算コスト、通しの評価、CWD の発散の診断
scripts/                           # 実行の手順 (番号順)
report_src/<章>/make_results.py    # 結果のファイルから、記事の数値と図を作る
report_src/04_seg_distillation/teacher_error.py  # 蒸留した生徒が教師の誤りを受け継いだかの分析 (症例ごとの Dice)
```

データと結果はリポジトリの外 (`D:\data`) に置く前提で、パスはコードに直接書いています。別の場所に置く場合は書き換えてください。

| 場所 | 内容 |
|---|---|
| `D:\data\msd\Task01_BrainTumour\` | MSD Task01 の元データ (7.6 GB) |
| `D:\data\nnunet\{raw,preprocessed,results}\` | nnU-Net 形式のデータ、前処理済みのデータ、教師の学習結果 |
| `D:\data\nnunet\results_student_<方式>\` | 生徒の学習結果 |
| `D:\data\atlas\sri24\` | SRI24 アトラス |
| `D:\data\hf\` | 生徒 LLM の重み |
| `D:\data\brain_tumor_report\` | 構造化所見、事実の一覧、所見文、評価の結果 |

## データとモデルの入手

このリポジトリにはデータもモデルの重みも含まれていません。各自で入手してください。

- **MSD Task01 BrainTumour**: http://medicaldecathlon.com/ (CC BY-SA 4.0)
- **SRI24 アトラス** (`sri24_labels_nifti.zip`): https://www.nitrc.org/projects/sri24/ (CC BY-SA 3.0)
- **生徒 LLM**: Hugging Face の `SakanaAI/TinySwallow-1.5B-Instruct`、`sbintuitions/sarashina2.2-3b-instruct-v0.1`
- **DeepSeek API のキー**: リポジトリの直下に `.env` を作り、`DEEPSEEK_API_KEY=...` と書きます (`.env` は Git の管理対象外)

## 実行の手順

Windows の Git Bash で動かしました。スクリプトは conda の環境 `medimg` (既定は `$HOME/.conda/envs/medimg`、環境変数 `MEDIMG_ENV` で変えられます) を使います。

```bash
# 0. 環境
pip install nnunetv2==2.8.1 nibabel transformers peft accelerate sentencepiece
cp src/nnunet_kd/nnUNetTrainerKD.py <site-packages>/nnunetv2/training/nnUNetTrainer/variants/kd/

# 1. データの変換と前処理 (ラベルを領域 WT/TC/ET に書き換える)        … 約 6 分
scripts/01_prepare_nnunet.sh
# 2. 速度の測定 (5 エポック)                                         … 約 4 分
scripts/02_benchmark_nnunet.sh
# 3. 生徒の設定ファイル (チャネル数 1/4) を作る
python scripts/03_make_student_plans.py
# 4. 教師の学習 (分割 0、1000 エポック)                              … 約 9 時間
scripts/04_train_teacher.sh
# 5. 生徒の学習 (none / kd / cwd / kd_fitnet)                        … 1 方式あたり約 4.5 時間
scripts/05_train_student.sh kd

# 6. 構造化所見 (正解ラベルから) と事実の一覧
python src/findings/orientation_qc.py  D:/data/nnunet/raw/Dataset001_BrainTumour  D:/data/brain_tumor_report/orientation_qc.json
python src/findings/measure_all.py     <labelsTr> <imagesTr> D:/data/brain_tumor_report/findings_gt.jsonl
python src/findings/add_lobes.py       D:/data/brain_tumor_report/findings_gt.jsonl <labelsTr> D:/data/atlas/sri24/labels/sri24/lpba40.nii <出力>
python src/findings/build_facts.py     <構造化所見> <splits_final.json> D:/data/brain_tumor_report/facts 3

# 7. 教師の所見文 (DeepSeek API)                                      … 約 4 分、0.4 ドル程度
python src/findings/teacher_deepseek.py D:/data/brain_tumor_report/facts/facts_train.jsonl D:/data/brain_tumor_report/teacher_train.jsonl
# 8. 生徒 LLM の蒸留と評価                                           … 1 モデルあたり数十分
scripts/06_student_llm.sh
```

DeepSeek API に送るのは、公開データから計算した数値の一覧 (体積、部位など) だけで、画像は送りません。

## ライセンス

コードは MIT License です。データ、アトラス、モデルの重みには、それぞれの配布元のライセンスが適用されます。
