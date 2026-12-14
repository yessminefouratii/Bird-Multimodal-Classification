# Récapitulatif des métriques utilisées et de leurs sources

Les valeurs `non calculé / non sauvegardé` ne sont jamais remplacées par zéro.

| Slide | Modèle | Périmètre | Métrique | Valeur | Source |
|---|---|---|---|---|---|
| 5 | CUB-200-2011 | Dataset | Images brutes | 11788 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Images finales | 11787 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Descriptions | 117870 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Espèces | 200 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Classes Seen | 150 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Classes Unseen | 50 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Images Seen | 8854 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Images Unseen | 2933 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Train | 6197 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Validation | 1328 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Test interne | 1329 | data/reports/preprocessing_summary.json |
| 5 | CUB-200-2011 | Dataset | Zero-shot | 2933 | data/reports/preprocessing_summary.json |
| 12 | Image-only | Validation | Accuracy | 44.95 % | data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Validation | Precision macro | 48.46 % | data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Validation | Recall macro | 45.07 % | data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Validation | F1 macro | 44.41 % | data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Validation | Top-3 accuracy | 67.85 % | data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Validation | Top-5 accuracy | 75.60 % | data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Validation | Loss CE | 2.7442 | data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | Accuracy | 44.70 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | Precision macro | 48.94 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | Recall macro | 44.80 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | F1 macro | 44.40 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | Precision weighted | 48.89 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | Recall weighted | 44.70 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | F1 weighted | 44.34 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | Top-3 accuracy | 64.71 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | Top-5 accuracy | 72.69 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Test interne | Loss CE | 2.2180 | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Checkpoint | Best epoch | 14 | data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Checkpoint | Global epoch | 19 | data/reports/03_model_training/image_only/metrics.json |
| 12 | Image-only | Model | Paramètres | 1299382 | models/phase3/image_only/model_summary.txt |
| 14 | E1 | Validation | Accuracy | 67.39 % | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 14 | E1 | Validation | Precision macro | 68.53 % | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 14 | E1 | Validation | Recall macro | 67.46 % | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 14 | E1 | Validation | F1 macro | 66.83 % | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 14 | E1 | Validation | Precision weighted | non calculé / non sauvegardé | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 14 | E1 | Validation | Recall weighted | non calculé / non sauvegardé | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 14 | E1 | Validation | F1 weighted | 66.75 % | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 14 | E1 | Validation | Top-3 accuracy | 83.43 % | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 14 | E1 | Validation | Top-5 accuracy | 88.70 % | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 15 | E1 | Validation | Loss CE | non calculé / non sauvegardé | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 15 | E1 | Model | Paramètres | 2261100 | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 15 | E1 | Model | Paramètres entraînables | 2261100 | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv + model_summary.txt |
| 15 | E1 | Training | Temps d'entraînement (s) | 16.3829 | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 15 | E1 | Selection | Best C | 1.0000 | models/phase3/text_only/experiments/tfidf_linear_svm/metrics_val.json + experiments.csv |
| 15 | E1 | Test interne | Status | non calculé / non sauvegardé | data/reports/03_model_training/text_only/metrics.json |
| 14 | E2 | Validation | Accuracy | 69.58 % | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 14 | E2 | Validation | Precision macro | 70.99 % | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 14 | E2 | Validation | Recall macro | 69.67 % | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 14 | E2 | Validation | F1 macro | 69.41 % | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 14 | E2 | Validation | Precision weighted | non calculé / non sauvegardé | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 14 | E2 | Validation | Recall weighted | non calculé / non sauvegardé | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 14 | E2 | Validation | F1 weighted | 69.31 % | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 14 | E2 | Validation | Top-3 accuracy | 86.67 % | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 14 | E2 | Validation | Top-5 accuracy | 91.64 % | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 15 | E2 | Validation | Loss CE | 1.4735 | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 15 | E2 | Model | Paramètres | 3897494 | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 15 | E2 | Model | Paramètres entraînables | 3897494 | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv + model_summary.txt |
| 15 | E2 | Training | Temps d'entraînement (s) | 260.1315 | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 15 | E2 | Training | Best epoch | 14 | models/phase3/text_only/experiments/tfidf_mlp/metrics_val.json + experiments.csv |
| 15 | E2 | Test interne | Status | évalué une fois | data/reports/03_model_training/text_only/metrics.json |
| 14 | E3 | Validation | Accuracy | 32.91 % | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 14 | E3 | Validation | Precision macro | 31.59 % | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 14 | E3 | Validation | Recall macro | 32.87 % | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 14 | E3 | Validation | F1 macro | 29.45 % | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 14 | E3 | Validation | Precision weighted | non calculé / non sauvegardé | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 14 | E3 | Validation | Recall weighted | non calculé / non sauvegardé | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 14 | E3 | Validation | F1 weighted | 29.42 % | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 14 | E3 | Validation | Top-3 accuracy | 53.39 % | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 14 | E3 | Validation | Top-5 accuracy | 63.18 % | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 15 | E3 | Validation | Loss CE | 2.9395 | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 15 | E3 | Model | Paramètres | 51606 | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 15 | E3 | Model | Paramètres entraînables | 51606 | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv + model_summary.txt |
| 15 | E3 | Training | Temps d'entraînement (s) | 16.5223 | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 15 | E3 | Training | Best epoch | 29 | models/phase3/text_only/experiments/glove_mean_mlp/metrics_val.json + experiments.csv |
| 15 | E3 | Test interne | Status | non calculé / non sauvegardé | data/reports/03_model_training/text_only/metrics.json |
| 14 | E4 | Validation | Accuracy | 66.87 % | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 14 | E4 | Validation | Precision macro | 69.55 % | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 14 | E4 | Validation | Recall macro | 66.96 % | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 14 | E4 | Validation | F1 macro | 66.43 % | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 14 | E4 | Validation | Precision weighted | non calculé / non sauvegardé | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 14 | E4 | Validation | Recall weighted | non calculé / non sauvegardé | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 14 | E4 | Validation | F1 weighted | 66.32 % | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 14 | E4 | Validation | Top-3 accuracy | 84.04 % | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 14 | E4 | Validation | Top-5 accuracy | 90.44 % | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 15 | E4 | Validation | Loss CE | 1.4016 | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 15 | E4 | Model | Paramètres | 168867 | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 15 | E4 | Model | Paramètres entraînables | 81367 | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv + model_summary.txt |
| 15 | E4 | Training | Temps d'entraînement (s) | 293.0520 | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 15 | E4 | Training | Best epoch | 24 | models/phase3/text_only/experiments/glove_cnn_attention/metrics_val.json + experiments.csv |
| 15 | E4 | Test interne | Status | non calculé / non sauvegardé | data/reports/03_model_training/text_only/metrics.json |
| 19 | F1 tardive | Validation | Accuracy | 73.80 % | data/reports/04_multimodal/selection.json |
| 19 | F1 tardive | Validation | Precision macro | 75.37 % | data/reports/04_multimodal/selection.json |
| 19 | F1 tardive | Validation | Recall macro | 73.86 % | data/reports/04_multimodal/selection.json |
| 19 | F1 tardive | Validation | F1 macro | 73.69 % | data/reports/04_multimodal/selection.json |
| 19 | F1 tardive | Validation | Precision weighted | non calculé / non sauvegardé | data/reports/04_multimodal/selection.json |
| 19 | F1 tardive | Validation | Recall weighted | non calculé / non sauvegardé | data/reports/04_multimodal/selection.json |
| 19 | F1 tardive | Validation | F1 weighted | 73.62 % | data/reports/04_multimodal/selection.json |
| 19 | F1 tardive | Validation | Top-3 accuracy | 89.31 % | data/reports/04_multimodal/selection.json |
| 19 | F1 tardive | Validation | Top-5 accuracy | 92.92 % | data/reports/04_multimodal/selection.json |
| 19 | F2 seed 44 | Validation | Accuracy | 75.53 % | data/reports/05_final_test_evaluation/metrics.json + data/reports/05_final_test_evaluation/metrics_summary.csv |
| 19 | F2 seed 44 | Validation | Precision macro | 77.51 % | data/reports/05_final_test_evaluation/metrics.json + data/reports/05_final_test_evaluation/metrics_summary.csv |
| 19 | F2 seed 44 | Validation | Recall macro | 75.59 % | data/reports/05_final_test_evaluation/metrics.json + data/reports/05_final_test_evaluation/metrics_summary.csv |
| 19 | F2 seed 44 | Validation | F1 macro | 75.48 % | data/reports/05_final_test_evaluation/metrics.json + data/reports/05_final_test_evaluation/metrics_summary.csv |
| 19 | F2 seed 44 | Validation | Precision weighted | 77.43 % | data/reports/05_final_test_evaluation/metrics.json + data/reports/05_final_test_evaluation/metrics_summary.csv |
| 19 | F2 seed 44 | Validation | Recall weighted | 75.53 % | data/reports/05_final_test_evaluation/metrics.json + data/reports/05_final_test_evaluation/metrics_summary.csv |
| 19 | F2 seed 44 | Validation | F1 weighted | 75.40 % | data/reports/05_final_test_evaluation/metrics.json + data/reports/05_final_test_evaluation/metrics_summary.csv |
| 19 | F2 seed 44 | Validation | Top-3 accuracy | 89.76 % | data/reports/05_final_test_evaluation/metrics.json + data/reports/05_final_test_evaluation/metrics_summary.csv |
| 19 | F2 seed 44 | Validation | Top-5 accuracy | 93.37 % | data/reports/05_final_test_evaluation/metrics.json + data/reports/05_final_test_evaluation/metrics_summary.csv |
| 19 | F2 seed 44 | Validation | Loss CE | 1.7744 | models\phase4\fusion\f2\history_seed44.csv |
| 19 | F2 moyenne 3 seeds | Validation | F1 macro | 74.90 % | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F3 moyenne 3 seeds | Validation | F1 macro | 67.25 % | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F2 moyenne 3 seeds | Validation | Accuracy | 75.10 % | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F3 moyenne 3 seeds | Validation | Accuracy | 67.85 % | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F2 moyenne 3 seeds | Validation | Top-3 | 89.68 % | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F3 moyenne 3 seeds | Validation | Top-3 | 84.29 % | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F2 moyenne 3 seeds | Validation | Top-5 | 93.00 % | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F3 moyenne 3 seeds | Validation | Top-5 | 89.11 % | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F1 tardive | Validation | Precision macro | non calculé / non sauvegardé | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F2 moyenne 3 seeds | Validation | Precision macro | non calculé / non sauvegardé | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F3 moyenne 3 seeds | Validation | Precision macro | non calculé / non sauvegardé | data/reports/04_multimodal/seed_metrics.csv |
| 19 | F2 moyenne 3 seeds | Strict subset | F1 macro | 68.40 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 42 | Best epoch | 2 | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 42 | F1 macro | 75.14 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 42 | Accuracy | 75.23 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 42 | Top-3 | 90.29 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 42 | Top-5 | 93.60 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 42 | Strict F1 | 63.28 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 42 | Strict F1 150 | 60.33 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 43 | Best epoch | 4 | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 43 | F1 macro | 74.07 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 43 | Accuracy | 74.55 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 43 | Top-3 | 89.01 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 43 | Top-5 | 92.02 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 43 | Strict F1 | 66.02 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 43 | Strict F1 150 | 62.06 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 44 | Best epoch | 2 | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 44 | F1 macro | 75.48 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 44 | Accuracy | 75.53 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 44 | Top-3 | 89.76 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 44 | Top-5 | 93.37 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 44 | Strict F1 | 68.40 % | data/reports/04_multimodal/seed_metrics.csv |
| 22 | F2 | F2 seed 44 | Strict F1 150 | 64.75 % | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 42 | Gate moyenne | 0.0138 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 42 | Gate std | 0.0580 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 42 | Gate min | 0.0000 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 42 | Gate max | 0.6474 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 42 | Fraction image > .5 | 0.60 % | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 43 | Gate moyenne | 0.0004 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 43 | Gate std | 0.0009 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 43 | Gate min | 0.0000 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 43 | Gate max | 0.0128 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 43 | Fraction image > .5 | 0.00 % | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 44 | Gate moyenne | 0.0001 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 44 | Gate std | 0.0003 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 44 | Gate min | 0.0000 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 44 | Gate max | 0.0038 | data/reports/04_multimodal/seed_metrics.csv |
| 20 | F3 | F3 seed 44 | Fraction image > .5 | 0.00 % | data/reports/04_multimodal/seed_metrics.csv |
| 21 | F2 seed 44 | Model | Paramètres | 236950 | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Image-only | Test interne | Accuracy | 44.70 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Image-only | Test interne | Precision macro | 48.94 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Image-only | Test interne | Recall macro | 44.80 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Image-only | Test interne | F1 macro | 44.40 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Image-only | Test interne | Precision weighted | 48.89 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Image-only | Test interne | Recall weighted | 44.70 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Image-only | Test interne | F1 weighted | 44.34 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Image-only | Test interne | Top-3 accuracy | 64.71 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Image-only | Test interne | Top-5 accuracy | 72.69 % | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Image-only | Test interne | Loss CE | 2.2180 | data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json |
| 24 | Text-only E2 | Test interne | Accuracy | 68.70 % | data/reports/03_model_training/text_only/metrics.json |
| 24 | Text-only E2 | Test interne | Precision macro | 69.92 % | data/reports/03_model_training/text_only/metrics.json |
| 24 | Text-only E2 | Test interne | Recall macro | 68.57 % | data/reports/03_model_training/text_only/metrics.json |
| 24 | Text-only E2 | Test interne | F1 macro | 67.98 % | data/reports/03_model_training/text_only/metrics.json |
| 24 | Text-only E2 | Test interne | Precision weighted | non calculé / non sauvegardé | data/reports/03_model_training/text_only/metrics.json |
| 24 | Text-only E2 | Test interne | Recall weighted | non calculé / non sauvegardé | data/reports/03_model_training/text_only/metrics.json |
| 24 | Text-only E2 | Test interne | F1 weighted | 68.07 % | data/reports/03_model_training/text_only/metrics.json |
| 24 | Text-only E2 | Test interne | Top-3 accuracy | 86.00 % | data/reports/03_model_training/text_only/metrics.json |
| 24 | Text-only E2 | Test interne | Top-5 accuracy | 90.37 % | data/reports/03_model_training/text_only/metrics.json |
| 24 | Text-only E2 | Test interne | Loss CE | 1.5009 | data/reports/03_model_training/text_only/metrics.json |
| 24 | Fusion F2 | Test interne | Accuracy | 71.48 % | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | Precision macro | 72.88 % | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | Recall macro | 71.35 % | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | F1 macro | 70.71 % | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | Precision weighted | 72.97 % | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | Recall weighted | 71.48 % | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | F1 weighted | 70.81 % | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | Top-3 accuracy | 88.64 % | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | Top-5 accuracy | 91.95 % | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | Loss CE | 1.2216 | data/reports/05_final_test_evaluation/metrics.json |
| 24 | Fusion F2 | Test interne | precision_weighted | 72.97 % | data/reports/06_error_analysis/model_comparison_test.csv |
| 24 | Fusion F2 | Test interne | recall_weighted | 71.48 % | data/reports/06_error_analysis/model_comparison_test.csv |
| 24 | Fusion F2 | Test interne | f1_weighted | 70.81 % | data/reports/06_error_analysis/model_comparison_test.csv |
| 28 | Fusion F2 | Test strict | Accuracy | 66.22 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test strict | Precision macro | 66.67 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test strict | Recall macro | 66.68 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test strict | F1 macro | 63.43 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test strict | Precision weighted | 71.92 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test strict | Recall weighted | 66.22 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test strict | F1 weighted | 65.86 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test strict | Top-3 accuracy | 83.91 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test strict | Top-5 accuracy | 87.67 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test complet | Accuracy | 71.48 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test complet | Precision macro | 72.88 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test complet | Recall macro | 71.35 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test complet | F1 macro | 70.71 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test complet | Precision weighted | 72.97 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test complet | Recall weighted | 71.48 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test complet | F1 weighted | 70.81 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test complet | Top-3 accuracy | 88.64 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test complet | Top-5 accuracy | 91.95 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Text-only E2 | Test strict | Accuracy | 64.08 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test strict | Precision macro | 60.24 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test strict | Recall macro | 60.27 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test strict | F1 macro | 57.08 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test strict | Precision weighted | non calculé / non sauvegardé | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test strict | Recall weighted | non calculé / non sauvegardé | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test strict | F1 weighted | 63.51 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test strict | Top-3 accuracy | 80.97 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test strict | Top-5 accuracy | 86.33 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test complet | Accuracy | 68.70 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test complet | Precision macro | 69.92 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test complet | Recall macro | 68.57 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test complet | F1 macro | 67.98 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test complet | Precision weighted | non calculé / non sauvegardé | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test complet | Recall weighted | non calculé / non sauvegardé | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test complet | F1 weighted | 68.07 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test complet | Top-3 accuracy | 86.00 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Text-only E2 | Test complet | Top-5 accuracy | 90.37 % | data/reports/03_model_training/text_only/metrics.json |
| 28 | Image-only | Test strict | Status | non calculé / non sauvegardé | data/reports/05_final_test_evaluation/metrics.json + data/reports/03_model_training/image_only/metrics.json |
| 28 | Fusion F2 | Test strict | F1 macro sur 150 classes | 60.89 % | data/reports/05_final_test_evaluation/metrics.json |
| 28 | Fusion F2 | Test strict | F1 macro classes présentes | 63.43 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Validation | Accuracy | 75.53 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation | Precision macro | 77.51 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation | Recall macro | 75.59 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation | F1 macro | 75.48 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation | Precision weighted | 77.43 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation | Recall weighted | 75.53 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation | F1 weighted | 75.40 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation | Top-3 accuracy | 89.76 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation | Top-5 accuracy | 93.37 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Test interne | Accuracy | 71.48 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test interne | Precision macro | 72.88 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test interne | Recall macro | 71.35 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test interne | F1 macro | 70.71 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test interne | Precision weighted | 72.97 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test interne | Recall weighted | 71.48 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test interne | F1 weighted | 70.81 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test interne | Top-3 accuracy | 88.64 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test interne | Top-5 accuracy | 91.95 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test strict | Accuracy | 66.22 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test strict | Precision macro | 66.67 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test strict | Recall macro | 66.68 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test strict | F1 macro | 63.43 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test strict | Precision weighted | 71.92 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test strict | Recall weighted | 66.22 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test strict | F1 weighted | 65.86 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test strict | Top-3 accuracy | 83.91 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Test strict | Top-5 accuracy | 87.67 % | data/reports/05_final_test_evaluation/metrics.json |
| 26 | Fusion F2 | Validation strict | Accuracy | 74.53 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation strict | Precision macro | 71.27 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation strict | Recall macro | 71.11 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation strict | F1 macro | 68.40 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation strict | Precision weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation strict | Recall weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation strict | F1 weighted | 73.84 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation strict | Top-3 accuracy | 89.43 % | data/reports/04_multimodal/metrics.json |
| 26 | Fusion F2 | Validation strict | Top-5 accuracy | 91.87 % | data/reports/04_multimodal/metrics.json |
| 29 | Image-only | Validation strict | Accuracy | 41.73 % | data/reports/04_multimodal/metrics.json |
| 29 | Image-only | Validation strict | Precision macro | 41.94 % | data/reports/04_multimodal/metrics.json |
| 29 | Image-only | Validation strict | Recall macro | 39.02 % | data/reports/04_multimodal/metrics.json |
| 29 | Image-only | Validation strict | F1 macro | 37.07 % | data/reports/04_multimodal/metrics.json |
| 29 | Image-only | Validation strict | Precision weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 29 | Image-only | Validation strict | Recall weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 29 | Image-only | Validation strict | F1 weighted | 42.00 % | data/reports/04_multimodal/metrics.json |
| 29 | Image-only | Validation strict | Top-3 accuracy | 65.04 % | data/reports/04_multimodal/metrics.json |
| 29 | Image-only | Validation strict | Top-5 accuracy | 71.82 % | data/reports/04_multimodal/metrics.json |
| 29 | Text-only E2 | Validation strict | Accuracy | 68.29 % | data/reports/04_multimodal/metrics.json |
| 29 | Text-only E2 | Validation strict | Precision macro | 64.07 % | data/reports/04_multimodal/metrics.json |
| 29 | Text-only E2 | Validation strict | Recall macro | 64.14 % | data/reports/04_multimodal/metrics.json |
| 29 | Text-only E2 | Validation strict | F1 macro | 61.98 % | data/reports/04_multimodal/metrics.json |
| 29 | Text-only E2 | Validation strict | Precision weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 29 | Text-only E2 | Validation strict | Recall weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 29 | Text-only E2 | Validation strict | F1 weighted | 67.71 % | data/reports/04_multimodal/metrics.json |
| 29 | Text-only E2 | Validation strict | Top-3 accuracy | 83.74 % | data/reports/04_multimodal/metrics.json |
| 29 | Text-only E2 | Validation strict | Top-5 accuracy | 89.43 % | data/reports/04_multimodal/metrics.json |
| 29 | F1 tardive | Validation strict | Accuracy | 72.36 % | data/reports/04_multimodal/metrics.json |
| 29 | F1 tardive | Validation strict | Precision macro | 68.57 % | data/reports/04_multimodal/metrics.json |
| 29 | F1 tardive | Validation strict | Recall macro | 69.95 % | data/reports/04_multimodal/metrics.json |
| 29 | F1 tardive | Validation strict | F1 macro | 66.68 % | data/reports/04_multimodal/metrics.json |
| 29 | F1 tardive | Validation strict | Precision weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 29 | F1 tardive | Validation strict | Recall weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 29 | F1 tardive | Validation strict | F1 weighted | 71.40 % | data/reports/04_multimodal/metrics.json |
| 29 | F1 tardive | Validation strict | Top-3 accuracy | 86.72 % | data/reports/04_multimodal/metrics.json |
| 29 | F1 tardive | Validation strict | Top-5 accuracy | 89.97 % | data/reports/04_multimodal/metrics.json |
| 29 | F2 seed 44 | Validation strict | Accuracy | 74.53 % | data/reports/04_multimodal/metrics.json |
| 29 | F2 seed 44 | Validation strict | Precision macro | 71.27 % | data/reports/04_multimodal/metrics.json |
| 29 | F2 seed 44 | Validation strict | Recall macro | 71.11 % | data/reports/04_multimodal/metrics.json |
| 29 | F2 seed 44 | Validation strict | F1 macro | 68.40 % | data/reports/04_multimodal/metrics.json |
| 29 | F2 seed 44 | Validation strict | Precision weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 29 | F2 seed 44 | Validation strict | Recall weighted | non calculé / non sauvegardé | data/reports/04_multimodal/metrics.json |
| 29 | F2 seed 44 | Validation strict | F1 weighted | 73.84 % | data/reports/04_multimodal/metrics.json |
| 29 | F2 seed 44 | Validation strict | Top-3 accuracy | 89.43 % | data/reports/04_multimodal/metrics.json |
| 29 | F2 seed 44 | Validation strict | Top-5 accuracy | 91.87 % | data/reports/04_multimodal/metrics.json |
| 27 | Fusion F2 | Test interne | Accuracy | 71.48 % | data/reports/05_final_test_evaluation/metrics.json |
| 27 | Fusion F2 | Test interne | Accuracy IC95 low | 68.92 % | data/reports/05_final_test_evaluation/metrics.json + bootstrap_ci_test.json |
| 27 | Fusion F2 | Test interne | Accuracy IC95 high | 73.97 % | data/reports/05_final_test_evaluation/metrics.json + bootstrap_ci_test.json |
| 27 | Fusion F2 | Test interne | F1 macro | 70.71 % | data/reports/05_final_test_evaluation/metrics.json |
| 27 | Fusion F2 | Test interne | F1 macro IC95 low | 67.31 % | data/reports/05_final_test_evaluation/metrics.json + bootstrap_ci_test.json |
| 27 | Fusion F2 | Test interne | F1 macro IC95 high | 71.90 % | data/reports/05_final_test_evaluation/metrics.json + bootstrap_ci_test.json |
| 27 | F2 vs F1 | Validation | Δ F1 macro (points) | 1.7848 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs F1 | Validation | Bootstrap IC95 low (points) | -0.0130 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs F1 | Validation | Bootstrap IC95 high (points) | 3.5886 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs F1 | Validation | p / Holm | 0.0527 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs Texte | Validation | Δ F1 macro (points) | 6.0655 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs Texte | Validation | Bootstrap IC95 low (points) | 4.0675 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs Texte | Validation | Bootstrap IC95 high (points) | 8.0836 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs Texte | Validation | p / Holm | 0.0010 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F1 vs Texte | Validation | Δ F1 macro (points) | 4.2807 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F1 vs Texte | Validation | Bootstrap IC95 low (points) | 2.7898 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F1 vs Texte | Validation | Bootstrap IC95 high (points) | 5.8952 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F1 vs Texte | Validation | p / Holm | 0.0010 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs F1 | Validation | McNemar a_correct_b_wrong | 92 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs F1 | Validation | McNemar a_wrong_b_correct | 69 | data/reports/04_multimodal/statistical_analysis.json |
| 27 | F2 vs F1 | Validation | McNemar p_exact | 0.0826 | data/reports/04_multimodal/statistical_analysis.json |
| 32 | Fusion F2 | Test interne | F1=100 classes | 10 | data/reports/05_final_test_evaluation/per_species_report_test.csv |
| 32 | Fusion F2 | Test interne | F2 vs E2 améliorées | 81 | data/reports/06_error_analysis/species_delta_f2_vs_text.csv |
| 32 | Fusion F2 | Test interne | F2 vs E2 dégradées | 49 | data/reports/06_error_analysis/species_delta_f2_vs_text.csv |
| 32 | Fusion F2 | Test interne | F2 vs E2 inchangées | 20 | data/reports/06_error_analysis/species_delta_f2_vs_text.csv |
| 33 | Common_Raven | Confusions | → Fish_Crow | 7 | data/reports/06_error_analysis/figures/top_confused_pairs_f2.png |
| 33 | Whip_poor_Will | Confusions | → Chuck_wills_Widow | 6 | data/reports/06_error_analysis/figures/top_confused_pairs_f2.png |
| 33 | Barn_Swallow | Confusions | → Cliff_Swallow | 4 | data/reports/06_error_analysis/figures/top_confused_pairs_f2.png |
| 33 | Common_Tern | Confusions | → Artic_Tern | 4 | data/reports/06_error_analysis/figures/top_confused_pairs_f2.png |
| 33 | Bairds_Sparrow | Confusions | → Henslows_Sparrow | 3 | data/reports/06_error_analysis/figures/top_confused_pairs_f2.png |
| 34 | Fusion F2 | Test interne | Confiance correcte | 0.6053 | data/reports/06_error_analysis/confidence_summary.csv + fig_calibration |
| 34 | Fusion F2 | Test interne | Confiance incorrecte | 0.2873 | data/reports/06_error_analysis/confidence_summary.csv + fig_calibration |
| 34 | Fusion F2 | Validation | ECE Validation | 0.2393 | data/reports/06_error_analysis/confidence_summary.csv + fig_calibration |
| 34 | Fusion F2 | Validation | Confiance moyenne Validation | 51.59 % | data/reports/06_error_analysis/confidence_summary.csv + fig_calibration |
| 34 | Fusion F2 | Validation | Accuracy Validation | 75.50 % | data/reports/06_error_analysis/confidence_summary.csv + fig_calibration |
| 34 | Fusion F2 | Test interne | ECE Test | non calculé / non sauvegardé | data/reports/06_error_analysis/confidence_summary.csv + fig_calibration |
| 37 | CLIP ZS-1 | 50 classes Unseen | Accuracy Top-1 | 68.91 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-2 | 50 classes Unseen | Accuracy Top-1 | 69.11 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-1 | 50 classes Unseen | Top-3 accuracy | 89.84 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-2 | 50 classes Unseen | Top-3 accuracy | 90.56 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-1 | 50 classes Unseen | Top-5 accuracy | 95.09 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-2 | 50 classes Unseen | Top-5 accuracy | 95.33 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-1 | 50 classes Unseen | Precision macro | 70.66 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-2 | 50 classes Unseen | Precision macro | 71.27 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-1 | 50 classes Unseen | Recall macro | 69.12 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-2 | 50 classes Unseen | Recall macro | 69.30 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-1 | 50 classes Unseen | F1 macro | 67.10 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-2 | 50 classes Unseen | F1 macro | 67.41 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-1 | 50 classes Unseen | F1 weighted | 66.95 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-2 | 50 classes Unseen | F1 weighted | 67.27 % | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-1 | 50 classes Unseen | n images | 2933 | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-1 | 50 classes Unseen | n classes | 50 | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-2 | 50 classes Unseen | n images | 2933 | data/reports/07_zero_shot/zero_shot_metrics.csv |
| 37 | CLIP ZS-2 | 50 classes Unseen | n classes | 50 | data/reports/07_zero_shot/zero_shot_metrics.csv |