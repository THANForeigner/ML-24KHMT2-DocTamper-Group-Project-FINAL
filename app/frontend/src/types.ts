export type NavSection = "overview" | "inspect" | "experiments";

export interface CheckpointStatus {
  id: string;
  model_id: string;
  run_id: string | null;
  name: string;
  short_name: string;
  filename: string;
  description: string;
  training_domain: string;
  recommended_threshold: number;
  common_threshold: number;
  selection_note: string;
  val_summary: string;
  test_summary: string;
  ready: boolean;
  checkpoint_present: boolean;
  checkpoint_path: string;
  checkpoint_sha256: string | null;
  expected_sha256: string | null;
  sha256_verified: boolean | null;
  missing_requirements: string[];
}

export interface TelemetryRun {
  timestamp: string;
  model_id?: string;
  run_id?: string | null;
  checkpoint_id: string;
  device: string;
  resolution: string;
  tiles: number;
  dct_source: string;
  total_ms: number;
  suspected_area_percent: number;
}

export interface SystemStatus {
  ready_checkpoints: number;
  total_checkpoints: number;
  checkpoints: CheckpointStatus[];
  runtime: {
    packages: Record<string, boolean>;
    device: string;
    cuda_available: boolean;
    torch_version: string | null;
    upstream_dir: string;
    upstream_dtd_present: boolean;
    upstream_repo_url: string;
    upstream_commit: string;
    checkpoints_dir: string;
    registered_models?: string[];
    backbones: Record<
      string,
      {
        present: boolean;
        path: string;
        expected_sha256: string;
        sha256?: string | null;
        sha256_verified?: boolean | null;
        description: string;
      }
    >;
  };
  input_contract: {
    allowed_extensions: string[];
    allowed_mime_types: string[];
    max_file_size_bytes: number;
    max_file_size_mb: number;
    min_dimension: number;
    max_dimension: number;
    tile_size: number;
    tile_stride: number;
    threshold_min?: number;
    threshold_max?: number;
    overlay_alpha_min?: number;
    overlay_alpha_max?: number;
  };
  telemetry: {
    runs_recorded: number;
    avg_total_ms: number | null;
    recent_runs: TelemetryRun[];
  };
}

export interface InspectionResult {
  model_id?: string;
  run_id?: string | null;
  checkpoint_id: string;
  checkpoint_name: string;
  checkpoint_file: string;
  checkpoint_sha256: string | null;
  device: string;
  width: number;
  height: number;
  source_format: string;
  dct_source: "native_jpeg" | "non_jpeg_reencoded_qf100" | "transcoded_jpeg_q95" | "rgb_only";
  warning?: string | null;
  file_size_bytes: number;
  tiles_evaluated: number;
  threshold: number;
  overlay_alpha: number;
  suspected_pixel_count: number;
  total_pixel_count: number;
  suspected_area_percent: number;
  max_probability: number;
  mean_suspected_probability: number;
  flag_above_01pct: boolean;
  preprocess_ms: number;
  model_ms: number;
  render_ms: number;
  total_ms: number;
  original_png_b64: string;
  overlay_png_b64: string;
  heatmap_png_b64: string;
  mask_png_b64: string;
}

export interface InspectionNotReadyError {
  error: "model_not_ready";
  detail: string;
  checkpoint_id: string;
  missing_requirements: string[];
}

export interface MetricTriple {
  iou: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface RunMetadata {
  model_id: string;
  run_id: string;
  status: string;
  seed: number;
  timestamp_start: string | null;
  timestamp_end: string | null;
  upstream_repo: string | null;
  upstream_commit: string | null;
  pretrained_checkpoint: string | null;
  pretrained_checkpoint_sha256: string | null;
  dataset_manifest_sha256: string | null;
  best_checkpoint_sha256: string | null;
  gpu: string | null;
  python_version: string | null;
  torch_version: string | null;
  best_epoch: number;
  epochs_completed: number;
  best_val_f1: number;
  best_val_iou: number;
  train_time_sec: number;
  architecture: string | null;
  loss_optimizer: string | null;
  augmentation_sampling: string | null;
  total_parameters: number | null;
}

export interface ImageLevelMetricRow {
  operating_point: string;
  n_clean: number;
  n_tampered: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  auroc: number;
  fpr: number;
  confusion_matrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
}

export interface InferenceBenchmark {
  model: string;
  device: string;
  precision_mode: string;
  input_size: string;
  batch_size: number;
  n_timed: number;
  params: number;
  weights_size_mb: number;
  preprocess_mean_ms: number;
  forward_mean_ms: number;
  postprocess_mean_ms: number;
  e2e_mean_ms: number;
  e2e_p95_ms: number;
  peak_vram_mb: number;
}

export interface SmokeTestRow {
  test_case: string;
  expected: string;
  status: string;
  notes: string;
}

export interface ResultFigure {
  filename: string;
  title: string;
  category: "qualitative" | "evaluation" | string;
  caption: string;
  url: string;
}

export interface MultiModelValSummary {
  best_epoch: number | null;
  epochs_completed: number | null;
  val_f1: number;
  val_iou: number;
}

export interface MultiModelTestBreakdown {
  all: MetricTriple;
  generation: MetricTriple;
  copymove: MetricTriple;
  splicing: MetricTriple;
}

export interface MultiModelRobustness {
  original_f1: number;
  q90_f1: number;
  q80_f1: number;
  q75_f1: number;
  q75_drop: number;
  q75_retention: number;
}

export interface MultiModelBenchmark {
  device: string | null;
  precision_mode: string | null;
  params: number | null;
  weights_size_mb: number | null;
  e2e_mean_ms: number | null;
  e2e_p95_ms: number | null;
  peak_vram_mb: number | null;
}

export interface MultiModelEntry {
  checkpoint_id: string;
  model_id: string;
  name: string;
  short_name: string;
  run_id: string | null;
  input_modality: string;
  color: string;
  status: "completed" | "zeroshot" | "val_only" | string;
  recommended_threshold: number;
  val: MultiModelValSummary | null;
  test: MultiModelTestBreakdown | null;
  robustness: MultiModelRobustness | null;
  benchmark: MultiModelBenchmark | null;
  source_note: string;
}

export interface MultiModelComparison {
  dataset: string;
  test_images: number;
  threshold: number;
  aggregation: string;
  models: MultiModelEntry[];
}

export interface ExperimentsData {
  run_metadata?: RunMetadata;
  dataset_vn: {
    name: string;
    total_triplets: number;
    splits: Array<{
      split: string;
      CopyMove: number;
      Generation: number;
      Splicing: number;
      All: number;
    }>;
    metric_aggregation: string;
    status_note: string;
  };
  vn_comparison: Array<{
    category: string;
    label: string;
    pretrained: MetricTriple;
    finetuned: MetricTriple;
  }>;
  vn_robustness_jpeg: {
    evaluated_checkpoint: string;
    caveat: string;
    rows: Array<{
      quality: string;
      iou: number;
      precision: number;
      recall: number;
      f1: number;
      f1_drop?: number;
      f1_retention?: number;
    }>;
  };
  vn_clean_fpr: {
    evaluated_checkpoint: string;
    total_clean_images: number;
    pixel_level_fpr_percent: number;
    image_level_fp_count_gt_01pct: number;
    image_level_fpr_percent_gt_01pct: number;
    pretrained?: {
      evaluated_checkpoint: string;
      pixel_level_fpr_percent: number;
      image_level_fp_count_gt_01pct: number;
      image_level_fpr_percent_gt_01pct: number;
    };
    caveat: string;
  };
  vn_training_history: Array<{
    epoch: number;
    train_loss: number;
    val_loss?: number;
    val_iou: number;
    val_f1: number;
    val_precision: number;
    val_recall: number;
    lr: number;
    cltd_q_min?: number;
    saved_best: boolean;
  }>;
  thresholds?: {
    common: {
      pixel_threshold: number;
      image_threshold: number;
    };
    validation_selected: {
      pixel_threshold: number;
      image_threshold: number;
      selection_criterion: string;
      val_pixel_f1: number;
      val_image_f1: number;
      val_image_fpr: number;
    };
  };
  threshold_analysis?: Array<{
    pixel_threshold: number;
    image_threshold: number;
    val_pixel_f1: number;
    val_image_precision: number;
    val_image_recall: number;
    val_image_f1: number;
    val_image_fpr: number;
  }>;
  image_level_metrics?: ImageLevelMetricRow[];
  inference_benchmark?: InferenceBenchmark;
  smoke_tests?: {
    model: SmokeTestRow[];
    application: SmokeTestRow[];
  };
  ablation?: Array<{
    variant: string;
    changed_factor: string;
    seed: number;
    epochs_steps: string;
    val_f1: number;
    test_iou: number;
    test_f1: number;
    q75_f1: number;
    image_fpr_percent: number;
  }>;
  figures?: ResultFigure[];
  swin_uper_figures?: ResultFigure[];
  multi_model_comparison?: MultiModelComparison;
  reproduction_cvpr2023: {
    upstream_commit: string;
    gpu: string;
    torch: string;
    python: string;
    total_images_per_qf: number;
    total_evaluations: number;
    metric_aggregation: string;
    table3: Array<{
      split: string;
      quality: number;
      samples: number;
      tampered_iou: number;
      paper_iou: number;
      precision: number;
      paper_precision: number;
      recall: number;
      paper_recall: number;
      f1: number;
      paper_f1: number;
      images_per_sec: number;
    }>;
    table5: Array<{
      split: string;
      quality: number;
      samples: number;
      tampered_iou: number;
      paper_iou: number;
      f1: number;
    }>;
    table7: Array<{
      split: string;
      quality: number;
      samples: number;
      tampered_iou: number;
      paper_iou: number;
      f1: number;
      images_per_sec: number;
    }>;
  };
  application_scope: {
    intended_users: string[];
    practical_contribution: string;
    limitations: string[];
  };
}
