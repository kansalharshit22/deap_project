"""Public API for the DEAP multimodal pipeline."""

from .config import DATA_DIR, FEATURES_DIR, FUSION_DIR, OUTPUT_DIR
from .load_data import extract_trial_modalities, load_subject
from .preprocess import preprocess_subject_modalities
from .feature_extraction import extract_all_features
from .fusion_model import HierarchicalLateFusionModel, build_dataset_from_processed, run_fusion_pipeline
from .dl_fusion import MultiModalRNNFusion, build_sequence_dataset, run_dl_fusion_pipeline
from .run_preprocessing import process_all_subjects, process_subject

__all__ = [
    "DATA_DIR", "OUTPUT_DIR", "FEATURES_DIR", "FUSION_DIR",
    "load_subject", "extract_trial_modalities",
    "preprocess_subject_modalities", "extract_all_features",
    "HierarchicalLateFusionModel", "MultiModalRNNFusion",
    "build_dataset_from_processed", "build_sequence_dataset",
    "run_fusion_pipeline", "run_dl_fusion_pipeline",
    "process_subject", "process_all_subjects",
]
