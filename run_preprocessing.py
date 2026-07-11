"""
Run the DEAP multimodal preprocessing pipeline.

Usage:
    python run_preprocessing.py                  # all 32 subjects
    python run_preprocessing.py --subjects 1 2 # specific subjects
"""

from deap_pipeline.run_preprocessing import main

if __name__ == "__main__":
    main()
