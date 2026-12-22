import __main__

from src.hybrid_recommender_v2 import HybridCropRecommenderV2
from src.utils import (
    clean_and_clip,
    RobustLocationImputer,
    feature_engineer
)

__main__.HybridCropRecommenderV2 = HybridCropRecommenderV2
__main__.clean_and_clip = clean_and_clip
__main__.RobustLocationImputer = RobustLocationImputer
__main__.feature_engineer = feature_engineer

from app import app
