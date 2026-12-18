"""Build any model by name, always with the same settings from config.py."""
import config

from .crossformer import Crossformer
from .itransformer import ITransformer
from .proposed import ProposedModel
from .vanilla_transformer import VanillaTransformer

MODEL_NAMES = [
    "vanilla",                 # 1. reference
    "itransformer",            # 2. comparison  (= channel branch only ablation)
    "crossformer",             # 3. strongest rival
    "proposed",                # 4. our model
    "ablation_graph_only",     # ablation: graph branch alone
    "ablation_simple_fusion",  # ablation: both branches, no cross-attention / gate
]


def build_model(name: str):
    common = dict(n_channels=config.N_CHANNELS, seq_len=config.WINDOW,
                  n_classes=len(config.CLASSES), d_model=config.D_MODEL,
                  n_heads=config.N_HEADS, n_layers=config.N_LAYERS, dropout=config.DROPOUT)
    graph = dict(n_sensors=config.N_SENSORS, signals_per_sensor=config.SIGNALS_PER_SENSOR,
                 edges=config.BODY_EDGES)
    if name == "vanilla":
        return VanillaTransformer(**common)
    if name == "itransformer":
        return ITransformer(**common)
    if name == "crossformer":
        return Crossformer(**common)
    if name == "proposed":
        return ProposedModel(**common, **graph, mode="full")
    if name == "ablation_graph_only":
        return ProposedModel(**common, **graph, mode="graph_only")
    if name == "ablation_simple_fusion":
        return ProposedModel(**common, **graph, mode="simple_fusion")
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
