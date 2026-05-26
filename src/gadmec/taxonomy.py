"""3-level taxonomy for GADMEC corpus.

L1 = area (CS/ML, MatSci).
L2 = subarea (~8 per area).
L3 = topic — concrete enough to combine across L2.

Each L3 topic has search terms used to build arxiv queries:
- arxiv_phrases: phrases to OR-match against title and abstract.
- canonical: short label used in combo IDs.

L1 also defines `arxiv_categories`: the category filter applied to all
queries within that area.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Topic:
    """L3 node — a concrete topic that can participate in combinations."""
    canonical: str               # short stable label for combo IDs
    label: str                   # human-readable name
    arxiv_phrases: list[str]     # phrases to match in title or abstract


@dataclass(frozen=True)
class Subarea:
    """L2 node — a subarea grouping related L3 topics."""
    canonical: str
    label: str
    topics: list[Topic]


@dataclass(frozen=True)
class Area:
    """L1 node — a research area."""
    canonical: str
    label: str
    arxiv_categories: list[str]   # used in `cat:X OR cat:Y` filter
    subareas: list[Subarea]


# ────────────────────────────────────────────────────────────────────
# CS/ML taxonomy
# ────────────────────────────────────────────────────────────────────

CSML = Area(
    canonical="csml",
    label="CS/ML",
    arxiv_categories=["cs.LG", "cs.AI", "cs.CL", "cs.CV", "cs.NE", "cs.RO", "cs.IR", "cs.CR", "stat.ML"],
    subareas=[
        Subarea("learning", "Learning paradigms", [
            Topic("sft", "Supervised fine-tuning", ["supervised fine-tuning", "instruction tuning"]),
            Topic("rlhf", "RLHF", ["RLHF", "reinforcement learning from human feedback"]),
            Topic("dpo", "DPO / preference optimization", ["direct preference optimization", "DPO", "preference optimization"]),
            Topic("contrastive", "Contrastive learning", ["contrastive learning", "contrastive pretraining"]),
            Topic("meta_learning", "Meta-learning", ["meta-learning", "meta learning", "few-shot learning"]),
        ]),
        Subarea("arch", "Architectures", [
            Topic("transformer", "Transformer", ["transformer", "self-attention"]),
            Topic("gnn", "GNN", ["graph neural network", "GNN", "message passing"]),
            Topic("diffusion", "Diffusion model", ["diffusion model", "denoising diffusion", "score-based"]),
            Topic("ssm", "State-space / Mamba", ["state space model", "mamba", "linear recurrence"]),
            Topic("cnn", "CNN", ["convolutional neural network", "CNN"]),
        ]),
        Subarea("nlp", "NLP / Language agents", [
            Topic("rag", "Retrieval-augmented generation", ["retrieval-augmented generation", "RAG", "retrieval augmented"]),
            Topic("agents", "LLM agents", ["LLM agent", "language model agent", "autonomous agent"]),
            Topic("prompting", "Prompt engineering", ["prompt engineering", "chain-of-thought", "chain of thought"]),
            Topic("tools", "Tool use", ["tool use", "function calling", "tool calling"]),
            Topic("multilingual", "Multilingual", ["multilingual", "cross-lingual"]),
        ]),
        Subarea("vision", "Computer Vision", [
            Topic("detection", "Object detection", ["object detection"]),
            Topic("segmentation", "Segmentation", ["semantic segmentation", "instance segmentation"]),
            Topic("video", "Video understanding", ["video understanding", "video recognition"]),
            Topic("3d", "3D reconstruction", ["3D reconstruction", "neural radiance field", "NeRF"]),
            Topic("generation", "Image generation", ["image generation", "text-to-image"]),
        ]),
        Subarea("rl", "Reinforcement Learning", [
            Topic("model_based", "Model-based RL", ["model-based reinforcement learning", "world model"]),
            Topic("offline_rl", "Offline RL", ["offline reinforcement learning", "batch RL"]),
            Topic("marl", "Multi-agent RL", ["multi-agent reinforcement learning", "MARL"]),
            Topic("imitation", "Imitation learning", ["imitation learning", "behavioral cloning"]),
            Topic("exploration", "Exploration (RL)", ["exploration-exploitation", "intrinsic motivation", "curiosity-driven exploration", "novelty search", "exploration bonus"]),
        ]),
        Subarea("opt", "Optimization & Search", [
            Topic("ga", "Genetic / evolutionary", ["genetic algorithm", "evolutionary algorithm", "evolution strategy"]),
            Topic("bo", "Bayesian optimization", ["Bayesian optimization", "Gaussian process optimization"]),
            Topic("pso", "Particle swarm / swarm", ["particle swarm", "swarm intelligence", "ant colony"]),
            Topic("gradient_free", "Gradient-free", ["gradient-free optimization", "zeroth-order optimization", "black-box optimization"]),
            Topic("second_order", "Second-order optimization", ["second-order optimization", "Newton method", "natural gradient"]),
        ]),
        Subarea("theory", "Theory & Generalization", [
            Topic("generalization", "Generalization bounds", ["generalization bound", "PAC-Bayes"]),
            Topic("expressivity", "Expressivity", ["expressivity", "approximation power"]),
            Topic("scaling_laws", "Scaling laws", ["scaling law", "scaling laws"]),
            Topic("calibration", "Calibration (model)", ["model calibration", "confidence calibration", "probabilistic calibration", "miscalibration", "uncertainty calibration"]),
            Topic("convergence", "Convergence analysis", ["convergence analysis", "convergence rate"]),
        ]),
        Subarea("systems", "Systems & Efficiency", [
            Topic("quantization", "Quantization", ["quantization", "INT8", "INT4"]),
            Topic("distillation", "Knowledge distillation", ["knowledge distillation", "model distillation"]),
            Topic("moe", "Mixture of experts", ["mixture of experts", "MoE"]),
            Topic("parallelism", "Parallelism", ["model parallelism", "pipeline parallelism", "tensor parallelism"]),
            Topic("kv_cache", "KV cache", ["KV cache", "key-value cache"]),
        ]),
    ],
)


# ────────────────────────────────────────────────────────────────────
# Materials Science taxonomy
# ────────────────────────────────────────────────────────────────────

MATSCI = Area(
    canonical="matsci",
    label="Materials Science",
    arxiv_categories=[
        "cond-mat.mtrl-sci", "cond-mat.mes-hall", "cond-mat.str-el",
        "cond-mat.supr-con", "cond-mat.soft", "cond-mat.stat-mech",
        "physics.app-ph", "physics.optics", "physics.comp-ph", "physics.chem-ph",
    ],
    subareas=[
        Subarea("materials", "Material classes", [
            Topic("halide_perovskite", "Halide perovskites", ["halide perovskite", "lead halide", "methylammonium"]),
            Topic("tmds", "2D TMDs", ["transition metal dichalcogenide", "TMD", "MoS2", "WSe2"]),
            Topic("hea", "High-entropy alloys", ["high-entropy alloy", "HEA"]),
            Topic("mofs", "MOFs", ["metal-organic framework", "MOF"]),
            Topic("oxides", "Oxide ceramics", ["oxide ceramic", "perovskite oxide"]),
        ]),
        Subarea("magnetism", "Magnetism & Spintronics", [
            Topic("skyrmions", "Skyrmions", ["skyrmion"]),
            Topic("afm", "Antiferromagnets", ["antiferromagnet", "antiferromagnetic"]),
            Topic("spin_hall", "Spin Hall effect", ["spin Hall effect", "spin Hall conductivity"]),
            Topic("magnonics", "Magnonics", ["magnonics", "magnon", "spin wave"]),
            Topic("top_magnets", "Topological magnets", ["topological magnet", "Weyl magnet", "altermagnet"]),
        ]),
        Subarea("electronic", "Electronic structure", [
            Topic("weyl", "Weyl/Dirac semimetals", ["Weyl semimetal", "Dirac semimetal"]),
            Topic("flat_band", "Flat bands", ["flat band", "moire flat band"]),
            Topic("ferroelectric", "Ferroelectrics", ["ferroelectric", "polarization switching"]),
            Topic("band_gap_eng", "Band gap engineering", ["band gap engineering", "band gap tuning"]),
            Topic("top_insulators", "Topological insulators", ["topological insulator"]),
        ]),
        Subarea("optical", "Optical & Photonic", [
            Topic("photovoltaics", "Photovoltaics", ["photovoltaic", "solar cell efficiency"]),
            Topic("nonlinear_optics", "Nonlinear optics", ["nonlinear optics", "second-harmonic generation"]),
            Topic("color_centers", "Color centers", ["color center", "NV center", "nitrogen-vacancy"]),
            Topic("quantum_emitters", "Quantum emitters", ["quantum emitter", "single-photon emitter"]),
            Topic("metamaterials", "Metamaterials", ["metamaterial", "metasurface"]),
        ]),
        Subarea("mechanical", "Mechanical & Defects", [
            Topic("dislocations", "Dislocations", ["dislocation", "dislocation dynamics"]),
            Topic("hydrogen_emb", "Hydrogen embrittlement", ["hydrogen embrittlement", "hydrogen-induced cracking"]),
            Topic("fatigue", "Fatigue", ["fatigue crack", "fatigue life"]),
            Topic("phase_transformation", "Phase transformation", ["phase transformation", "martensitic transformation"]),
            Topic("nanoindentation", "Nanoindentation", ["nanoindentation"]),
        ]),
        Subarea("thermal", "Thermal & Transport", [
            Topic("thermoelectric", "Thermoelectric", ["thermoelectric", "Seebeck coefficient"]),
            Topic("phonon_transport", "Phonon transport", ["phonon transport"]),
            Topic("thermal_cond", "Thermal conductivity", ["thermal conductivity"]),
            Topic("lattice_dyn", "Lattice dynamics", ["lattice dynamics", "phonon dispersion"]),
            Topic("heat_dissipation", "Heat dissipation", ["heat dissipation", "thermal management"]),
        ]),
        Subarea("methods", "Computational methods", [
            Topic("dft", "DFT", ["density functional theory", "DFT calculations"]),
            Topic("md", "Molecular dynamics", ["molecular dynamics", "MD simulations"]),
            Topic("ml_potentials", "ML interatomic potentials", ["machine learning potential", "neural network potential", "MLIP"]),
            Topic("phase_field", "Phase-field", ["phase-field"]),
            Topic("monte_carlo", "Monte Carlo", ["Monte Carlo simulation"]),
        ]),
        Subarea("applications", "Applications", [
            Topic("solar_cells", "Solar cells", ["solar cell"]),
            Topic("li_batteries", "Li-ion batteries", ["lithium-ion battery", "Li-ion battery"]),
            Topic("catalysis", "Catalysis", ["catalysis", "catalyst design"]),
            Topic("superconductors", "Superconductors", ["superconductor", "superconductivity"]),
            Topic("quantum_sensors", "Quantum sensors", ["quantum sensor", "quantum sensing"]),
        ]),
    ],
)


AREAS = {"csml": CSML, "matsci": MATSCI}


# ────────────────────────────────────────────────────────────────────
# Approved combinations for corpus (5 top + 5 nicho per area)
# ────────────────────────────────────────────────────────────────────

# Each entry: (combo_id, n_target) where n_target is the desired paper count.
# Top combos take up to 50; nicho takes up to 25 (or all available).
APPROVED_COMBOS = {
    "csml": [
        # 5 TOP
        ("diffusion__x__generation",       50, "top"),
        ("expressivity__x__transformer",   50, "top"),
        ("quantization__x__transformer",   50, "top"),
        ("detection__x__transformer",      50, "top"),
        ("prompting__x__sft",              50, "top"),
        # 5 NICHO
        ("distillation__x__gnn",           25, "nicho"),
        ("gradient_free__x__meta_learning",25, "nicho"),
        ("agents__x__gnn",                 25, "nicho"),
        ("imitation__x__tools",            25, "nicho"),
        ("meta_learning__x__quantization", 25, "nicho"),
    ],
    "matsci": [
        # 5 TOP
        ("afm__x__superconductors",            50, "top"),
        ("dft__x__superconductors",            50, "top"),
        ("photovoltaics__x__solar_cells",      50, "top"),
        ("md__x__thermal_cond",                50, "top"),
        ("color_centers__x__quantum_sensors",  50, "top"),
        # 5 NICHO
        ("nonlinear_optics__x__tmds",          25, "nicho"),
        ("magnonics__x__monte_carlo",          25, "nicho"),
        ("md__x__phase_transformation",        25, "nicho"),
        ("ferroelectric__x__ml_potentials",    25, "nicho"),
        ("heat_dissipation__x__ml_potentials", 25, "nicho"),
    ],
}


def topic_by_canonical(area: Area, canonical: str) -> Topic:
    for sa in area.subareas:
        for t in sa.topics:
            if t.canonical == canonical:
                return t
    raise KeyError(f"topic '{canonical}' not in area {area.canonical}")


def combo_topics(combo_id: str, area: Area) -> tuple[Topic, Topic]:
    """Parse combo_id like 'ga__x__gnn' → (Topic(ga), Topic(gnn))."""
    a, b = combo_id.split("__x__")
    return topic_by_canonical(area, a), topic_by_canonical(area, b)


def all_topics(area: Area) -> list[tuple[Subarea, Topic]]:
    """Flatten area → [(subarea, topic), ...]."""
    return [(sa, t) for sa in area.subareas for t in sa.topics]


def cross_l2_combinations(area: Area) -> list[tuple[tuple[Subarea, Topic], tuple[Subarea, Topic]]]:
    """All L3 × L3 pairs where the two topics are in different L2s. No self-pairs."""
    flat = all_topics(area)
    combos = []
    for i, (sa1, t1) in enumerate(flat):
        for j in range(i + 1, len(flat)):
            sa2, t2 = flat[j]
            if sa1.canonical != sa2.canonical:
                combos.append(((sa1, t1), (sa2, t2)))
    return combos


def combo_id(t1: Topic, t2: Topic) -> str:
    """Stable combo identifier, alphabetically ordered."""
    a, b = sorted([t1.canonical, t2.canonical])
    return f"{a}__x__{b}"


def build_arxiv_query(t1: Topic, t2: Topic, area: Area, date_from="2024-01-01", date_to="2026-05-31") -> str:
    """Build the arxiv search query for a combo, restricted to area categories."""
    def phrases_clause(phrases: list[str]) -> str:
        parts = []
        for p in phrases:
            parts.append(f'ti:"{p}"')
            parts.append(f'abs:"{p}"')
        return "(" + " OR ".join(parts) + ")"

    cat_clause = "(" + " OR ".join(f"cat:{c}" for c in area.arxiv_categories) + ")"
    date_clause = f"submittedDate:[{date_from.replace('-', '')} TO {date_to.replace('-', '')}]"

    return (
        f"{phrases_clause(t1.arxiv_phrases)} AND "
        f"{phrases_clause(t2.arxiv_phrases)} AND "
        f"{cat_clause} AND {date_clause}"
    )
