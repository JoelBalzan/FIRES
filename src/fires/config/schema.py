# This file defines the dataclass-based schema for the FIRES configuration.

### IMPORTS ###
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


### META ###
@dataclass
class Meta:
    name: str = "run"
    seed: Optional[int] = None
    version: int = 1

### SIMULATION GRID ###
@dataclass
class SimulationGrid:
    f_start_MHz: float
    f_end_MHz: float
    df_MHz: float

    t_start_ms: float
    t_end_ms: float
    dt_ms: float

    reference_freq_MHz: float

### SCATTERING ###
@dataclass
class Scattering:
    index: float
    screen: Optional[str] = "thin"  
    drm_dt: float = 0.0  # RM gradient with scattering delay (rad m^-2 per ms)

### RM ###
@dataclass
class RM:
    RM: float
    order: str
    sigma_RM: float = 0.0  # external Faraday dispersion (rad m^-2): Q+iU *= exp(-2 sigma_RM^2 lambda^4)

### DEROTATE ###
@dataclass
class Derotate:
    enable: bool = True

### CHAIN (ordered list of screens)
@dataclass
class ChainStep:
    type: Literal["scatter", "rm"]
    screen: Optional[str] = "thin"
    index: Optional[float] = None
    tau_ms: Optional[float] = None
    RM: Optional[float] = None
    drm_dt: Optional[float] = 0.0
    sigma_RM: Optional[float] = 0.0

@dataclass
class Chain:
    steps: List[ChainStep]

### SCINTILLATION ###
@dataclass
class Scintillation:
    enable: bool = True
    timescale_s: float = 300
    bandwidth_Hz: float = 1.5e6
    derive_from_tau: bool = False

    N_images: int = 5000
    theta_extent: float = 3.0
    return_field: bool = False


@dataclass
class RVMSwing:
    enable: bool = False
    alpha_deg: float = 45.0
    beta_deg: float = 5.0
    period_ms: float = 1.0
    phase0_ms: float = 0.0
    psi0_deg: float = 0.0

@dataclass
class Propagation:
    scattering: Scattering
    RM: RM
    scintillation: Scintillation
    chain: Optional[Chain] = None
    derotate: Derotate = field(default_factory=Derotate)

### AMPLITUDE DISTRIBUTIONS ###
@dataclass
class PowerLawAmp:
    alpha: float
    A_min_Jy: Optional[float] = None        # lower bound of p(A) ~ A^-alpha (Jy)
    A_max_Jy: Optional[float] = None        # upper bound (Jy)
    xmin_scale: Optional[float] = None      # deprecated: lower bound = amplitude_Jy * xmin_scale
    xmax_scale: Optional[float] = None      # deprecated: upper bound = amplitude_Jy * xmax_scale

@dataclass
class LogNormalAmp:
    sigma: float

@dataclass
class UniformAmp:
    A_min_Jy: Optional[float] = None        # A ~ U(A_min_Jy, A_max_Jy)
    A_max_Jy: Optional[float] = None
    low_scale: Optional[float] = None       # deprecated: lower bound = |amplitude_Jy| * low_scale
    high_scale: Optional[float] = None      # deprecated: upper bound = |amplitude_Jy| * high_scale

@dataclass
class AmplitudeDistribution:
    type: Literal["normal", "lognormal", "powerlaw", "uniform"]
    powerlaw: Optional[PowerLawAmp] = None
    lognormal: Optional[LogNormalAmp] = None
    uniform: Optional[UniformAmp] = None

### MICROSHOT SCATTER ###
@dataclass
class MicroshotScatter:
    t0_sigma_ms: float = 0.0
    width_sigma_ms: float = 0.0
    amplitude_sigma: float = 0.0
    spectral_index_sigma: float = 0.0
    tau_sigma_ms: float = 0.0
    dm_sigma: float = 0.0
    rm_sigma: float = 0.0
    pa_sigma_deg: float = 0.0
    lfrac_sigma: float = 0.0
    vfrac_sigma: float = 0.0
    dpa_sigma: float = 0.0
    band_centre_sigma: float = 0.0
    band_width_sigma: float = 0.0

### MICROSHOT POPULATION ###
@dataclass
class Microshots:
    N: int
    width_frac_low: float
    width_frac_high: float

### GAUSSIAN COMPONENTS ###
@dataclass
class GaussianComponent:
    t0_ms: float
    width_ms: float
    amplitude_Jy: float
    spectral_index: float
    tau_ms: float
    dm: float
    rm: float
    pa_deg: float
    lfrac: float
    vfrac: float
    dpa_deg_per_ms: float
    band_centre_MHz: float
    band_width_MHz: float

    microshots: Microshots
    microshot_scatter: MicroshotScatter
    amplitude_distribution: AmplitudeDistribution

### FOLD CONFIG ###
@dataclass
class Fold:
    nfold: int = 10

### EMISSION MODEL ###
@dataclass
class Emission:
    model: Literal["psn", "fold", "efield"]
    components: List[GaussianComponent]
    rvm_swing: RVMSwing = field(default_factory=RVMSwing)
    fold: Fold = field(default_factory=Fold)

### SWEEP CONFIG ###
@dataclass
class SweepParameter:
    component: int
    name: str
    start: float
    stop: float
    step: float
    log_steps: Optional[int] = None

@dataclass
class Sweep:
    enable: bool
    mode: Literal["none", "mean", "sd"]
    parameter: SweepParameter

@dataclass
class Analysis:
    sweep: Sweep
    buffer_fraction: float = 1.0


### TOP-LEVEL GROUPS ###
@dataclass
class Simulation:
    grid: SimulationGrid


@dataclass
class Observation:
    sefd: float = 0.0
    target_snr: Optional[float] = None
    baseline_correct: Optional[str] = None


@dataclass
class Numerics:
    n_cpus: int = 1
    nseed: int = 1


@dataclass
class Output:
    write: bool = False
    directory: str = "simfrbs"


@dataclass
class FiresConfig:
    meta: Meta
    simulation: Simulation
    propagation: Propagation
    emission: Emission
    analysis: Analysis
    observation: Observation = field(default_factory=Observation)
    numerics: Numerics = field(default_factory=Numerics)
    output: Output = field(default_factory=Output)


def _require(section: Dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ValueError(f"Missing required key '{where}.{key}' in fires.toml")
    return section[key]


def _as_component_list(raw_components: Any) -> List[Dict[str, Any]]:
    if isinstance(raw_components, list):
        return raw_components
    if isinstance(raw_components, dict):
        return [raw_components]
    raise ValueError("'emission.components' must be a table or array of tables")


def _parse_optional_positive_float(value: Any) -> Optional[float]:
    """Return positive float value, or None for disabled/invalid entries."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().lower() in {"none", "null", "false", "off", "0"}:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if (v > 0) else None


def _as_bool(value: Any, default: bool = False) -> bool:
    """Parse booleans robustly, including string and numeric inputs."""
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "on"}:
            return True
        if v in {"0", "false", "no", "off", "none", "null", ""}:
            return False
    return bool(value)

def _parse_optional_positive_int(value: Any) -> Optional[int]:
    """Return positive int value, or None for disabled/invalid entries."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().lower() in {"none", "null", "false", "off", "0"}:
        return None
    try:
        v = int(value)
    except (TypeError, ValueError):
        return None
    return v if (v > 0) else None


def _parse_chain(prop_raw: Dict[str, Any]) -> Optional[Chain]:
    """Parse the optional [propagation.chain] ordered list of screens.

    Each step is an inline table with ``type`` either ``"scatter"`` or ``"rm"``:

    .. code-block:: toml

        [propagation.chain]
        steps = [
            { type = "scatter", screen = "thin",  index = -4.0, tau_ms = 1.0 },
            { type = "rm",      RM = 100.0 },
            { type = "scatter", screen = "thick", index = -3.2, tau_ms = 0.5 },
        ]

    Returns None when ``[propagation.chain]`` is absent or empty, in which case the
    legacy ``scattering`` / ``rm`` sections are used.
    """
    chain_raw = prop_raw.get("chain")
    if not isinstance(chain_raw, dict):
        return None
    steps_raw = chain_raw.get("steps", [])
    if not isinstance(steps_raw, list) or len(steps_raw) == 0:
        return None

    steps: List[ChainStep] = []
    for idx, stp in enumerate(steps_raw):
        where = f"propagation.chain.steps[{idx}]"
        if not isinstance(stp, dict):
            raise ValueError(f"'{where}' must be an inline table")
        stype = str(stp.get("type", "")).strip().lower()
        if stype == "scatter":
            steps.append(ChainStep(
                type="scatter",
                screen=str(stp.get("screen", "thin")),
                index=float(stp.get("index", -4.0)),
                tau_ms=float(_require(stp, "tau_ms", where)),
                drm_dt=float(stp.get("drm_dt", 0.0)),
            ))
        elif stype == "rm":
            steps.append(ChainStep(
                type="rm",
                RM=float(_require(stp, "RM", where)),
                sigma_RM=float(stp.get("sigma_RM", 0.0)),
            ))
        else:
            raise ValueError(f"'{where}' has unknown type '{stype}': choose 'scatter' or 'rm'")
    return Chain(steps=steps)

def _amp_bounds(tbl, where, legacy):
    """
    Amplitude bounds of a power-law or uniform table: A_min_Jy and A_max_Jy (Jy), or the deprecated
    pair of multiples of amplitude_Jy named in legacy. Exactly one form must be given.
    """
    has_abs = tbl.get("A_min_Jy") is not None or tbl.get("A_max_Jy") is not None
    has_legacy = any(tbl.get(k) is not None for k in legacy)
    if has_abs and has_legacy:
        raise ValueError(f"{where}: give A_min_Jy/A_max_Jy or the deprecated {legacy[0]}/{legacy[1]}, not both")
    if has_legacy:
        warnings.warn(f"{where}: {legacy[0]}/{legacy[1]} are deprecated; give the bounds in Jy as "
                      "A_min_Jy/A_max_Jy", DeprecationWarning, stacklevel=3)
        return {legacy[0]: float(_require(tbl, legacy[0], where)), legacy[1]: float(_require(tbl, legacy[1], where))}
    lo, hi = float(_require(tbl, "A_min_Jy", where)), float(_require(tbl, "A_max_Jy", where))
    if not (0.0 <= lo < hi):
        raise ValueError(f"{where}: need 0 <= A_min_Jy < A_max_Jy, got {lo}, {hi}")
    return {"A_min_Jy": lo, "A_max_Jy": hi}


def parse_fires_config(raw: Dict[str, Any]) -> FiresConfig:
    """Parse raw fires.toml dictionary into a strongly typed FiresConfig."""
    if not isinstance(raw, dict):
        raise ValueError("fires.toml root must be a TOML table")

    meta_raw = raw.get("meta", {})
    meta = Meta(
        name=str(meta_raw.get("name", "run")),
        seed=meta_raw.get("seed", None),
        version=int(meta_raw.get("version", 1)),
    )

    sim_raw = _require(raw, "simulation", "root")
    grid_raw = _require(sim_raw, "grid", "simulation")
    sim = Simulation(
        grid=SimulationGrid(
            f_start_MHz=float(_require(grid_raw, "f_start_MHz", "simulation.grid")),
            f_end_MHz=float(_require(grid_raw, "f_end_MHz", "simulation.grid")),
            df_MHz=float(_require(grid_raw, "df_MHz", "simulation.grid")),
            t_start_ms=float(_require(grid_raw, "t_start_ms", "simulation.grid")),
            t_end_ms=float(_require(grid_raw, "t_end_ms", "simulation.grid")),
            dt_ms=float(_require(grid_raw, "dt_ms", "simulation.grid")),
            reference_freq_MHz=float(_require(grid_raw, "reference_freq_MHz", "simulation.grid")),
        )
    )

    prop_raw = _require(raw, "propagation", "root")
    sc_raw = _require(prop_raw, "scattering", "propagation")
    rm_raw = _require(prop_raw, "rm", "propagation")
    scint_raw = _require(prop_raw, "scintillation", "propagation")
    propagation = Propagation(
        scattering=Scattering(index=float(_require(sc_raw, "index", "propagation.scattering")),
                            screen=str(sc_raw.get("screen", "thin")),
                            drm_dt=float(sc_raw.get("drm_dt", 0.0))),
        RM=RM(
            RM=float(_require(rm_raw, "RM", "propagation.rm")),
            order=str(_require(rm_raw, "order", "propagation.rm")),
            sigma_RM=float(rm_raw.get("sigma_RM", 0.0)),
        ),
        scintillation=Scintillation(
            enable=_as_bool(scint_raw.get("enable", True), default=True),
            timescale_s=float(scint_raw.get("timescale_s", 300.0)),
            bandwidth_Hz=float(scint_raw.get("bandwidth_Hz", 1.5e6)),
            derive_from_tau=_as_bool(scint_raw.get("derive_from_tau", False), default=False),
            N_images=int(scint_raw.get("N_images", 5000)),
            theta_extent=float(scint_raw.get("theta_extent", 3.0)),
            return_field=_as_bool(scint_raw.get("return_field", False), default=False),
        ),
        chain=_parse_chain(prop_raw),
        derotate=Derotate(
            enable=_as_bool(prop_raw.get("derotate", {}).get("enable", True), default=True),
        ),
    )

    em_raw = _require(raw, "emission", "root")
    raw_components = _as_component_list(_require(em_raw, "components", "emission"))
    components: List[GaussianComponent] = []
    rvm_raw = em_raw.get("rvm_swing", {})
    for idx, comp in enumerate(raw_components):
        where = f"emission.components[{idx}]"
        micro_raw = _require(comp, "microshots", where)
        scatter_raw = comp.get("microshot_scatter", {})
        amp_raw = _require(comp, "amplitude_distribution", where)
        for _key, _meaning in (("t0_sigma_ms", "arrival times are drawn from the envelope (t0_ms, width_ms)"),
                               ("width_sigma_ms", "widths are drawn uniformly in width_frac_low..width_frac_high")):
            if float(scatter_raw.get(_key, 0.0) or 0.0) != 0.0:
                warnings.warn(f"{where}.microshot_scatter.{_key} is deprecated and has no effect: {_meaning}",
                              DeprecationWarning, stacklevel=2)

        amp_dist = AmplitudeDistribution(type=str(_require(amp_raw, "type", f"{where}.amplitude_distribution")).lower())
        if isinstance(amp_raw.get("powerlaw"), dict):
            pw = amp_raw["powerlaw"]
            amp_dist.powerlaw = PowerLawAmp(alpha=float(_require(pw, "alpha", f"{where}.amplitude_distribution.powerlaw")),
                                            **_amp_bounds(pw, f"{where}.amplitude_distribution.powerlaw",
                                                          ("xmin_scale", "xmax_scale")))
            if amp_dist.powerlaw.A_min_Jy is not None and amp_dist.powerlaw.A_min_Jy <= 0.0:
                raise ValueError(f"{where}.amplitude_distribution.powerlaw: A_min_Jy must be > 0")
        if isinstance(amp_raw.get("lognormal"), dict):
            ln = amp_raw["lognormal"]
            amp_dist.lognormal = LogNormalAmp(sigma=float(_require(ln, "sigma", f"{where}.amplitude_distribution.lognormal")))
        if isinstance(amp_raw.get("uniform"), dict):
            uu = amp_raw["uniform"]
            amp_dist.uniform = UniformAmp(**_amp_bounds(uu, f"{where}.amplitude_distribution.uniform",
                                                         ("low_scale", "high_scale")))

        components.append(
            GaussianComponent(
                t0_ms=float(_require(comp, "t0_ms", where)),
                width_ms=float(_require(comp, "width_ms", where)),
                amplitude_Jy=float(_require(comp, "amplitude_Jy", where)),
                spectral_index=float(_require(comp, "spectral_index", where)),
                tau_ms=float(_require(comp, "tau_ms", where)),
                dm=float(_require(comp, "dm", where)),
                rm=float(_require(comp, "rm", where)),
                pa_deg=float(_require(comp, "pa_deg", where)),
                lfrac=float(_require(comp, "lfrac", where)),
                vfrac=float(_require(comp, "vfrac", where)),
                dpa_deg_per_ms=float(_require(comp, "dpa_deg_per_ms", where)),
                band_centre_MHz=float(_require(comp, "band_centre_MHz", where)),
                band_width_MHz=float(_require(comp, "band_width_MHz", where)),
                microshots=Microshots(
                    N=int(_require(micro_raw, "N", f"{where}.microshots")),
                    width_frac_low=float(_require(micro_raw, "width_frac_low", f"{where}.microshots")),
                    width_frac_high=float(_require(micro_raw, "width_frac_high", f"{where}.microshots")),
                ),
                microshot_scatter=MicroshotScatter(
                    t0_sigma_ms=float(scatter_raw.get("t0_sigma_ms", 0.0)),
                    width_sigma_ms=float(scatter_raw.get("width_sigma_ms", 0.0)),
                    amplitude_sigma=float(scatter_raw.get("amplitude_sigma", 0.0)),
                    spectral_index_sigma=float(scatter_raw.get("spectral_index_sigma", 0.0)),
                    tau_sigma_ms=float(scatter_raw.get("tau_sigma_ms", 0.0)),
                    dm_sigma=float(scatter_raw.get("dm_sigma", 0.0)),
                    rm_sigma=float(scatter_raw.get("rm_sigma", 0.0)),
                    pa_sigma_deg=float(scatter_raw.get("pa_sigma_deg", 0.0)),
                    lfrac_sigma=float(scatter_raw.get("lfrac_sigma", 0.0)),
                    vfrac_sigma=float(scatter_raw.get("vfrac_sigma", 0.0)),
                    dpa_sigma=float(scatter_raw.get("dpa_sigma", 0.0)),
                    band_centre_sigma=float(scatter_raw.get("band_centre_sigma", 0.0)),
                    band_width_sigma=float(scatter_raw.get("band_width_sigma", 0.0)),
                ),
                amplitude_distribution=amp_dist,
            )
        )

    fold_raw = em_raw.get("fold", {})
    emission = Emission(
        model=str(_require(em_raw, "model", "emission")),
        components=components,
        rvm_swing=RVMSwing(
            enable=_as_bool(rvm_raw.get("enable", False), default=False),
            alpha_deg=float(rvm_raw.get("alpha_deg", 45.0)),
            beta_deg=float(rvm_raw.get("beta_deg", 5.0)),
            period_ms=float(rvm_raw.get("period_ms", 1.0)),
            phase0_ms=float(rvm_raw.get("phase0_ms", 0.0)),
            psi0_deg=float(rvm_raw.get("psi0_deg", 0.0)),
        ),
        fold=Fold(
            nfold=int(fold_raw.get("nfold", 10)),
        ),
    )

    an_raw = _require(raw, "analysis", "root")
    sweep_raw = _require(an_raw, "sweep", "analysis")
    sweep_param_raw = _require(sweep_raw, "parameter", "analysis.sweep")
    # Build Analysis and include optional buffer_fraction (preferred location).
    analysis = Analysis(
        sweep=Sweep(
            enable=_as_bool(_require(sweep_raw, "enable", "analysis.sweep"), default=False),
            mode=str(_require(sweep_raw, "mode", "analysis.sweep")),
            parameter=SweepParameter(
                component=int(_require(sweep_param_raw, "component", "analysis.sweep.parameter")),
                name=str(_require(sweep_param_raw, "name", "analysis.sweep.parameter")),
                start=float(_require(sweep_param_raw, "start", "analysis.sweep.parameter")),
                stop=float(_require(sweep_param_raw, "stop", "analysis.sweep.parameter")),
                step=float(_require(sweep_param_raw, "step", "analysis.sweep.parameter")),
                log_steps=_parse_optional_positive_int(sweep_param_raw.get("log_steps", None)),
            ),
        ),
        buffer_fraction=float(an_raw.get("buffer_fraction", raw.get("observation", {}).get("buffer_fraction", 1.0))),
    )

    obs_raw = raw.get("observation", {})
    observation = Observation(
        sefd=float(obs_raw.get("sefd", 0.0)),
        target_snr=_parse_optional_positive_float(obs_raw.get("target_snr", None)),
        baseline_correct=(
            obs_raw.get("baseline_correct", None)
            if str(obs_raw.get("baseline_correct", None)).strip().lower() not in ("false", "none", "null")
            else None
        ),
    )

    num_raw = raw.get("numerics", {})
    numerics = Numerics(
        n_cpus=int(num_raw.get("n_cpus", 1)),
        nseed=int(num_raw.get("nseed", 1)),
    )

    out_raw = raw.get("output", {})
    # 'mode' field is deprecated/unused and removed from schema; ignore if present
    output = Output(
        write=_as_bool(out_raw.get("write", False), default=False),
        directory=str(out_raw.get("directory", "simfrbs")),
    )

    return FiresConfig(
        meta=meta,
        simulation=sim,
        propagation=propagation,
        emission=emission,
        analysis=analysis,
        observation=observation,
        numerics=numerics,
        output=output,
    )    