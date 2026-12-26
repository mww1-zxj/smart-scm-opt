"""策略回测 + 蒙特卡洛多情景仿真（全部为仿真回测，非真实经营结果）。

三组对照（同一情景、同一 rep 用同种子配对，需求与交期随机流一致）：
  1. ``固定21天``：周复核、订至 21 天历史均量，不分 ABC、无安全库存。
  2. ``历史均值+优化策略``：周复核、订至 S = mu*(L_est+R)+SS，
     SS = Z*sqrt((L_est+R)*sigma^2 + mu^2*sigma_L_est^2)（周期复核
     保护期 L+R 口径，与 inventory.safety_stock 同公式），Z 按 ABC 分档；
     mu/sigma 用复核时点之前 90 天已实现需求估计。
  3. ``HGB滚动预测+优化策略``：同上订至水平公式，但 mu 换成 HGB 对未来
     (L_est+R) 期累计需求的精确分数天口径（逐日预测求和 + 分数天插值，
     再除以 L_est+R；不是 30 天均值、也不是 ceil(L_est)+R 天均值），
     sigma 换成 HGB 残差 sigma（见下）。

无未来信息泄漏 / 无上帝视角（评审 C1-C4）：
  - 决策时点为复核日清晨（当日需求发生之前），只能用复核日之前的数据。
  - C3 情景需求窗口随时间更新：维护「已实现需求」拼接矩阵
    observed = [回测前历史需求 | 本情景本 rep 已实现需求]，mu/sigma、
    呆滞判定、HGB 训练/特征都按当前时点从 observed 切片，
    不再固定用原始历史序列（旧版在需求+20%/促销情景下估计量不随情景走）。
  - C2 交期拆两套：真实交期 = 基准交期 x 情景 lead_mult（仅用于排到货，
    决策不可见）；策略估计交期初始 = 基准交期（未缩放），之后仅按本路径
    实际到货记录滑动更新（带先验伪计数的递推均值/方差）。交期延迟情景下
    策略要等真实到货变慢后才逐步学到，不再一开始就知道延迟。
  - C1 HGB 滚动训练：复核周期 7 天（cfg review_period_days），模型每
    28 天重训一次（cfg inventory.hgb_retrain_days 可调），两次重训之间
    模型不变、但预测特征（mean7/28/90 等）用当前时点 observed 更新。
    每次训练的样本目标日严格 <= 训练原点 < 复核日：训练原点取
    origin = 复核日-1，训练样本 (origin_i, h) 满足 origin_i + h <= origin。
    未来促销/折扣不读真实未来值，用 364 天前同期计划作代理（与
    models.final_forecast 的促销计划代理口径一致），未来日期仅为日历。
    残差 sigma：训练原点中最后一个留作验证（不进训练），用其
    H 步预测残差逐序列估计，并向「全局残差变异系数 x 本序列量级」
    收缩（不能向跨序列池化绝对 sigma 收缩：池化值含序列间量级差，
    会给低量级序列强加过高 sigma 地板，实测曾把安全库存金额抬高
    约三成），再以 sqrt(mu) 为泊松下限。
    为控制耗时，训练样本原点步长默认 28 天（cfg
    inventory.hgb_train_origin_step 可调）、训练步长上限
    H = ceil(最大基准交期)+复核周期；t=0 的模型只用回测前历史，
    各情景/rep 完全相同，run_backtest 只训一次并共享（不跨路径泄漏：
    该模型不含任何情景已实现数据）。回测内 HGB 损失变体与部署选优
    同口径：run_backtest(hgb_variant=...) 由流水线传入
    rolling_validation 选出的变体（本版为 Poisson），缺省读 cfg
    inventory.hgb_variant、再缺省 poisson；旧版回测用单平方损失、
    与部署 Poisson 口径不一致（评审 P2 已修正）。max_iter=250
    （cfg inventory.hgb_max_iter，部署点预测为 400，迭代数差异为
    耗时约束、已标注；损失函数口径一致）。cfg
    inventory.hgb_ensemble=true 仍可切回平方+绝对集成作对照。
    训练/预测以
    threadpool_limits(1) 包裹：本机 1.5 CPU 配额下 OpenMP 多线程
    争抢实测慢一个数量级（>110s vs 8s），cfg inventory.hgb_threads 可调。

情景：基准 / 需求+20% / 交期延迟+50% / 促销surge（促销日需求+40%）。
每情景蒙特卡洛重复次数读 cfg inventory.monte_carlo_reps
（需求泊松重抽 + 交期随机），三策略同种子配对比较。
ABC 分档仅用回测开始前历史（demand[:, :start] x unit_cost 年化累计
70%/90%）：run_backtest 无论传入什么 abc_xyz 都内部重算，传入值被忽略，
杜绝服务水平分档用到回测期信息。
初始化继承回测开始前一日的在手库存与在途订单（sales 的 on_hand /
pipeline 快照；旧版只继承在手、丢弃在途，评审 P2 已修正）。在途
只有总量、无逐单到货日，按「剩余交期在 [0, L) 内均匀」假设拆成
逐日等额批次到货（L 为基准交期均值），到货时按名义交期更新交期
估计，不引入额外信息。
公平性对照：run_fairness_sweep 在基准情景扫描安全库存倍数
（历史/HGB 两策略同倍数网格、同种子配对），iso_compare 在扫描曲线
上插值给出同满足率下库存差与同库存下满足率差，避免只报单点
tradeoff 就下优劣结论。
指标：fill_rate 满足率、fill_rate_a A 类需求满足率、
fill_rate_value 金额加权满足率（sold 金额/需求金额）、
stockout_series_days 缺货序列天数、
avg_inventory 平均库存金额、turnover_days 周转天数、
obsolete_share 呆滞金额占比（日均覆盖>90天库存金额/日均库存金额）、
lost_sales 损失销量、orders 订货次数。返回值为各 rep 均值。
"""
from __future__ import annotations

import copy
import logging
import math

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .inventory import z_value
from .models import (PROMO_PROXY_LAG, SeriesData, build_samples,
                     fit_hgb_variant, predict_variant)

log = logging.getLogger(__name__)

SCENARIOS = {
    "基准": {"demand_mult": 1.0, "lead_mult": 1.0, "promo_mult": 1.0},
    "需求+20%": {"demand_mult": 1.2, "lead_mult": 1.0, "promo_mult": 1.0},
    "交期延迟+50%": {"demand_mult": 1.0, "lead_mult": 1.5, "promo_mult": 1.0},
    "促销surge": {"demand_mult": 1.0, "lead_mult": 1.0, "promo_mult": 1.4},
}

STRATEGY_FIXED = "固定21天"
STRATEGY_HIST = "历史均值+优化策略"
STRATEGY_HGB = "HGB滚动预测+优化策略"
STRATEGIES = [STRATEGY_FIXED, STRATEGY_HIST, STRATEGY_HGB]

METRIC_COLS = ["fill_rate", "fill_rate_a", "fill_rate_value",
               "stockout_series_days", "avg_inventory",
               "turnover_days", "obsolete_share", "lost_sales", "orders"]

# 估计交期先验伪计数：相当于先验里已有这么多次基准交期到货记录，
# 实际到货逐次稀释先验（约 4 次到货后估计权重过半来自真实记录）。
_LEAD_PRIOR_WEIGHT = 4.0
# 残差 sigma 向全局收缩的伪计数（逐序列验证残差只有 H 个，噪声大）。
_SIGMA_SHRINK_K = 10.0


class _LeadEstimator:
    """策略侧交期估计：初始=基准交期，仅按实际到货记录递推更新（C2）。"""

    def __init__(self, base_mean: np.ndarray, base_std: np.ndarray):
        self.count = np.full(len(base_mean), _LEAD_PRIOR_WEIGHT)
        self.mean = base_mean.astype(float).copy()
        self.m2 = _LEAD_PRIOR_WEIGHT * np.square(base_std.astype(float))

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.m2 / np.maximum(self.count, 1e-9), 0.0))

    def observe(self, mask: np.ndarray, realized_lead: float) -> None:
        """一批同日到货（同一 realized_lead）逐序列 Welford 更新。"""
        if not mask.any():
            return
        n = self.count[mask] + 1.0
        delta = realized_lead - self.mean[mask]
        self.mean[mask] += delta / n
        self.m2[mask] += delta * (realized_lead - self.mean[mask])
        self.count[mask] = n


def _observed_sd(sd: SeriesData, observed: np.ndarray, origin: int) -> SeriesData:
    """把 observed[:origin+1] 包装成 SeriesData 视图供 build_samples 用。

    promo/discount 只保留 <=origin 的部分；未来步的促销由调用方以
    364 天前同期代理传入，杜绝读真实未来促销（C4）。
    """
    view = copy.copy(sd)
    view.demand = observed[:, :origin + 1]
    view.promo = sd.promo[:, :origin + 1]
    view.discount = sd.discount[:, :origin + 1]
    view.dates = sd.dates[:origin + 1]
    view.n_days = origin + 1
    return view


def _resolve_variant(cfg: dict, hgb_variant: str | None = None) -> str:
    """回测 HGB 变体：显式参数 > cfg inventory.hgb_variant >
    cfg inventory.hgb_ensemble=true（旧对照开关）> poisson（部署口径）。"""
    inv = cfg.get("inventory", {})
    variant = hgb_variant or inv.get("hgb_variant")
    if variant is None and inv.get("hgb_ensemble"):
        variant = "ensemble"
    return variant or "poisson"


def _predict_hgb(models, X: np.ndarray, variant: str = "poisson") -> np.ndarray:
    return predict_variant(models, X, variant)


def _residual_sigma(resid: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """逐序列残差 sigma：向全局残差变异系数（相对量级）收缩。

    resid/actual 均为 [步长, 序列]。旧口径向跨序列池化绝对 sigma 收缩：
    池化标准差混入序列间均值差（本项目 49.3，远高于逐序列残差 sigma
    均值 29.1），收缩后每条序列被强加约 29.4 的 sigma 地板，B/C 类
    sigma 被抬高 60%+，安全库存随之虚高——这是估计口径 bug，不是
    「预测更保守」的取舍。现先算全局残差 CV = sqrt(mean((resid/量级)^2))，
    先验 sigma_i0 = CV x 本序列量级，再按伪计数收缩方差。
    """
    resid = np.asarray(resid, dtype=float)
    horizon = resid.shape[0]
    sigma_i = resid.std(axis=0)
    scale = np.maximum(np.asarray(actual, dtype=float).mean(axis=0), 1.0)
    cv_global = float(np.sqrt(np.mean((resid / scale) ** 2)))
    prior = cv_global * scale
    return np.sqrt((horizon * sigma_i ** 2 + _SIGMA_SHRINK_K * prior ** 2)
                   / (horizon + _SIGMA_SHRINK_K))


def _train_hgb(sd: SeriesData, observed: np.ndarray, origin: int,
               horizon: int, cfg: dict, variant: str = "poisson") -> dict | None:
    """在 origin（复核日前一天）时点训练 HGB；数据不足返回 None 走均值兜底。

    训练样本目标日 <= origin < 复核日（C1/C4）。最后一个训练原点留作
    残差 sigma 验证，不参与拟合。
    """
    inv = cfg.get("inventory", {})
    fc = cfg.get("forecast", {})
    step = int(inv.get("hgb_train_origin_step", 28))
    min_history = int(fc.get("min_history", 120))
    # 小样本（测试/短历史）时放宽 min_history，但至少留 28 天特征窗口
    min_history = min(min_history, max(28, origin - horizon - step))
    origins = list(range(min_history, origin - horizon + 1, step))
    if len(origins) < 3:
        return None
    train_origins, val_origin = origins[:-1], origins[-1]
    view = _observed_sd(sd, observed, origin)
    Xtr, ytr, _ = build_samples(view, train_origins, horizon)
    Xva, yva, _ = build_samples(view, [val_origin], horizon)
    with threadpool_limits(limits=int(inv.get("hgb_threads", 1))):
        # 损失变体与部署选优同口径（默认 Poisson），max_iter 250 为耗时约束
        models = fit_hgb_variant(Xtr, ytr, variant,
                                 max_iter=int(inv.get("hgb_max_iter", 250)))
        # 残差 sigma：验证原点 H 步预测残差，逐序列 + 向相对量级先验收缩
        resid = (_predict_hgb(models, Xva, variant) - yva).reshape(horizon, -1)
    sigma = _residual_sigma(resid, yva.reshape(horizon, -1))
    return {"models": models, "variant": variant, "sigma_resid": sigma, "horizon": horizon,
            "threads": int(inv.get("hgb_threads", 1)),
            "train_origin": origin,
            "max_train_target": int(max(train_origins) + horizon),
            "val_origin": int(val_origin)}


def _hgb_forecast_mu(sd: SeriesData, observed: np.ndarray, origin: int,
                     trained: dict, lead_est: np.ndarray, review: int) -> np.ndarray:
    """用已训模型在 origin 时点预测，返回逐序列未来 (L_est+R) 期日均需求。"""
    horizon = trained["horizon"]
    view = _observed_sd(sd, observed, origin)
    # 未来促销/折扣代理：364 天前同期（与 models 训练/验证同口径），
    # 不足则 0；不读真实未来促销
    lag = origin + 1 - PROMO_PROXY_LAG
    if lag >= 0:
        future_promo = sd.promo[:, lag:lag + horizon]
        future_disc = sd.discount[:, lag:lag + horizon]
        if future_promo.shape[1] < horizon:
            pad = horizon - future_promo.shape[1]
            future_promo = np.pad(future_promo, ((0, 0), (0, pad)))
            future_disc = np.pad(future_disc, ((0, 0), (0, pad)))
    else:
        future_promo = np.zeros((len(sd.series), horizon))
        future_disc = np.zeros((len(sd.series), horizon))
    future_dates = pd.date_range(sd.dates[origin] + pd.Timedelta(days=1),
                                 periods=horizon, freq="D")
    Xf, _, _ = build_samples(view, [origin], horizon,
                             future_promo, future_disc, future_dates)
    with threadpool_limits(limits=trained.get("threads", 1)):
        pred = _predict_hgb(trained["models"], Xf,
                            trained.get("variant", "poisson")).reshape(horizon, -1).T  # [序列, 步]
    return _mu_from_pred(pred, lead_est, review)


def _mu_from_pred(pred: np.ndarray, lead_est: np.ndarray, review: int) -> np.ndarray:
    """逐日预测 -> (L_est+R) 期日均需求 mu（精确分数天累计口径）。

    demand_LR = sum_{h=1..floor(L+R)} pred_h + frac * pred_{floor(L+R)+1}，
    mu = demand_LR / (L+R)，故 target 的 mu 分量 mu*(L+R) 恰等于未来
    L+R 天逐日预测累计需求。旧口径取前 ceil(L_est)+R 天预测均值再乘
    (L_est+R)：分母多算 ceil(L)-L 天、且把更远一天的预测等权纳入，
    预测随步长变化时与逐日求和不一致（预测恒定时两者相同）。
    若 L_est+R 超出预测 horizon（交期估计被实际到货拉高时可能），
    超出部分按最后一步预测外推，不截断累计天数。
    """
    pred = np.asarray(pred, dtype=float)
    total = np.asarray(lead_est, dtype=float) + float(review)  # [序列]
    horizon = pred.shape[1]
    h = np.arange(horizon)  # 第 h+1 天对应区间 [h, h+1)
    weights = np.clip(total[:, None] - h[None, :], 0.0, 1.0)
    demand_lr = (pred * weights).sum(axis=1)
    excess = np.maximum(total - horizon, 0.0)
    if excess.any():
        demand_lr = demand_lr + excess * pred[:, -1]
    return np.maximum(demand_lr / np.maximum(total, 1e-9), 0.0)


def _initial_pipeline_schedule(initial_pipeline: np.ndarray,
                               lead_mean: np.ndarray) -> dict[int, list[tuple[int, np.ndarray]]]:
    """把回测开始前在途总量拆成逐日到货批次。

    快照只有在途总量、无逐单到货日。假设在途订单的剩余交期在
    [0, L) 天内均匀分布（L=基准交期均值，策略可见信息）：每条序列
    的在途量等额拆到第 0..ceil(L)-1 天到货。order_day 记为
    到货日 - round(L)，使到货时交期估计观测到的名义交期为 round(L)，
    不把拆分假设伪装成交期信息。总量守恒：各批次之和 = 在途总量。
    """
    qty = np.asarray(initial_pipeline, dtype=float)
    schedule: dict[int, list[tuple[int, np.ndarray]]] = {}
    if qty is None or not np.any(qty > 0):
        return schedule
    span = np.maximum(np.ceil(np.asarray(lead_mean, dtype=float)).astype(int), 1)
    for t in range(int(span.max())):
        active = (span > t) & (qty > 0)
        if not active.any():
            continue
        tranche = np.where(active, qty / np.maximum(span, 1), 0.0)
        # 同一批次内名义交期可能不同：按 round(L) 分组登记 order_day
        for nominal in np.unique(np.round(lead_mean[active]).astype(int)):
            mask = active & (np.round(lead_mean).astype(int) == nominal)
            if mask.any():
                schedule.setdefault(t, []).append(
                    (t - int(nominal), np.where(mask, tranche, 0.0)))
    return schedule


def _simulate(sd: SeriesData, meta: pd.DataFrame, cfg: dict, scenario: dict,
              policy: str, rng: np.random.Generator,
              initial_stock: np.ndarray | None = None,
              demand_override: np.ndarray | None = None,
              hgb_initial: dict | None = None,
              return_decisions: bool = False,
              initial_pipeline: np.ndarray | None = None,
              hgb_variant: str | None = None,
              ss_multiplier: float = 1.0,
              fixed_days: float = 21.0,
              hgb_model_cache: dict | None = None,
              cache_key=None):
    """单情景单 rep 仿真。demand_override 仅供测试注入已实现需求矩阵。

    return_decisions=True 时额外返回逐复核日决策日志（target/qty/mu/sigma/
    估计交期/训练目标日上限），供无泄漏断言测试使用。
    initial_pipeline：回测开始前在途总量（逐序列），按剩余交期均匀
    假设拆批次到货（见 _initial_pipeline_schedule）。
    ss_multiplier：安全库存倍数（公平性扫描用，1.0 为正式口径）；
    fixed_days：固定策略订至天数（扫描对照用，正式口径 21）。
    hgb_model_cache/cache_key：同一需求路径（同情景同 rep）下 HGB
    训练只依赖已实现需求、与 ss_multiplier 无关，扫描时以
    (cache_key, t) 缓存已训模型避免重复训练（不跨需求路径共享）。
    """
    inv = cfg["inventory"]
    days = int(inv["backtest_days"])
    review = int(inv["review_period_days"])
    retrain_every = int(inv.get("hgb_retrain_days", 28))
    start = sd.n_days - days
    if start < 1:
        raise ValueError(f"backtest_days={days} 须小于总天数 {sd.n_days}（需留历史窗口）")

    # ---- 真实世界（决策不可见）：情景缩放后的需求均值与真实交期（C2）----
    if demand_override is not None:
        demand = np.asarray(demand_override, dtype=float)
        assert demand.shape == (len(sd.series), days)
    else:
        base_demand = sd.demand[:, start:] * scenario["demand_mult"]
        base_demand = base_demand * np.where(sd.promo[:, start:] > 0,
                                             scenario["promo_mult"], 1.0)
        demand = rng.poisson(np.maximum(base_demand, 0)).astype(float)
    lead_mean_true = meta["lead_time_mean"].values * scenario["lead_mult"]
    lead_std_true = meta["lead_time_std"].values * scenario["lead_mult"]

    cost = meta["unit_cost"].values.astype(float)
    moq = meta["moq"].values.astype(float)
    pack = meta["pack_size"].values.astype(float)
    z = np.array([z_value(inv["service_level"][a]) for a in meta["abc"]])

    # ---- 策略可见状态 ----
    # C3：observed = 历史 + 本情景已实现需求，随天推进逐列填入
    observed = np.zeros((len(sd.series), start + days))
    observed[:, :start] = sd.demand[:, :start]
    lead_est = _LeadEstimator(meta["lead_time_mean"].values.astype(float),
                              meta["lead_time_std"].values.astype(float))
    mu0 = observed[:, max(0, start - 90):start].mean(1)
    stock = initial_stock.copy() if initial_stock is not None else mu0 * 14
    # pipeline: 到货日 -> [(下单日, qty 向量)]，到货时才更新估计交期；
    # 初始化继承回测前在途订单（拆批次到货，见 helper 假设说明）
    pipeline: dict[int, list[tuple[int, np.ndarray]]] = (
        _initial_pipeline_schedule(initial_pipeline,
                                   meta["lead_time_mean"].values.astype(float))
        if initial_pipeline is not None else {})
    hgb_horizon = int(math.ceil(meta["lead_time_mean"].max())) + review
    trained: dict | None = hgb_initial
    last_train_t: int | None = 0 if hgb_initial is not None else None

    sold_total = lost_total = stockout_days = orders = 0.0
    inv_value_sum = sold_value_total = obsolete_value_sum = 0.0
    is_a = (meta["abc"].values == "A")
    sold_a_total = demand_a_total = demand_value_total = 0.0
    decisions: list[dict] = []

    for t in range(days):
        # 1) 到货：真实交期已实现，此刻起策略才可观测（C2）
        for order_day, qty in pipeline.pop(t, []):
            stock = stock + qty
            lead_est.observe(qty > 0, float(t - order_day))
        # 2) 复核日清晨决策：只用 observed[:, :start+t]（复核日之前）（C4）
        if t % review == 0 and t + review < days:
            hist = observed[:, max(0, start + t - 90):start + t]
            mu_hist = hist.mean(1)
            sigma_hist = hist.std(1)
            in_pipeline = sum((q for lst in pipeline.values() for _, q in lst),
                              np.zeros(len(sd.series)))
            position = stock + in_pipeline
            max_train_target = None
            if policy == STRATEGY_FIXED:
                mu, sigma = mu_hist, sigma_hist
                ss = np.zeros(len(sd.series))
                target = mu * fixed_days
            elif policy == STRATEGY_HIST:
                mu, sigma = mu_hist, sigma_hist
                # 保护期 L+R 安全库存（与 inventory.safety_stock 同公式）
                ss = ss_multiplier * z * np.sqrt(
                    (lead_est.mean + review) * sigma ** 2
                    + mu ** 2 * lead_est.std ** 2)
                target = mu * (lead_est.mean + review) + ss
            elif policy == STRATEGY_HGB:
                origin = start + t - 1  # 严格早于复核日 start+t
                need_retrain = trained is None or (
                    last_train_t is not None and t - last_train_t >= retrain_every
                    and t + retrain_every <= days)
                if need_retrain:
                    variant = _resolve_variant(cfg, hgb_variant)
                    cache_id = (cache_key, t) if hgb_model_cache is not None else None
                    if cache_id is not None and cache_id in hgb_model_cache:
                        new = hgb_model_cache[cache_id]
                    else:
                        new = _train_hgb(sd, observed, origin, hgb_horizon, cfg,
                                         variant=variant)
                        if cache_id is not None and new is not None:
                            hgb_model_cache[cache_id] = new
                    if new is not None:
                        trained, last_train_t = new, t
                if trained is not None:
                    mu = _hgb_forecast_mu(sd, observed, origin, trained,
                                          lead_est.mean, review)
                    sigma = np.maximum(trained["sigma_resid"], np.sqrt(np.maximum(mu, 0.0)))
                    max_train_target = trained["max_train_target"]
                else:  # 历史太短训不出模型：退化为历史均值（日志可查）
                    mu, sigma = mu_hist, sigma_hist
                ss = ss_multiplier * z * np.sqrt(
                    (lead_est.mean + review) * sigma ** 2
                    + mu ** 2 * lead_est.std ** 2)
                target = mu * (lead_est.mean + review) + ss
            else:
                raise ValueError(f"未知策略: {policy}")
            raw = np.maximum(target - position, 0)
            qty = np.ceil(raw / pack) * pack
            qty = np.where((qty > 0) & (qty < moq), np.ceil(moq / pack) * pack, qty)
            orders += int((qty > 0).sum())
            if return_decisions:
                decisions.append({
                    "t": t, "review_day": start + t, "target": target.copy(),
                    "qty": qty.copy(), "mu": np.asarray(mu).copy(),
                    "sigma": np.asarray(sigma).copy(),
                    "lead_est_mean": lead_est.mean.copy(),
                    "lead_est_std": lead_est.std.copy(),
                    "max_train_target": max_train_target,
                    "hgb_variant": (trained.get("variant")
                                    if policy == STRATEGY_HGB and trained else None),
                    # 诊断分解：target = mu_component + safety_stock
                    # （hist/HGB 的 mu_component = mu*(L_est+R)，固定策略 = mu*21）
                    "mu_hist": mu_hist.copy(), "sigma_hist": sigma_hist.copy(),
                    "safety_stock": np.asarray(ss, dtype=float).copy(),
                    "mu_component": (target - ss).copy(),
                    "position": position.copy(), "stock": stock.copy(),
                    "in_pipeline": in_pipeline.copy(),
                })
            # 真实交期抽样仅排到货；全序列抽样保持三策略随机流对齐
            leads = np.clip(np.round(rng.normal(lead_mean_true, lead_std_true)),
                            1, 60).astype(int)
            for lead in np.unique(leads[qty > 0]):
                arrive = t + int(lead)
                add = np.where((leads == lead) & (qty > 0), qty, 0.0)
                # 超出回测期的到货不入 pipeline：策略永远观测不到（C2）
                if arrive < days:
                    pipeline.setdefault(arrive, []).append((t, add))
        # 3) 当日需求实现，之后才进入 observed 供未来决策（C3）
        d = demand[:, t]
        sold = np.minimum(d, stock)
        lost = d - sold
        stock -= sold
        observed[:, start + t] = d
        sold_total += sold.sum(); lost_total += lost.sum()
        sold_a_total += float(sold[is_a].sum())
        demand_a_total += float(d[is_a].sum())
        sold_value_total += float((sold * cost).sum())
        demand_value_total += float((d * cost).sum())
        stockout_days += int((lost > 0).sum())
        inv_value_sum += float((stock * cost).sum())
        mu_now = observed[:, max(0, start + t - 89):start + t + 1].mean(1)
        obsolete_value_sum += float(
            (stock * cost)[stock > 90 * np.maximum(mu_now, 1e-6)].sum())

    avg_inv_value = inv_value_sum / days
    daily_cogs = sold_value_total / days if sold_value_total > 0 else np.nan
    metrics = {
        "fill_rate": float(sold_total / max(sold_total + lost_total, 1e-6)),
        "fill_rate_a": float(sold_a_total / demand_a_total)
        if demand_a_total > 0 else float("nan"),
        "fill_rate_value": float(sold_value_total / demand_value_total)
        if demand_value_total > 0 else float("nan"),
        "stockout_series_days": float(stockout_days),
        "avg_inventory": float(avg_inv_value),
        "turnover_days": float(avg_inv_value / daily_cogs) if daily_cogs else np.nan,
        "obsolete_share": float((obsolete_value_sum / days) / max(avg_inv_value, 1e-6)),
        "lost_sales": float(lost_total),
        "orders": float(orders),
    }
    if return_decisions:
        return metrics, decisions
    return metrics


def _derive_abc(sd: SeriesData, skus: pd.DataFrame,
                start: int = 0, end: int | None = None) -> pd.DataFrame:
    """按 demand[:, start:end] 需求金额累计 70%/90% 分档（口径同 inventory）。

    annual_value 年化到 365 天：观测期需求金额 x 365 / (end-start)，
    与 inventory.classify_abc_xyz 一致（年化因子对累计占比无影响，
    仅保证 annual_value 数值口径一致）。回测分档必须传 end=回测开始日，
    只用回测前历史，不得读回测期需求。
    """
    if end is None:
        end = sd.n_days
    if not 0 <= start < end <= sd.n_days:
        raise ValueError(f"_derive_abc 窗口非法: start={start}, end={end}, "
                         f"n_days={sd.n_days}")
    cost = skus.set_index("sku_id")["unit_cost"]
    demand_by_sku = (pd.Series(sd.demand[:, start:end].sum(1))
                     .groupby(sd.series["sku_id"].values).sum())
    annual = (demand_by_sku * cost * (365.0 / (end - start))
              ).sort_values(ascending=False)
    cum_share = annual.cumsum() / annual.sum()
    abc = pd.cut(cum_share, bins=[-0.01, 0.70, 0.90, 1.01],
                 labels=["A", "B", "C"]).astype(str)
    return pd.DataFrame({"sku_id": annual.index, "abc": abc.values,
                         "annual_value": annual.values})


def _build_meta(sd: SeriesData, skus: pd.DataFrame, suppliers: pd.DataFrame,
                abc_xyz: pd.DataFrame) -> pd.DataFrame:
    meta = (sd.series
            .merge(skus[["sku_id", "unit_cost", "supplier_id", "moq", "pack_size"]],
                   on="sku_id", how="left")
            .merge(suppliers[["supplier_id", "lead_time_mean", "lead_time_std"]],
                   on="supplier_id", how="left")
            .merge(abc_xyz[["sku_id", "abc"]], on="sku_id", how="left"))
    assert len(meta) == len(sd.series)
    assert (meta["sku_id"].values == sd.series["sku_id"].values).all()
    assert (meta["warehouse"].values == sd.series["warehouse"].values).all()
    if meta[["unit_cost", "lead_time_mean", "abc"]].isna().any().any():
        raise ValueError("meta 存在缺失：sku/supplier/abc 未完全匹配")
    return meta


def _backtest_setup(sd: SeriesData, skus: pd.DataFrame, suppliers: pd.DataFrame,
                    cfg: dict, sales: pd.DataFrame | None,
                    hgb_variant: str | None = None) -> dict:
    """回测共同初始化：回测前 ABC、meta、初始在手+在途快照、t=0 HGB。

    初始状态取回测开始日前一日快照的 on_hand 与 pipeline 两列
    （在途必须继承，旧版只继承在手会让首周期重复订货）。
    sales 无 pipeline 列时在途按 0 处理（兼容旧构造数据）。
    """
    inv = cfg["inventory"]
    days = int(inv["backtest_days"])
    start = sd.n_days - days
    if start < 1:
        raise ValueError(f"backtest_days={days} 须小于总天数 {sd.n_days}（需留历史窗口）")
    abc_xyz = _derive_abc(sd, skus, start=0, end=start)
    meta = _build_meta(sd, skus, suppliers, abc_xyz)
    initial_stock = initial_pipeline = None
    if sales is not None:
        start_date = sd.dates[start]
        snap = (sales[sales["date"] < start_date].sort_values("date")
                .groupby(["sku_id", "warehouse"]).tail(1)
                .set_index(["sku_id", "warehouse"]))
        initial_stock = np.array(
            [snap.loc[(r.sku_id, r.warehouse), "on_hand"]
             for r in sd.series.itertuples()], dtype=float)
        if "pipeline" in snap.columns:
            initial_pipeline = np.array(
                [snap.loc[(r.sku_id, r.warehouse), "pipeline"]
                 for r in sd.series.itertuples()], dtype=float)
        else:
            initial_pipeline = np.zeros(len(sd.series))
    review = int(inv["review_period_days"])
    hgb_horizon = int(math.ceil(meta["lead_time_mean"].max())) + review
    observed0 = np.zeros((len(sd.series), sd.n_days))
    observed0[:, :start] = sd.demand[:, :start]
    variant = _resolve_variant(cfg, hgb_variant)
    hgb_initial = _train_hgb(sd, observed0, start - 1, hgb_horizon, cfg,
                             variant=variant)
    if hgb_initial is None:
        log.warning("历史不足以训练初始 HGB，HGB 策略将退化为历史均值直至可训")
    return {"meta": meta, "start": start, "variant": variant,
            "initial_stock": initial_stock,
            "initial_pipeline": initial_pipeline,
            "hgb_initial": hgb_initial}


def run_backtest(sd: SeriesData, skus: pd.DataFrame, suppliers: pd.DataFrame,
                 *args, cfg: dict | None = None,
                 abc_xyz: pd.DataFrame | None = None,
                 sales: pd.DataFrame | None = None,
                 hgb_variant: str | None = None) -> pd.DataFrame:
    """三策略 x 四情景蒙特卡洛回测，返回 scenario/strategy + 指标列（rep 均值）。

    签名兼容两种调用：run_backtest(sd, skus, suppliers, cfg) 与旧流水线
    run_backtest(sd, skus, suppliers, abc_xyz, cfg, sales=sales)。
    reps 读 cfg["inventory"]["monte_carlo_reps"]。
    hgb_variant：部署选优变体（流水线传入 rolling_validation 的
    selected_hgb_variant，保证回测与部署同损失口径）；缺省读 cfg
    inventory.hgb_variant，再缺省 poisson。
    sales 传入时初始化继承回测前一日的在手与在途快照。

    ABC 硬保证：无论传入什么 abc_xyz（旧流水线传的是全期分档，含回测期
    信息），一律忽略并按回测开始前历史 demand[:, :start] 内部重算，
    服务水平分档不泄漏回测期信息。
    """
    for a in args:
        if isinstance(a, dict):
            cfg = a
        elif isinstance(a, pd.DataFrame):
            abc_xyz = a
        else:
            raise TypeError(f"run_backtest 位置参数类型不支持: {type(a)}")
    if cfg is None:
        raise TypeError("run_backtest 需要 cfg（位置或关键字）")
    inv = cfg["inventory"]
    reps = int(inv["monte_carlo_reps"])
    setup = _backtest_setup(sd, skus, suppliers, cfg, sales,
                            hgb_variant=hgb_variant)
    meta, variant = setup["meta"], setup["variant"]
    log.info("回测 HGB 变体 %s（与部署选优同口径）", variant)

    rows = []
    for scen_name, scen in SCENARIOS.items():
        for policy in STRATEGIES:
            for rep in range(reps):
                rng = np.random.default_rng(cfg["seed"] + rep)  # 三策略同种子配对
                m = _simulate(sd, meta, cfg, scen, policy, rng,
                              setup["initial_stock"],
                              hgb_initial=(setup["hgb_initial"]
                                           if policy == STRATEGY_HGB else None),
                              initial_pipeline=setup["initial_pipeline"],
                              hgb_variant=variant)
                rows.append({"scenario": scen_name, "strategy": policy,
                             "rep": rep, **m})
        log.info("回测情景 %s 完成（%d reps x %d 策略）", scen_name, reps, len(STRATEGIES))
    detail = pd.DataFrame(rows)
    summary = (detail.groupby(["scenario", "strategy"], sort=False)[METRIC_COLS]
               .mean().round(4).reset_index())
    # 固定输出顺序：情景按 SCENARIOS、策略按 STRATEGIES
    summary["scenario"] = pd.Categorical(summary["scenario"],
                                         categories=list(SCENARIOS), ordered=True)
    summary["strategy"] = pd.Categorical(summary["strategy"],
                                         categories=STRATEGIES, ordered=True)
    summary = summary.sort_values(["scenario", "strategy"]).reset_index(drop=True)
    summary["scenario"] = summary["scenario"].astype(str)
    summary["strategy"] = summary["strategy"].astype(str)
    return summary


FAIRNESS_SS_MULTIPLIERS = (0.0, 0.5, 1.0, 1.5, 2.0)


def run_fairness_sweep(sd: SeriesData, skus: pd.DataFrame,
                       suppliers: pd.DataFrame, cfg: dict,
                       sales: pd.DataFrame | None = None,
                       hgb_variant: str | None = None,
                       multipliers: tuple[float, ...] = FAIRNESS_SS_MULTIPLIERS,
                       scenario: str = "基准") -> pd.DataFrame:
    """公平性扫描：基准情景下历史/HGB 两策略扫安全库存倍数。

    两策略同倍数网格、同种子配对（每 rep 需求/交期随机流一致）、
    同初始在手+在途；HGB 变体与部署选优同口径。倍数 1.0 即正式
    口径点，应与 run_backtest 基准行一致。HGB 已训模型按需求路径
    缓存复用（训练不依赖倍数），扫描不重复训练。
    返回列：scenario/strategy/ss_multiplier + METRIC_COLS（rep 均值）。
    """
    inv = cfg["inventory"]
    reps = int(inv["monte_carlo_reps"])
    setup = _backtest_setup(sd, skus, suppliers, cfg, sales,
                            hgb_variant=hgb_variant)
    scen = SCENARIOS[scenario]
    cache: dict = {}
    rows = []
    for policy in (STRATEGY_HIST, STRATEGY_HGB):
        for mult in multipliers:
            for rep in range(reps):
                rng = np.random.default_rng(cfg["seed"] + rep)
                m = _simulate(sd, setup["meta"], cfg, scen, policy, rng,
                              setup["initial_stock"],
                              hgb_initial=(setup["hgb_initial"]
                                           if policy == STRATEGY_HGB else None),
                              initial_pipeline=setup["initial_pipeline"],
                              hgb_variant=setup["variant"],
                              ss_multiplier=float(mult),
                              hgb_model_cache=cache,
                              cache_key=(scenario, rep))
                rows.append({"scenario": scenario, "strategy": policy,
                             "ss_multiplier": float(mult), "rep": rep, **m})
        log.info("公平性扫描 %s 完成（%d 倍数 x %d reps）",
                 policy, len(multipliers), reps)
    detail = pd.DataFrame(rows)
    return (detail.groupby(["scenario", "strategy", "ss_multiplier"],
                           sort=False)[METRIC_COLS]
            .mean().round(4).reset_index())


def _interp_curve(x: np.ndarray, y: np.ndarray, x0: float) -> float | None:
    """单调化后线性插值：x 升序去重（y 取同 x 均值），x0 超出范围返回 None。"""
    order = np.argsort(x)
    xs, ys = np.asarray(x, float)[order], np.asarray(y, float)[order]
    ux, inv_idx = np.unique(xs, return_inverse=True)
    uy = np.array([ys[inv_idx == i].mean() for i in range(len(ux))])
    if len(ux) < 2 or x0 < ux[0] or x0 > ux[-1]:
        return None
    return float(np.interp(x0, ux, uy))


def iso_compare(sweep: pd.DataFrame) -> dict:
    """同满足率/同库存插值对照（历史均值 vs HGB，正式口径倍数 1.0 为锚）。

    以 HGB 倍数 1.0 点为锚：在历史策略扫描曲线上插值
    ① 同满足率（fill_rate）下的平均库存，② 同平均库存下的满足率；
    再以历史倍数 1.0 点为锚反向插值 HGB 曲线作交叉核对。
    锚点超出对方曲线范围时对应项为 None（不外推）。
    """
    def curve(policy):
        g = sweep[sweep["strategy"] == policy].sort_values("ss_multiplier")
        return g
    hist, hgb = curve(STRATEGY_HIST), curve(STRATEGY_HGB)
    def anchor(g):
        row = g[np.isclose(g["ss_multiplier"], 1.0)]
        if len(row) != 1:
            raise ValueError("扫描须含 ss_multiplier=1.0 正式口径点")
        return row.iloc[0]
    ha, ga = anchor(hist), anchor(hgb)
    hist_inv_at_hgb_fill = _interp_curve(
        hist["fill_rate"].values, hist["avg_inventory"].values,
        float(ga["fill_rate"]))
    hist_fill_at_hgb_inv = _interp_curve(
        hist["avg_inventory"].values, hist["fill_rate"].values,
        float(ga["avg_inventory"]))
    hgb_inv_at_hist_fill = _interp_curve(
        hgb["fill_rate"].values, hgb["avg_inventory"].values,
        float(ha["fill_rate"]))
    hgb_fill_at_hist_inv = _interp_curve(
        hgb["avg_inventory"].values, hgb["fill_rate"].values,
        float(ha["avg_inventory"]))
    return {
        "anchor_ss_multiplier": 1.0,
        "hist_fill_rate": float(ha["fill_rate"]),
        "hist_avg_inventory": float(ha["avg_inventory"]),
        "hgb_fill_rate": float(ga["fill_rate"]),
        "hgb_avg_inventory": float(ga["avg_inventory"]),
        "point_fill_diff_pp": float((ga["fill_rate"] - ha["fill_rate"]) * 100),
        "point_inventory_diff_pct": float(
            (ga["avg_inventory"] / ha["avg_inventory"] - 1) * 100),
        "hist_inventory_at_hgb_fill_rate": hist_inv_at_hgb_fill,
        "iso_fill_inventory_diff_pct": (
            float((ga["avg_inventory"] / hist_inv_at_hgb_fill - 1) * 100)
            if hist_inv_at_hgb_fill else None),
        "hist_fill_rate_at_hgb_inventory": hist_fill_at_hgb_inv,
        "iso_inventory_fill_diff_pp": (
            float((ga["fill_rate"] - hist_fill_at_hgb_inv) * 100)
            if hist_fill_at_hgb_inv is not None else None),
        "hgb_inventory_at_hist_fill_rate": hgb_inv_at_hist_fill,
        "hgb_fill_rate_at_hist_inventory": hgb_fill_at_hist_inv,
        "method": "安全库存倍数扫描曲线线性插值（不外推），同种子配对",
    }
