import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


## E0放电阈值 gamma放电量随电场强度增长速度 sigma_mult放电过程中的抖动程度
FIG4_PARA = {'SEED': 7, 'N_SAMPLES': 8000, 'MEDIUM_PARAMS': {'Insulator': {'E0': 0.75, 'gamma': 1.1, 'sigma_mult': 0.1},
                                                              'Gas insulation': {'E0': 0.65, 'gamma': 0.9, 'sigma_mult': 0.14},
                                                              'Liquid insulation': {'E0': 0.7, 'gamma': 1.0, 'sigma_mult': 0.22}},
                                                              'MEDIUM_LIST': ['Insulator', 'Gas insulation', 'Liquid insulation'],
             'CALIBRATION': {'Insulator': {'a': 0.6599, 'b': 17.40, 'delta': [-0.8507, 0.6488, 1.138, -0.9359]},
                             'Gas insulation': {'a': -0.1915, 'b': 22.03, 'delta': [0.7179, 0.2195, -2.701, 1.763]},
                             'Liquid insulation': {'a': 0.1176, 'b': 17.88, 'delta': [0.2827, -2.772, 4.769, -2.280]}},
             'CATEGORIES': ['Electrical strength 1', 'Electrical strength 2', 'Electrical strength 3', 'Electrical strength 4']}

## 图四Y轴取值范围
Y_LIM = (0, 30)

## 保存路径
OUT_PNG = "Figure4_phys_calibrated.png"  ## 图四
OUT_CAL_CSV = "Figure4_phys_calibrated_data.csv"  ## 图四数据
OUT_RAW_CSV = "Figure4_phys_raw_forward.csv"  ## 放电原始趋势
OUT_META_JSON = "Figure4_forward_meta.json"  ## 训练参数

ROBUST_INDEPENDENT_RNG = True  ## 消除样本耦合

LEVELS = [1, 2, 3, 4]  ## 电场强度等级

SEED = int(FIG4_PARA["SEED"])  ## 随机数种子
N_SAMPLES = int(FIG4_PARA["N_SAMPLES"])  ## 样本量
MEDIUM_PARAMS = FIG4_PARA["MEDIUM_PARAMS"]  ## 物理参数
MEDIUM_LIST = list(FIG4_PARA["MEDIUM_LIST"])  ## 介质
CAL = FIG4_PARA["CALIBRATION"]  ## 仿真值映射参数
CATEGORIES = list(FIG4_PARA["CATEGORIES"])  ## 样本标签

rng_global = np.random.default_rng(SEED)  ## 对应种子随机数生成接口

EXPORT_PDF = True  ## 概率密度函数导出开关
PDF_BINS = 80  ## 纵轴区间分块
PDF_STORE = {}  ## 概率密度函数存储空间

## (样本， 最小和最大之间的分块数离散化连续分布， 无x轴范围)
def empirical_pdf(xs, bins=80, x_range=None):
    xs = np.asarray(xs, dtype=float)
    hist, edges = np.histogram(xs, bins=bins, range=x_range, density=True) ## hist横轴左到右 edges纵轴密度高度
    centers = 0.5 * (edges[:-1] + edges[1:])  ## 计算中心点坐标
    return centers, hist

def strength_to_enorm(level: int) -> float: ## 返回值注释
    return 0.6 + 0.2 * level  # 1->0.8, 4->1.4 模拟电场强度

def _stable_seed(*parts) -> int:  ## 加星号就不限制变量个数
    s = "|".join(map(str, parts)).encode("utf-8")  ## str转字符串后用|连接起来
    h = hashlib.md5(s).hexdigest()  ## 加密算法 确保种子唯一性
    return int(h[:8], 16)  # 32-bit

def get_rng_for_bar(medium: str, level: int):
    if not ROBUST_INDEPENDENT_RNG:
        return rng_global  ## 全局随机数序列
    seed_bar = _stable_seed(SEED, medium, level, N_SAMPLES) ## 给每个样本固定种子
    return np.random.default_rng(seed_bar)

def single_discharge_value(E_norm: float, medium: str, rng) -> float:
    p = MEDIUM_PARAMS[medium]  ## 提取参数
    overstress = max(0.0, E_norm - p["E0"])  ## 判断有没有放电
    base = overstress ** p["gamma"]  ## 放电趋势

    mult = np.exp(rng.normal(0.0, p["sigma_mult"]))  ## 模拟电压变化

    if medium == "Liquid insulation":
        if rng.random() < 0.06:  ## 模拟液体随机气泡效应
            mult *= 1.8 + 0.4 * rng.random()  ## 放电量翻倍1.8-2.2

    raw = 10.0 * base * mult  ## 系数相乘
    raw += rng.normal(0.0, 0.15)  ## 加入底部噪声 得到放电电荷值

    return max(0.0, raw)

def simulate_total_discharge(level: int, medium: str) -> float:
    E_norm = strength_to_enorm(level)  ## 电场强度
    rng = get_rng_for_bar(medium, level)  ## 分配随机数种子

    xs = [single_discharge_value(E_norm, medium, rng) for _ in range(N_SAMPLES)]  ## 计算N_SAMPLES次幅值

    if EXPORT_PDF:
        c, p = empirical_pdf(xs, bins=PDF_BINS)  ## 计算概率分布曲线
        PDF_STORE[(medium, level)] = pd.DataFrame({"x": c, "p(x)": p}) ## 存入

    return float(np.mean(xs)) ## 返回8000次均值

def apply_calibration(raw_value: float, medium: str, level_index: int) -> float:
    a = float(CAL[medium]["a"])
    b = float(CAL[medium]["b"])
    delta = float(CAL[medium]["delta"][level_index])
    return a * raw_value + b + delta  ## 理论均值映射至更真实的场景

def main():
    if len(CATEGORIES) != 4 or len(LEVELS) != 4:  ## 目录和电压等级检查
        raise ValueError("This script assumes 4 categories/levels.")
    for m in MEDIUM_LIST:  ## 系数检查
        if m not in MEDIUM_PARAMS or m not in CAL:
            raise KeyError(f"Missing medium in config: {m}")
        if len(CAL[m]["delta"]) != 4:  ## 残差检查
            raise ValueError(f"CALIBRATION[{m}]['delta'] must have length 4.")

    # raw + calibrated
    raw_out = {"Category": CATEGORIES}
    cal_out = {"Category": CATEGORIES}

    for m in MEDIUM_LIST:  ## 依次处理不同介质
        raw_vals = []
        cal_vals = []
        for j, lvl in enumerate(LEVELS):  ## 不同介质的四个电压等级
            raw = simulate_total_discharge(lvl, m)  ## 原始物理值
            y = apply_calibration(raw, m, j)  ## 标定公式
            raw_vals.append(raw)
            cal_vals.append(y)  ## 存储至词典
        raw_out[m] = raw_vals
        cal_out[m] = cal_vals  ## 按照不同介质存入

    raw_df = pd.DataFrame(raw_out)
    cal_df = pd.DataFrame(cal_out)

    raw_df.to_csv(OUT_RAW_CSV, index=False)
    cal_df.to_csv(OUT_CAL_CSV, index=False)

    meta = {
        "seed": SEED,
        "n_samples": N_SAMPLES,
        "robust_independent_rng": ROBUST_INDEPENDENT_RNG,
        "medium_list": MEDIUM_LIST,
        "categories": CATEGORIES,
        "outputs": {
            "raw_csv": OUT_RAW_CSV,
            "calibrated_csv": OUT_CAL_CSV,
            "png": OUT_PNG,
        }
    }
    with open(OUT_META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("Saved:", OUT_RAW_CSV)  ## 原始数据
    print("Saved:", OUT_CAL_CSV)  ## 标定数据
    print("Saved:", OUT_META_JSON) ## 参数
    print("\n=== Figure 4 forward output (calibrated) ===")
    print(cal_df.to_string(index=False))
    if EXPORT_PDF:
        for (m, lvl), df_pdf in PDF_STORE.items():
            fn = f"Figure4_pdf_{m.replace(' ','_')}_L{lvl}.csv"
            df_pdf.to_csv(fn, index=False)
        print("Saved: Figure4_pdf_*.csv")  ## 导出概率分布

    x = np.arange(len(CATEGORIES))  ## 电压等级分配
    n = len(MEDIUM_LIST)  ## 介质数量
    total_w = 0.75 ## 柱子总宽度
    w = total_w / n
    offsets = (np.arange(n) - (n - 1) / 2) * w

    plt.figure(figsize=(10, 4.2))
    for j, s in enumerate(MEDIUM_LIST):
        plt.bar(x + offsets[j], cal_df[s].values, width=w, label=s)

    plt.xticks(x, CATEGORIES)
    plt.xlabel("Single discharge insulation data")
    plt.ylabel("Total discharge insulation data")
    plt.ylim(*Y_LIM)
    plt.legend(loc="upper center", ncol=3)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=200)
    plt.show()
    plt.close()
    print("Saved:", OUT_PNG)



if __name__ == "__main__":
    main()


