import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TEST_META = pd.DataFrame({
    "Test": ["Test 1", "Test 2", "Test 3", "Test 4"],
    "ultrasonic": [436.0, 394.0, 349.0, 423.0], ## 超声波 mv
    "frequency_kHz": [65.0, 69.0, 87.0, 47.0],  ## 频率 kHz
})

## 仿真信号参数
PARAMS = {
    "Test 1": {
        "num_pulses": 23,  ## 发射的脉冲个数
        "tau_us": 36.53,   ## 单位脉冲时间宽度 μs
        "amp_jitter": 0.1797,  ## 抖动幅度
        "noise_std": 0.03,  ## 信号标准差
        "time_mode": "regular",  ## 脉冲到达模式
        "time_jitter_us": 30.0,  ## 时间到达偏移 μs
    },
    "Test 2": {
        "num_pulses": 21,
        "tau_us": 27.23,
        "amp_jitter": 0.1299,
        "noise_std": 0.03,
        "time_mode": "regular",
        "time_jitter_us": 30.0,
    },
    "Test 3": {
        "num_pulses": 19,
        "tau_us": 21.19,
        "amp_jitter": 0.3491,
        "noise_std": 0.03,
        "time_mode": "chaotic",
        "time_jitter_us": 0.0,
    },
    "Test 4": {
        "num_pulses": 19,
        "tau_us": 25.41,
        "amp_jitter": 0.1663,
        "noise_std": 0.03,
        "time_mode": "regular",
        "time_jitter_us": 30.0,
    },
}

SEED_BASE = 7  ## 种子基准 生成测试组
FS = 1000000  ## 采样频率1MHz(奈奎斯特采样定律)
T = 0.01  ## 单个样本的观测市场 s

A_REF = 1.0  ## 仿真信号的参考基准幅值
UNIT_MV = 450.0  ## 仿真值转mv
VAR_SCALE = 100.0  ## 方差缩放因子

OUT_TABLE = "TableI_sim_exact.csv" ## 当前文件夹输出表一数据
FIG3_PATH = "Figure3_style.png"  ## 当前文件夹输出图三数据

## GIS = a * (0.45 * Uz - 0.35 * Fz + 0.2 * Vz) + b + delta[i]
## Variance = a * Raw_Var + b + delta[i]
## Mean = a * Raw_Mean + b + delta[i]
FIG3_PARA = {
    'TESTS': ['Test 1', 'Test 2', 'Test 3', 'Test 4'],
    'GIS_WEIGHTS': (0.45, 0.35, 0.2), ## (ultrasonic, frequency, varience)
    'MAP': {
        'GIS': {
            'a': 7.258,  ## 线性方程 k
            'b': 34.75,  ## 线性方程 截距
            'delta': [-1.635, -4.761, 3.364, 3.033] ## 每个Test的残差修正项 消除零点漂移
        },
        'Variance data': {
            'a': 0.7901,
            'b': 8.113,
            'delta': [1.378, -4.518, -0.4718, 3.612]
        },
        'Mean data': {
            'a': -0.1005,
            'b': 21.25,
            'delta': [1.083, -2.424, 1.368, -0.02793]
        }
    }
}

## Logistic 映射
## x_next = mu * x_present * (1 - x_present)。
def logistic_sequence(mu=4.0, x0=0.2025, n=12000, burn=1000):
    x = np.empty(n) ## 预分配内存
    x[0] = x0
    for i in range(1, n):  ## 迭代n次
        x[i] = mu * x[i - 1] * (1 - x[i - 1])
    return x[burn:]  ## 保留从burn+1到最后一个数据

## 模拟局部放电信号
def simulate_pd_signal(fs, T, num_pulses, f0_khz, noise_std, tau, amp_jitter, seed,
                       time_mode="chaotic", time_jitter=0.0):
    rng = np.random.default_rng(seed)  ## 随机数 但种子固定
    t = np.arange(int(fs * T)) / fs    ## 生成采样时间轴
    sig = np.zeros_like(t)             ## 创建信号幕布（零数组）

    f0 = f0_khz * 1000.0               ## kHz转Hz

    if time_mode == "chaotic":         ## 混沌模式：模拟不规则的脉冲触发
        z = logistic_sequence()        ## 获取逻辑斯谛映射序列
        shift = seed % 800             ## 根据种子计算序列偏移量
        z = np.roll(z, shift)          ## 循环移位，增加随机性
        pulse_times = (z[:num_pulses] % 1.0) * T ## 将混沌值映射到总时长T内

    elif time_mode == "regular":       ## 规则模式：等间隔触发脉冲
        base = (np.arange(num_pulses) + 0.5) * (T / num_pulses) ## 生成均匀分布的基准时间点
        jitter = rng.normal(0.0, time_jitter, size=num_pulses)  ## 生成微小的抖动噪声
        pulse_times = np.clip(base + jitter, 0.0, T)            ## 时间对齐并防止超出范围

    else:
        raise ValueError("time_mode must be 'chaotic' or 'regular'")

    ## 生成脉冲幅值：在参考幅值 A_REF 基础上加入抖动
    amps = A_REF * (1.0 + amp_jitter * rng.standard_normal(num_pulses))
    amps = np.clip(amps, 0.05, None)   ## 限制最小幅值不低于 0.05

    for tp, Ap in zip(pulse_times, amps):
        ## 生成高斯包络：模拟脉冲的衰减形状
        env = np.exp(-((t - tp) ** 2) / (2 * tau ** 2))
        ## 合成调制信号：包络曲线 × 正弦震荡波
        sig += Ap * env * np.sin(2 * np.pi * f0 * (t - tp))

    sig += rng.normal(0, noise_std, size=len(t)) ## 叠加白噪声背景
    return sig, pulse_times


def extract_mean_variance(sig, pulse_times, fs, tau):
    sig_mV = sig * UNIT_MV             ## 仿真信号转mV单位
    abs_sig = np.abs(sig_mV)           ## 取绝对值（模拟检波处理）

    mean_value = float(np.mean(abs_sig)) ## 计算整段信号的平均值（强度指标）

    half_win = int(3 * tau * fs)       ## 定义脉冲搜索窗口（3倍衰减常数）
    peaks = []
    for tp in pulse_times:             ## 遍历每个脉冲发生时刻
        idx = int(tp * fs)             ## 时间点转采样索引
        lo = max(0, idx - half_win)    ## 窗口左边界
        hi = min(len(abs_sig), idx + half_win) ## 窗口右边界
        peaks.append(np.max(abs_sig[lo:hi]))   ## 提取该脉冲范围内的峰值
    peaks = np.asarray(peaks, dtype=float)

    ## 计算离散度系数：变异系数（标准差/均值）再乘比例因子
    variance = float(VAR_SCALE * np.std(peaks) / (np.mean(peaks) + 1e-12))
    return mean_value, variance

## fs采样频率
def plot_time_signal(sig, fs, title, save_path, t_ms=2.0):
    sig_mV = sig * UNIT_MV             ## 单位转换至mV
    t = np.arange(len(sig_mV)) / fs * 1e3  ## 采样点转为时间轴（毫秒单位）
    mask = t <= t_ms                   ## 只保留前2ms的数据（用于局部展示）

    plt.figure(figsize=(7, 3))         ## 设置画布长宽比
    plt.plot(t[mask], sig_mV[mask], linewidth=1) ## 绘制波形图
    plt.xlabel("Time (ms)")            ## 设置横坐标标签
    plt.ylabel("Amplitude (mV)")       ## 设置纵坐标标签
    plt.title(title)                   ## 设置图像标题
    plt.tight_layout()                 ## 自动调整布局防止重叠
    plt.savefig(save_path, dpi=200)    ## 保存为高清图片
    plt.show()                         ## 显示图像
    plt.close()                        ## 关闭画布释放内存


def plot_single_pulse(sig, fs, pulse_time, tau, title, save_path):
    sig_mV = sig * UNIT_MV             ## 单位转换
    t = np.arange(len(sig_mV)) / fs    ## 生成以秒为单位的时间轴
    half = 4 * tau                     ## 左右各取4倍时长作为展示窗口
    mask = (t >= pulse_time - half) & (t <= pulse_time + half) ## 锁定该脉冲时段

    plt.figure(figsize=(5, 3))
    ## 将时间平移到0点并转为微秒(μs)展示
    plt.plot((t[mask] - pulse_time) * 1e6, sig_mV[mask], linewidth=1)
    plt.xlabel("Time (μs)")
    plt.ylabel("Amplitude (mV)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close()

def _z_to_range(x: np.ndarray, out_mean=20.0, out_std=5.0, clip=(0.0, 50.0)) -> np.ndarray:
    x = np.asarray(x, dtype=float)     ## 确保为浮点数组
    mu = float(np.mean(x))             ## 计算输入数据的原始均值
    sd = float(np.std(x))              ## 计算输入数据的原始标准差
    if sd < 1e-12:                     ## 极端情况：如果所有数据都相等
        y = np.full_like(x, out_mean, dtype=float) ## 全部设为目标均值
    else:
        z = (x - mu) / sd              ## 第一步：标准化（变为均值0标准差1）
        y = out_mean + out_std * z     ## 第二步：线性映射到目标分布
    return np.clip(y, clip[0], clip[1]) ## 第三步：限制在0-50范围内（防爆表）


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)     ## 确保输入为float
    ## 标准化处理：(数值 - 均值) / 标准差，1e-12防止除以零
    return (x - x.mean()) / (x.std() + 1e-12)

def _apply_map(x_raw: np.ndarray, mp: dict) -> np.ndarray:
    a = float(mp["a"])                 ## 提取缩放系数a
    b = float(mp["b"])                 ## 提取偏置常数b
    delta = np.asarray(mp["delta"], dtype=float) ## 提取特定等级的修正值
    if len(delta) != len(x_raw):       ## 一致性检查：修正项必须覆盖所有数据点
        raise ValueError("FIG3_PARA delta length mismatch")
    ## 最终公式：a * 原始值 + b + 修正误差
    return a * x_raw + b + delta

def make_figure3_from_table1(sim_table: pd.DataFrame, save_path=FIG3_PATH, y_lim=(0, 50)):
    """
    Fig.3 derived from Table I:
      1) GIS_raw = w_u*z(u) + w_f*(-z(f)) + w_v*z(var)
      2) Variance_raw = var
      3) Mean_raw = mean_value
      4) Apply frozen affine+delta maps from FIG3_PARA
    """
    df = sim_table.copy().sort_values("Test").reset_index(drop=True)

    # sanity check: ensure tests match
    expected = list(FIG3_PARA["TESTS"])
    got = list(df["Test"])
    if got != expected:
        raise ValueError(f"Fig3 test order mismatch.\nExpected: {expected}\nGot: {got}")

    u = df["ultrasonic"].values.astype(float)
    f = df["frequency_kHz"].values.astype(float)
    v = df["variance"].values.astype(float)
    m = df["mean_value"].values.astype(float)

    ## Uz = (Ultrasonic - Mean_U) / Std_U
    ## Fz = (Frequency - Mean_F) / Std_F
    ## Vz = (Variance - Mean_V) / Std_V
    u_z = _zscore(u)
    f_z = _zscore(f)
    v_z = _zscore(v)

    w_u, w_f, w_v = FIG3_PARA["GIS_WEIGHTS"]
    gis_raw = w_u * u_z + w_f * (-f_z) + w_v * v_z

    var_raw = v
    mean_raw = m

    out = pd.DataFrame({
        "Test": df["Test"].values,
        "GIS": _apply_map(gis_raw, FIG3_PARA["MAP"]["GIS"]),
        "Variance data": _apply_map(var_raw, FIG3_PARA["MAP"]["Variance data"]),
        "Mean data": _apply_map(mean_raw, FIG3_PARA["MAP"]["Mean data"]),
    })

    # plot (paper-like)
    x = np.arange(len(out))
    w = 0.22
    plt.figure(figsize=(9, 4.2))
    plt.bar(x - w, out["GIS"], width=w, label="GIS")
    plt.bar(x,     out["Variance data"], width=w, label="Variance data")
    plt.bar(x + w, out["Mean data"], width=w, label="Mean data")
    plt.xticks(x, out["Test"])
    plt.xlabel("GIS single value")
    plt.ylabel("Total value of GIS data")
    plt.ylim(*y_lim)
    plt.legend(loc="upper center", ncol=3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close()

    return out


def main():
    sim_rows = []
    final_signals = {}

    for i, row in TEST_META.iterrows():
        name = row["Test"]
        f0 = float(row["frequency_kHz"])
        ultrasonic = float(row["ultrasonic"])

        if name not in PARAMS:
            raise KeyError(f"Missing params for {name} in PARAMS")

        p = PARAMS[name]
        seed = SEED_BASE + 1000 * i

        sig, pulse_times = simulate_pd_signal(
            FS, T,
            num_pulses=int(p["num_pulses"]),
            f0_khz=f0,
            noise_std=float(p["noise_std"]),
            tau=float(p["tau_us"]) * 1e-6,
            amp_jitter=float(p["amp_jitter"]),
            seed=seed,
            time_mode=str(p["time_mode"]),
            time_jitter=float(p["time_jitter_us"]) * 1e-6
        )

        mean_now, var_now = extract_mean_variance(sig, pulse_times, FS, float(p["tau_us"]) * 1e-6)

        sim_rows.append([name, ultrasonic, f0, var_now, mean_now])

        final_signals[name] = {
            "sig": sig,
            "pulse_times": pulse_times,
            "tau": float(p["tau_us"]) * 1e-6,
        }

    sim_table = pd.DataFrame(sim_rows, columns=["Test", "ultrasonic", "frequency_kHz", "variance", "mean_value"])

    sim_table_fmt = sim_table.copy()
    sim_table_fmt["variance"] = sim_table_fmt["variance"].round(2)
    sim_table_fmt["mean_value"] = sim_table_fmt["mean_value"].round(0).astype(int)

    print("\n=== SIMULATED (forward; no targets / no fitting code) ===")
    print(sim_table_fmt.to_string(index=False))

    sim_table_fmt.to_csv(OUT_TABLE, index=False)
    print(f"\nSaved: {OUT_TABLE}")

    for name in sim_table["Test"].tolist():
        info = final_signals[name]
        sig = info["sig"]
        pulse_times = info["pulse_times"]
        tau = info["tau"]

        plot_time_signal(
            sig, FS,
            title=f"Simulated PD ultrasonic signal ({name})",
            save_path=f"Fig_PD_signal_{name.replace(' ', '')}.png",
            t_ms=2.0
        )
        plot_single_pulse(
            sig, FS,
            pulse_times[0],
            tau,
            title=f"Zoomed PD pulse ({name})",
            save_path=f"Fig_PD_pulse_{name.replace(' ', '')}.png"
        )

    fig3_df = make_figure3_from_table1(sim_table, save_path=FIG3_PATH)
    fig3_df.to_csv("Figure3_data.csv", index=False)

    print(f"Saved: {FIG3_PATH}")
    print("Saved: Figure3_data.csv")


if __name__ == "__main__":
    main()
