import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import holidays
from scipy import stats
from scipy.interpolate import CubicSpline
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss, pacf, grangercausalitytests
from statsmodels.tsa.adfvalues import mackinnonp
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.common import (
    ROOT,
    SEED,
    save_table,
    save_figure,
    save_model,
    load_model,
    save_json,
    file_sha256,
)


# mô tả chuỗi gốc và vẽ giá, tự tương quan, thống kê trượt
def run_eda(prices):
    series = prices["V"]
    summary = prices.describe().T
    summary["missing"] = prices.isna().sum()
    save_table(summary, "ts_summary")
    print(f"Date range: {series.index.min().date()} to {series.index.max().date()}")
    print(f"Trading sessions: {len(series)}")
    series.plot(figsize=(12, 4), title="Visa closing price", ylabel="Price")
    save_figure("ts_price")
    lag_count = int(min(10 * np.log10(len(series)), len(series) / 5))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(series, lags=lag_count, ax=axes[0])
    plot_pacf(series, lags=lag_count, method="ywm", ax=axes[1])
    save_figure("ts_acf_pacf")
    figure, axes = plt.subplots(2, 1, figsize=(12, 7))
    for window in [5, 21, 63]:
        series.rolling(window).mean().plot(ax=axes[0], label=f"Mean {window}")
        series.rolling(window).std().plot(ax=axes[1], label=f"Std {window}")
    axes[0].legend()
    axes[1].legend()
    save_figure("ts_rolling")
    # đo biến động ngày và kiểm tra nhịp tuần sau khi loại xu hướng mức giá
    returns = np.log(series).diff().dropna()
    annual = series.resample("YE").last().rename("last_close").to_frame()
    annual["daily_log_return_std"] = returns.resample("YE").std()
    annual.index = annual.index.year
    save_table(annual, "ts_eda_by_year")
    weekly = []
    for lag in [1, 5, 10, 20]:
        weekly.append(
            {"lag": lag, "price_acf": series.autocorr(lag), "return_acf": returns.autocorr(lag)}
        )
    save_table(pd.DataFrame(weekly).set_index("lag"), "ts_eda_lag_summary")
    return summary


# che 5 phần trăm điểm nội bộ và đo sai số trên cùng các điểm bị che
def compare_interpolation(series):
    generator = np.random.default_rng(SEED)
    hidden_positions = np.sort(
        generator.choice(np.arange(1, len(series) - 1), int(len(series) * 0.05), replace=False)
    )
    observed = series.copy()
    observed.iloc[hidden_positions] = np.nan
    save_table(
        pd.DataFrame(
            {
                "date": series.index[hidden_positions],
                "truth": series.iloc[hidden_positions].to_numpy(),
            }
        ),
        "ts_hidden_points",
    )
    numeric_index = pd.Series(observed.to_numpy(), index=np.arange(len(series)))
    # spline tự nhiên có độ cong bằng không ở hai đầu và khác lựa chọn mặc định của polynomial bậc ba
    known = numeric_index.dropna()
    spline = CubicSpline(known.index, known.to_numpy(), bc_type="natural")
    spline_values = pd.Series(spline(numeric_index.index), index=numeric_index.index)
    restored = {
        "forward_fill": numeric_index.ffill(),
        "linear": numeric_index.interpolate(method="linear"),
        "polynomial_2": numeric_index.interpolate(method="polynomial", order=2),
        "polynomial_3": numeric_index.interpolate(method="polynomial", order=3),
        "cubic_spline": spline_values,
    }
    rows = []
    predictions = pd.DataFrame(
        {"truth": series.to_numpy(), "observed": observed.to_numpy()}, index=series.index
    )
    for name, values in restored.items():
        error = values.iloc[hidden_positions].to_numpy() - series.iloc[hidden_positions].to_numpy()
        # kiểm định theo thứ tự điểm bị che, không coi đây là khoảng cách phiên đều
        ljung_box = acorr_ljungbox(error, lags=[10], return_df=True)
        rows.append(
            {
                "method": name,
                "mae": np.abs(error).mean(),
                "rmse": np.sqrt(np.mean(error**2)),
                "restored": np.isfinite(error).sum(),
                "lb_stat": ljung_box["lb_stat"].iloc[0],
                "lb_pvalue": ljung_box["lb_pvalue"].iloc[0],
            }
        )
        predictions[name] = values.to_numpy()
    scores = save_table(pd.DataFrame(rows).set_index("method"), "ts_interpolation")
    predictions.iloc[:150].plot(figsize=(12, 5), title="Interpolation on the first 150 sessions")
    save_figure("ts_interpolation")
    return scores


# tính kiểm định Phillips-Perron dạng tau với hằng số và phương sai Newey-West
def phillips_perron(series):
    values = np.asarray(series, dtype=float)
    # trừ trung bình để hồi quy ổn định hơn, không làm đổi kiểm định có hằng số
    centered = values - values.mean()
    regression = sm.OLS(centered[1:], sm.add_constant(centered[:-1])).fit()
    residuals = regression.resid
    sample_count = len(residuals)
    bandwidth = min(int(np.ceil(12 * (len(values) / 100) ** 0.25)), sample_count - 1)
    short_variance = np.dot(residuals, residuals) / sample_count
    long_variance = short_variance
    # cộng hiệp phương sai có trọng số Bartlett vào phương sai dài hạn
    for lag in range(1, bandwidth + 1):
        weight = 1 - lag / (bandwidth + 1)
        covariance = np.dot(residuals[lag:], residuals[:-lag]) / sample_count
        long_variance += 2 * weight * covariance
    residual_variance = np.dot(residuals, residuals) / regression.df_resid
    coefficient_error = regression.bse[1]
    # hiệu chỉnh thống kê t của hệ số trễ bằng phương sai dài hạn
    statistic = (
        np.sqrt(short_variance / long_variance) * (regression.params[1] - 1) / coefficient_error
    )
    statistic -= (
        0.5
        * (long_variance - short_variance)
        / np.sqrt(long_variance)
        * sample_count
        * coefficient_error
        / np.sqrt(residual_variance)
    )
    pvalue = mackinnonp(statistic, regression="c", N=1)
    return float(statistic), float(pvalue), bandwidth


# kiểm định ADF, KPSS và PP cho một chuỗi không có giá trị thiếu
def stationarity_tests(series, name):
    values = series.dropna()
    adf_result = adfuller(values, regression="c", autolag="AIC")
    # giữ thông báo về giới hạn p-value của KPSS ở ngay cạnh bảng kết quả
    with warnings.catch_warnings(record=True) as kpss_warnings:
        kpss_result = kpss(values, regression="c", nlags="auto")
    for warning in kpss_warnings:
        print(f"KPSS warning for {name}: {str(warning.message).strip()}")
    pp_statistic, pp_pvalue, bandwidth = phillips_perron(values)
    return {
        "series": name,
        "adf_stat": adf_result[0],
        "adf_pvalue": adf_result[1],
        "kpss_stat": kpss_result[0],
        "kpss_pvalue": kpss_result[1],
        "pp_stat": pp_statistic,
        "pp_pvalue": pp_pvalue,
        "pp_bandwidth": bandwidth,
        "stationary_agreement": adf_result[1] < 0.05 and kpss_result[1] > 0.05 and pp_pvalue < 0.05,
    }


# so sánh các biến đổi tính dừng trong phân tích hồi cứu
def compare_stationarity(series):
    box_cox_values, box_cox_lambda = stats.boxcox(series.to_numpy())
    transformed = {
        "original": series,
        "difference_1": series.diff(),
        "difference_2": series.diff().diff(),
        "log": np.log(series),
        "box_cox": pd.Series(box_cox_values, index=series.index),
        "log_return": np.log(series).diff(),
    }
    rows = []
    for name, values in transformed.items():
        rows.append(stationarity_tests(values, name))
    table = save_table(pd.DataFrame(rows).set_index("series"), "ts_stationarity")
    print(f"Box-Cox lambda: {box_cox_lambda:.6f}")
    pd.DataFrame(transformed).plot(subplots=True, figsize=(12, 12), legend=True)
    save_figure("ts_stationarity")
    return table


# phân rã với chu kỳ năm phiên và quy phần dư về cùng đơn vị giá
def compare_decomposition(series):
    decompositions = {
        "additive": seasonal_decompose(series, model="additive", period=5),
        "multiplicative": seasonal_decompose(series, model="multiplicative", period=5),
        "stl": STL(series, period=5, robust=True).fit(),
    }
    errors = {}
    for name, result in decompositions.items():
        if name == "multiplicative":
            errors[name] = series - result.trend * result.seasonal
        else:
            errors[name] = result.resid
    common_errors = pd.DataFrame(errors).dropna()
    ratios = common_errors.var() / series.loc[common_errors.index].var()
    rows = []
    for name, result in decompositions.items():
        rows.append(
            {
                "method": name,
                "residual_variance_ratio": ratios[name],
                "valid_sessions": len(common_errors),
                "period": 5,
            }
        )
        result.plot()
        save_figure(f"ts_decomposition_{name}")
    stl_result = decompositions["stl"]
    components = pd.DataFrame(
        {
            "close": series,
            "trend": stl_result.trend,
            "seasonal": stl_result.seasonal,
            "residual": stl_result.resid,
            "deseasonalized": series - stl_result.seasonal,
            "detrended": series - stl_result.trend,
        }
    )
    components.to_csv(ROOT / "data/processed/ts_decomposition.csv")
    return save_table(pd.DataFrame(rows).set_index("method"), "ts_decomposition"), components


# tạo đặc trưng lịch và thống kê chỉ dùng thông tin đến cuối phiên hiện tại
def calendar_rolling_features(series):
    features = pd.DataFrame(index=series.index)
    features["current_close"] = series
    features["weekday_sin"] = np.sin(2 * np.pi * series.index.dayofweek / 5)
    features["weekday_cos"] = np.cos(2 * np.pi * series.index.dayofweek / 5)
    features["month_sin"] = np.sin(2 * np.pi * (series.index.month - 1) / 12)
    features["month_cos"] = np.cos(2 * np.pi * (series.index.month - 1) / 12)
    us_holidays = holidays.US(years=range(series.index.min().year - 1, series.index.max().year + 2))
    holiday_flags = []
    before_holiday_flags = []
    after_holiday_flags = []
    for date in series.index:
        holiday_flags.append(int(date.date() in us_holidays))
        before_holiday = False
        after_holiday = False
        # xét ba ngày lịch quanh phiên hiện tại, không cần đọc giá tương lai
        for offset in range(1, 4):
            next_date = (date + pd.Timedelta(days=offset)).date()
            previous_date = (date - pd.Timedelta(days=offset)).date()
            if next_date in us_holidays:
                before_holiday = True
            if previous_date in us_holidays:
                after_holiday = True
        before_holiday_flags.append(int(before_holiday))
        after_holiday_flags.append(int(after_holiday))
    features["holiday"] = holiday_flags
    features["before_holiday"] = before_holiday_flags
    features["after_holiday"] = after_holiday_flags
    # dùng ngày làm việc cuối tháng và cuối quý như sự kiện lịch biết trước
    features["business_month_end"] = (
        series.index + pd.offsets.BMonthEnd(0) == series.index
    ).astype(int)
    features["business_quarter_end"] = (
        series.index + pd.offsets.BQuarterEnd(0) == series.index
    ).astype(int)
    for window in [5, 21, 63]:
        rolling = series.rolling(window)
        features[f"mean_{window}"] = rolling.mean()
        features[f"std_{window}"] = rolling.std()
        features[f"min_{window}"] = rolling.min()
        features[f"max_{window}"] = rolling.max()
        features[f"skew_{window}"] = rolling.skew()
    return features


# chọn số lag từ PACF của sai phân trong tập train
def choose_lag(train_series):
    correlations = pacf(train_series.diff().dropna(), nlags=30, method="ywm")
    threshold = 1.96 / np.sqrt(len(train_series) - 1)
    significant_lags = np.flatnonzero(np.abs(correlations[1:]) > threshold) + 1
    if len(significant_lags):
        lag_count = int(significant_lags.max())
    else:
        lag_count = 1
    print(f"PACF lag count selected on training data: {lag_count}")
    return lag_count


# lấy điểm cuối STL của từng cửa sổ quá khứ để tránh đọc thông tin tương lai
def causal_stl_features(series):
    components = pd.DataFrame(
        index=series.index,
        columns=["causal_trend", "causal_seasonal", "causal_residual"],
        dtype=float,
    )
    for position in range(62, len(series)):
        history = series.iloc[position - 62 : position + 1]
        result = STL(history, period=5, robust=False).fit()
        components.iloc[position] = [
            result.trend.iloc[-1],
            result.seasonal.iloc[-1],
            result.resid.iloc[-1],
        ]
    return components


# ghép lag, lịch, thống kê và phân rã rồi gán nhãn phiên tiếp theo
def build_forecast_matrix(series):
    split_position = int(len(series) * 0.8)
    lag_count = choose_lag(series.iloc[:split_position])
    features = calendar_rolling_features(series)
    for lag in range(1, lag_count + 1):
        features[f"lag_{lag}"] = series.shift(lag)
    features = features.join(causal_stl_features(series))
    features["target_next_close"] = series.shift(-1)
    # lưu ngày nhãn để loại nhãn train chạm phiên đầu tiên của test
    features["target_date"] = pd.Series(series.index, index=series.index).shift(-1)
    matrix = features.dropna().copy()
    split_date = series.index[split_position]
    matrix["split"] = np.where(matrix["target_date"] < split_date, "train", "test")
    matrix.to_csv(ROOT / "data/processed/forecast_matrix.csv")
    return matrix, lag_count


# so sánh hai Random Forest dự báo thay đổi giá trên cùng một tập test
def forecast_change_models(train, test, feature_names, source_hash, retrain):
    name = "random_forest_change"
    model_path = ROOT / "models" / f"{name}.pkl.gz"
    lag_features = ["current_close"]
    for feature in feature_names:
        if feature.startswith("lag_"):
            lag_features.append(feature)
    feature_sets = {"lag_only": lag_features, "full": feature_names}
    train_dates = train.index.astype(str).tolist()
    if retrain:
        parameters = dict(
            n_estimators=150, max_depth=6, min_samples_leaf=25, random_state=SEED, n_jobs=2
        )
        cutoff = int(len(train) * 0.8)
        validation_train = train.iloc[:cutoff]
        validation = train.iloc[cutoff:]
        train_change = train["target_next_close"] - train["current_close"]
        validation_change = train_change.iloc[cutoff:]
        validation_rows = []
        models = {}
        for label, columns in feature_sets.items():
            model = RandomForestRegressor(**parameters)
            model.fit(validation_train[columns], train_change.iloc[:cutoff])
            predictions = model.predict(validation[columns])
            # dùng mức pha từ validation để giảm các biến động dự báo quá lớn
            for weight in [0.0, 0.25, 0.5, 1.0]:
                rmse = np.sqrt(mean_squared_error(validation_change, weight * predictions))
                validation_rows.append({"features": label, "weight": weight, "rmse": rmse})
            model.fit(train[columns], train_change)
            models[label] = model
        validation_scores = pd.DataFrame(validation_rows).sort_values("rmse", kind="stable")
        bundle = {
            "models": models,
            "feature_sets": feature_sets,
            "validation_scores": validation_scores,
            "source_sha256": source_hash,
            "train_dates": train_dates,
        }
        save_model(bundle, name)
    else:
        if not model_path.exists():
            from src.setup import download_models

            download_models()
        bundle = load_model(name)
        if (
            bundle["feature_sets"] != feature_sets
            or bundle["source_sha256"] != source_hash
            or bundle["train_dates"] != train_dates
        ):
            raise ValueError(
                "The saved change models do not match the current chronological split."
            )
    validation_scores = bundle["validation_scores"]
    save_table(validation_scores, "ts_forecast_validation")
    changes = {}
    for label, columns in feature_sets.items():
        changes[label] = bundle["models"][label].predict(test[columns])
    chosen = validation_scores.iloc[0]
    print(f"Selected using chronological validation: {chosen.to_dict()}")
    levels = test["current_close"].to_numpy()
    return {
        "change_forest_lag_only": levels + changes["lag_only"],
        "change_forest_full": levels + changes["full"],
        "validation_choice": levels + chosen["weight"] * changes[chosen["features"]],
    }


# train hoặc dùng lại Random Forest và so với dự báo lấy giá phiên hiện tại
def run_forecast(series, retrain=False):
    matrix, lag_count = build_forecast_matrix(series)
    feature_names = matrix.columns.drop(["target_next_close", "target_date", "split"]).tolist()
    train = matrix[matrix["split"] == "train"]
    test = matrix[matrix["split"] == "test"]
    model_path = ROOT / "models" / "random_forest.pkl.gz"
    source_hash = file_sha256(ROOT / "data/raw/nyse/prices-split-adjusted.csv")
    if not model_path.exists() and not retrain:
        # máy chấm tự tải model công khai, chỉ train lại khi được yêu cầu
        from src.setup import download_models

        download_models()
    if model_path.exists() and not retrain:
        bundle = load_model("random_forest")
        if bundle.get("source_sha256") != source_hash:
            raise ValueError("The saved forecasting model was trained on a different price file.")
        if (
            bundle["features"] != feature_names
            or bundle["train_dates"] != train.index.astype(str).tolist()
        ):
            raise ValueError("The saved forecasting model does not match the current experiment.")
        model = bundle["model"]
        print("Loaded the trained Random Forest model.")
    else:
        model = RandomForestRegressor(
            n_estimators=150, max_depth=12, min_samples_leaf=3, random_state=SEED, n_jobs=2
        )
        model.fit(train[feature_names], train["target_next_close"])
        save_model(
            {
                "model": model,
                "features": feature_names,
                "train_dates": train.index.astype(str).tolist(),
                "lag_count": lag_count,
                "source_sha256": source_hash,
            },
            "random_forest",
        )
        print("Random Forest training completed.")
    prediction = model.predict(test[feature_names])
    forecast_values = {
        "random_forest": prediction,
        "persistence": test["current_close"].to_numpy(),
    }
    forecast_values.update(forecast_change_models(train, test, feature_names, source_hash, retrain))
    rows = []
    for name, values in forecast_values.items():
        rows.append(
            {
                "model": name,
                "mae": mean_absolute_error(test["target_next_close"], values),
                "rmse": np.sqrt(mean_squared_error(test["target_next_close"], values)),
                "train_count": len(train),
                "test_count": len(test),
            }
        )
    predictions = pd.DataFrame(
        {
            "actual": test["target_next_close"],
            **forecast_values,
        }
    )
    predictions.index = pd.DatetimeIndex(test["target_date"])
    predictions.to_csv(ROOT / "results/metrics/ts_predictions.csv")
    predictions.plot(figsize=(12, 5), title="Next-session price forecast")
    save_figure("ts_forecast")
    save_json(
        {
            "seed": SEED,
            "lag_count": lag_count,
            "train_end": str(train.index.max()),
            "test_start": str(test.index.min()),
            "model_parameters": model.get_params(),
        },
        ROOT / "results/forecast_config.json",
    )
    return save_table(pd.DataFrame(rows).set_index("model"), "ts_forecast")


# so sánh ba cách phát hiện dị thường trên chuỗi và cửa sổ trượt
def compare_anomalies(series, prices=None):
    result = STL(series, period=5, robust=True).fit()
    deseasonalized = series - result.seasonal
    zscore_mask = np.abs(stats.zscore(deseasonalized)) > 3
    residual_mask = np.abs(stats.zscore(result.resid)) > 3
    features = calendar_rolling_features(series).dropna()
    forest = IsolationForest(contamination=0.05, random_state=SEED, n_estimators=100)
    forest_mask = pd.Series(False, index=series.index)
    forest_mask.loc[features.index] = forest.fit_predict(features) == -1
    masks = pd.DataFrame(
        {"zscore": zscore_mask, "isolation_forest": forest_mask, "stl_residual": residual_mask},
        index=series.index,
    )
    # so sánh trên cùng các phiên đã đủ lịch sử để tính mọi đặc trưng
    masks = masks.loc[features.index]
    summary = pd.DataFrame({"count": masks.sum(), "ratio": masks.mean()})
    summary["evaluated_sessions"] = len(masks)
    overlap = pd.DataFrame(index=masks.columns, columns=masks.columns, dtype=float)
    for first in masks:
        for second in masks:
            union = (masks[first] | masks[second]).sum()
            if union == 0:
                overlap.loc[first, second] = 1.0
            else:
                overlap.loc[first, second] = (masks[first] & masks[second]).sum() / union
    figure, axes = plt.subplots(3, 1, figsize=(12, 9))
    for axis, name in zip(axes, masks):
        axis.plot(series.index, series, linewidth=0.8)
        flagged_dates = masks.index[masks[name]]
        axis.scatter(flagged_dates, series.loc[flagged_dates], color="red", s=12)
        axis.set_title(name)
    save_figure("ts_anomalies")
    save_table(overlap, "ts_anomaly_jaccard")
    # lấy các phiên bị gắn cờ có biến động giá lớn nhất để đối chiếu với cổ phiếu cùng ngành
    returns = np.log(series).diff() * 100
    flagged = returns.loc[masks.index[masks.any(axis=1)]]
    case_dates = flagged.abs().nlargest(5).index
    cases = masks.loc[case_dates].copy()
    cases["visa_log_return_pct"] = returns.loc[case_dates]
    cases["stl_residual_value"] = result.resid.loc[case_dates]
    if prices is not None:
        peers = prices.drop(columns="V")
        peer_returns = (np.log(peers).diff() * 100).loc[case_dates]
        cases["peer_median_log_return_pct"] = peer_returns.median(axis=1)
        cases["peer_same_direction"] = (
            np.sign(peer_returns).eq(np.sign(cases["visa_log_return_pct"]), axis=0)
        ).sum(axis=1)
    save_table(cases, "ts_anomaly_cases")
    return save_table(summary, "ts_anomalies")


# kiểm định 12 hướng Granger trên log-return và hiệu chỉnh nhiều kiểm định
def run_granger(prices):
    returns = np.log(prices).diff().dropna()
    tests = pd.DataFrame([stationarity_tests(returns[name], name) for name in returns]).set_index(
        "series"
    )
    save_table(tests, "ts_granger_stationarity")
    if not tests["stationary_agreement"].all():
        print("Warning: stationarity tests do not fully agree for every return series.")
    rows = []
    # cố định năm lag tương ứng một tuần giao dịch, không chọn lag theo p-value
    for source in returns:
        for target in returns:
            if source == target:
                continue
            # dùng bảng kết quả riêng nên bỏ cảnh báo từ tùy chọn in cũ của statsmodels
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="verbose is deprecated", category=FutureWarning
                )
                results = grangercausalitytests(
                    returns[[target, source]], maxlag=[5], verbose=False
                )
            statistic, pvalue, denominator_df, numerator_df = results[5][0]["ssr_ftest"]
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "lag": 5,
                    "f_stat": statistic,
                    "pvalue": pvalue,
                }
            )
    table = pd.DataFrame(rows)
    table["reject_fdr"], table["adjusted_pvalue"], _, _ = multipletests(
        table["pvalue"], alpha=0.05, method="fdr_bh"
    )
    matrix = table.pivot(index="source", columns="target", values="adjusted_pvalue")
    sns.heatmap(matrix, annot=True, vmin=0, vmax=1, cmap="viridis")
    plt.title("Granger adjusted p-values: row predicts column")
    save_figure("ts_granger_heatmap")
    coordinates = {"V": (0, 1), "MA": (1, 1), "AXP": (0, 0), "JPM": (1, 0)}
    figure, axis = plt.subplots(figsize=(6, 5))
    for name, (horizontal, vertical) in coordinates.items():
        axis.text(
            horizontal,
            vertical,
            name,
            ha="center",
            va="center",
            bbox={"boxstyle": "circle", "facecolor": "lightblue"},
        )
    for row in table[table["reject_fdr"]].itertuples():
        axis.annotate(
            "",
            xy=coordinates[row.target],
            xytext=coordinates[row.source],
            arrowprops={
                "arrowstyle": "->",
                "shrinkA": 22,
                "shrinkB": 22,
                "connectionstyle": "arc3,rad=0.15",
            },
        )
    axis.set_xlim(-0.3, 1.3)
    axis.set_ylim(-0.3, 1.3)
    axis.set_axis_off()
    save_figure("ts_granger_graph")
    return save_table(table, "ts_granger")
