from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

AltairSpecChart = alt.Chart | alt.LayerChart | alt.FacetChart

DATA_PATH = Path(__file__).resolve().parent / "房產資料集.csv"
LABEL_COL = "房屋總價_萬元"
LABEL_TITLE = "房屋總價 (萬元)"
DISTRICT_COL = "行政區域"
DISTRICT_ORDER = ["大安區", "信義區", "板橋區"]
VIEW_OPTIONS = ["總覽比較（2×2）", "單一特徵深度分析", "相關係數與資料結構"]


@dataclass(frozen=True)
class FeatureSpec:
    """定義房產資料集的特徵規格與顯示名稱。"""

    column: str
    label: str
    axis_title: str
    unit: str
    kind: str
    dtype_note: str
    value_format: str


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "建築坪數": FeatureSpec(
        column="建築坪數",
        label="建築坪數",
        axis_title="建築坪數 (坪)",
        unit="坪",
        kind="數值型",
        dtype_note="float64",
        value_format=".1f",
    ),
    "屋齡_年": FeatureSpec(
        column="屋齡_年",
        label="屋齡",
        axis_title="屋齡 (年)",
        unit="年",
        kind="數值型",
        dtype_note="int64",
        value_format=".1f",
    ),
    "捷運距離_公尺": FeatureSpec(
        column="捷運距離_公尺",
        label="捷運距離",
        axis_title="捷運距離 (公尺)",
        unit="公尺",
        kind="數值型",
        dtype_note="int64",
        value_format=",.0f",
    ),
    "行政區域": FeatureSpec(
        column="行政區域",
        label="行政區域",
        axis_title="行政區域",
        unit="類別",
        kind="類別型",
        dtype_note="str / object",
        value_format="",
    ),
}

NUMERIC_FEATURE_KEYS = ["建築坪數", "屋齡_年", "捷運距離_公尺"]
ALL_FEATURE_KEYS = ["建築坪數", "屋齡_年", "捷運距離_公尺", "行政區域"]


@dataclass(frozen=True)
class RegressionStats:
    """儲存單一數值特徵與標籤的線性關係統計量。"""

    slope: float
    intercept: float
    r: float
    r2: float
    x_min: float
    x_max: float


@st.cache_data
def load_housing_data() -> pd.DataFrame:
    """讀取房產資料集並保持原始欄位型態。"""
    return pd.read_csv(DATA_PATH)


def compute_linear_stats(
    df: pd.DataFrame, feature_col: str
) -> RegressionStats | None:
    """計算指定數值特徵與房屋總價的線性迴歸與 Pearson 相關係數。"""
    if len(df) < 2:
        return None

    x = df[feature_col].to_numpy(dtype=float)
    y = df[LABEL_COL].to_numpy(dtype=float)

    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x_std == 0.0 or y_std == 0.0:
        return None

    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    return RegressionStats(
        slope=float(slope),
        intercept=float(intercept),
        r=r,
        r2=r * r,
        x_min=float(np.min(x)),
        x_max=float(np.max(x)),
    )


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """彙整所有數值特徵與房屋總價的相關係數，並依絕對值由大到小排序。"""
    rows: list[dict[str, Any]] = []
    for key in NUMERIC_FEATURE_KEYS:
        spec = FEATURE_SPECS[key]
        stats = compute_linear_stats(df, key)
        if stats is None:
            continue
        rows.append(
            {
                "特徵欄位": key,
                "特徵名稱": spec.label,
                "r": stats.r,
                "abs_r": abs(stats.r),
                "r2": stats.r2,
                "slope": stats.slope,
                "方向": "正相關" if stats.r >= 0 else "負相關",
                "標籤文字": f"{stats.r:+.2f}",
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "特徵欄位",
                "特徵名稱",
                "r",
                "abs_r",
                "r2",
                "slope",
                "方向",
                "標籤文字",
            ]
        )

    return pd.DataFrame(rows).sort_values("abs_r", ascending=False).reset_index(drop=True)


def shared_tooltips() -> list[alt.Tooltip]:
    """建立所有房產圖表共用的完整懸停提示欄位。"""
    return [
        alt.Tooltip(f"{DISTRICT_COL}:N", title="行政區域"),
        alt.Tooltip("建築坪數:Q", title="建築坪數 (坪)", format=".1f"),
        alt.Tooltip("屋齡_年:Q", title="屋齡 (年)", format=".0f"),
        alt.Tooltip("捷運距離_公尺:Q", title="捷運距離 (公尺)", format=",.0f"),
        alt.Tooltip(f"{LABEL_COL}:Q", title="房屋總價 (萬元)", format=",.0f"),
    ]


def build_numeric_chart(
    df: pd.DataFrame,
    spec: FeatureSpec,
    show_trendline: bool,
    stats: RegressionStats | None,
    height: int = 280,
) -> AltairSpecChart:
    """繪製數值特徵對房屋總價的 Altair 散佈圖，並可選疊加線性趨勢線。"""
    scatter = (
        alt.Chart(df)
        .mark_circle(size=120, opacity=0.88)
        .encode(
            x=alt.X(
                f"{spec.column}:Q",
                title=spec.axis_title,
                scale=alt.Scale(zero=False, padding=12),
            ),
            y=alt.Y(
                f"{LABEL_COL}:Q",
                title=LABEL_TITLE,
                scale=alt.Scale(zero=False, padding=12),
            ),
            color=alt.Color(
                f"{DISTRICT_COL}:N",
                title="行政區域",
                scale=alt.Scale(domain=DISTRICT_ORDER),
            ),
            tooltip=shared_tooltips(),
        )
    )

    if show_trendline and stats is not None:
        line_df = pd.DataFrame(
            {
                spec.column: [stats.x_min, stats.x_max],
                LABEL_COL: [
                    stats.slope * stats.x_min + stats.intercept,
                    stats.slope * stats.x_max + stats.intercept,
                ],
            }
        )
        trendline = (
            alt.Chart(line_df)
            .mark_line(strokeDash=[6, 4], strokeWidth=2.5, opacity=0.75)
            .encode(
                x=alt.X(f"{spec.column}:Q"),
                y=alt.Y(f"{LABEL_COL}:Q"),
            )
        )
        return alt.layer(scatter, trendline).properties(height=height).interactive()

    return scatter.properties(height=height).interactive()


def build_district_chart(df: pd.DataFrame, height: int = 280) -> AltairSpecChart:
    """繪製行政區域平均房屋總價長條圖，並疊加各筆房產散點。"""
    active_districts = [d for d in DISTRICT_ORDER if d in df[DISTRICT_COL].unique()]
    summary_df = (
        df.groupby(DISTRICT_COL, as_index=False)
        .agg(平均總價=(LABEL_COL, "mean"), 樣本數=(LABEL_COL, "count"))
    )
    summary_df["平均標註"] = summary_df["平均總價"].map(lambda v: f"{v:,.0f} 萬")

    bars = (
        alt.Chart(summary_df)
        .mark_bar(opacity=0.28, cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=44)
        .encode(
            x=alt.X(
                f"{DISTRICT_COL}:N",
                title="行政區域",
                sort=active_districts,
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("平均總價:Q", title=LABEL_TITLE),
            color=alt.Color(
                f"{DISTRICT_COL}:N",
                title="行政區域",
                scale=alt.Scale(domain=DISTRICT_ORDER),
            ),
            tooltip=[
                alt.Tooltip(f"{DISTRICT_COL}:N", title="行政區域"),
                alt.Tooltip("樣本數:Q", title="樣本數"),
                alt.Tooltip("平均總價:Q", title="平均總價 (萬元)", format=",.1f"),
            ],
        )
    )

    labels = (
        alt.Chart(summary_df)
        .mark_text(dy=-10, fontWeight="bold", fontSize=12)
        .encode(
            x=alt.X(f"{DISTRICT_COL}:N", sort=active_districts),
            y=alt.Y("平均總價:Q"),
            text=alt.Text("平均標註:N"),
            color=alt.Color(
                f"{DISTRICT_COL}:N",
                scale=alt.Scale(domain=DISTRICT_ORDER),
                legend=None,
            ),
        )
    )

    points = (
        alt.Chart(df)
        .mark_circle(size=105, opacity=0.95)
        .encode(
            x=alt.X(f"{DISTRICT_COL}:N", sort=active_districts),
            y=alt.Y(f"{LABEL_COL}:Q"),
            color=alt.Color(
                f"{DISTRICT_COL}:N",
                scale=alt.Scale(domain=DISTRICT_ORDER),
                legend=None,
            ),
            tooltip=shared_tooltips(),
        )
    )

    return alt.layer(bars, points, labels).properties(height=height)


def build_correlation_chart(corr_df: pd.DataFrame) -> AltairSpecChart:
    """繪製數值特徵與房屋總價 Pearson 相關係數排行水平長條圖。"""
    bars = (
        alt.Chart(corr_df)
        .mark_bar(cornerRadiusEnd=4, size=28)
        .encode(
            y=alt.Y(
                "特徵名稱:N",
                sort=alt.EncodingSortField(field="abs_r", order="descending"),
                title=None,
            ),
            x=alt.X(
                "r:Q",
                title="Pearson 相關係數 (r)",
                scale=alt.Scale(domain=[-1.05, 1.05]),
            ),
            color=alt.Color("方向:N", title="相關方向"),
            tooltip=[
                alt.Tooltip("特徵欄位:N", title="特徵欄位"),
                alt.Tooltip("r:Q", title="相關係數 r", format="+.3f"),
                alt.Tooltip("r2:Q", title="決定係數 R²", format=".3f"),
                alt.Tooltip("slope:Q", title="線性斜率", format="+.2f"),
            ],
        )
    )

    zero_rule = (
        alt.Chart(pd.DataFrame({"x": [0]}))
        .mark_rule(strokeDash=[4, 4], opacity=0.6)
        .encode(x="x:Q")
    )

    text_pos = (
        alt.Chart(corr_df[corr_df["r"] >= 0])
        .mark_text(align="left", dx=6, fontWeight="bold")
        .encode(
            y=alt.Y(
                "特徵名稱:N",
                sort=alt.EncodingSortField(field="abs_r", order="descending"),
            ),
            x=alt.X("r:Q"),
            text=alt.Text("標籤文字:N"),
        )
    )

    text_neg = (
        alt.Chart(corr_df[corr_df["r"] < 0])
        .mark_text(align="right", dx=-6, fontWeight="bold")
        .encode(
            y=alt.Y(
                "特徵名稱:N",
                sort=alt.EncodingSortField(field="abs_r", order="descending"),
            ),
            x=alt.X("r:Q"),
            text=alt.Text("標籤文字:N"),
        )
    )

    return alt.layer(zero_rule, bars, text_pos, text_neg).properties(height=240)


def interpret_correlation(spec: FeatureSpec, stats: RegressionStats | None) -> str:
    """將相關係數與斜率轉換為易讀的分析解讀。"""
    if stats is None:
        return "目前篩選後的樣本數不足 2 筆（或特徵數值完全相同），無法計算線性趨勢與相關強度。"

    abs_r = abs(stats.r)
    if abs_r >= 0.7:
        strength = "高度"
    elif abs_r >= 0.4:
        strength = "中度"
    else:
        strength = "低度"

    direction = "正相關" if stats.r >= 0 else "負相關"
    change_verb = "增加" if stats.slope >= 0 else "減少"
    return (
        f"**{spec.label}**與房屋總價呈**{strength}{direction}**（$r = {stats.r:+.2f}$），"
        f"線性解釋力 $R^2 = {stats.r2:.2f}$。在此樣本範圍內，{spec.label}每增加 1 {spec.unit}，"
        f"房屋總價平均約{change_verb} **{abs(stats.slope):,.1f} 萬元**。"
    )


def build_dataframe_config() -> dict[str, Any]:
    """建立房產明細表的欄位格式設定。"""
    return {
        "建築坪數": st.column_config.NumberColumn("建築坪數 (坪)", format="%.1f 坪"),
        "屋齡_年": st.column_config.NumberColumn("屋齡 (年)", format="%d 年"),
        "行政區域": st.column_config.TextColumn("行政區域"),
        "捷運距離_公尺": st.column_config.NumberColumn("捷運距離 (公尺)", format="%,d 公尺"),
        LABEL_COL: st.column_config.NumberColumn("房屋總價 (萬元)", format="%,d 萬元"),
    }


def render_numeric_card(
    df: pd.DataFrame, key: str, show_trendline: bool
) -> None:
    """渲染 2x2 總覽中的單張數值特徵比較卡片。"""
    spec = FEATURE_SPECS[key]
    stats = compute_linear_stats(df, key)
    with st.container(border=True):
        st.subheader(f":material/analytics: {spec.label} vs 房屋總價")
        chart = build_numeric_chart(df, spec, show_trendline, stats, height=270)
        st.altair_chart(
            chart,
            alt=f"{spec.label}與房屋總價關係散佈圖，共 {len(df)} 筆資料",
        )
        if stats is not None:
            st.caption(
                f"Pearson r = {stats.r:+.2f} ｜ 決定係數 R² = {stats.r2:.2f} ｜ "
                f"斜率：{stats.slope:+.1f} 萬元/{spec.unit}"
            )
        else:
            st.caption("樣本數不足或數值無變化，無法計算線性相關與趨勢線。")


def render_district_card(df: pd.DataFrame) -> None:
    """渲染 2x2 總覽中的行政區域比較卡片。"""
    with st.container(border=True):
        st.subheader(":material/location_city: 行政區域 vs 房屋總價")
        chart = build_district_chart(df, height=270)
        st.altair_chart(
            chart,
            alt=f"各行政區域平均房屋總價長條圖與個別物件分佈，共 {len(df)} 筆資料",
        )
        district_means_df = cast(
            pd.DataFrame,
            df.groupby(DISTRICT_COL, as_index=False)
            .agg(平均總價=(LABEL_COL, "mean"))
            .sort_values(by="平均總價", ascending=False),
        )
        top_district = str(district_means_df.iloc[0][DISTRICT_COL])
        top_mean = float(district_means_df.iloc[0]["平均總價"])
        st.caption(f"目前平均總價最高：{top_district}（{top_mean:,.0f} 萬元）")


st.set_page_config(
    page_title="房產特徵與總價關係儀表板",
    page_icon=":material/real_estate_agent:",
    layout="wide",
)

raw_df = load_housing_data()

st.title(":material/real_estate_agent: 房產特徵與房屋總價比較儀表板")
st.caption(
    "資料來源：`房產資料集.csv`（共 10 筆資料），比較標籤（Label：`房屋總價_萬元`）"
    "與 4 個特徵（Features：`建築坪數`、`屋齡_年`、`捷運距離_公尺`、`行政區域`）的關係。"
)

with st.container(border=True):
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(
        [1.35, 0.75, 1.9], vertical_alignment="bottom"
    )
    with ctrl_col1:
        selected_districts = st.pills(
            "篩選行政區域",
            options=DISTRICT_ORDER,
            selection_mode="multi",
            default=DISTRICT_ORDER,
            key="district_filter",
        )
    with ctrl_col2:
        show_trendline = st.toggle(
            "顯示線性趨勢線",
            value=True,
            key="show_trendline",
            help="針對數值特徵疊加最小平方法線性迴歸趨勢線",
        )
    with ctrl_col3:
        view_mode = st.segmented_control(
            "檢視模式",
            options=VIEW_OPTIONS,
            selection_mode="single",
            default=VIEW_OPTIONS[0],
            required=True,
            key="view_mode",
        )

if not selected_districts:
    st.info(
        "請在上方「篩選行政區域」至少選擇一個行政區域，以顯示房產比較圖表與統計摘要。",
        icon=":material/filter_alt:",
        title="尚未選擇行政區域",
    )
    st.stop()

filtered_df = cast(
    pd.DataFrame,
    raw_df.loc[raw_df[DISTRICT_COL].isin(selected_districts)].copy(),
)
corr_df = compute_correlations(filtered_df)

price_values = filtered_df[LABEL_COL].to_numpy(dtype=float)
avg_price = float(np.mean(price_values))
min_price = float(np.min(price_values))
max_price = float(np.max(price_values))
if not corr_df.empty:
    top_corr_name = str(corr_df.iloc[0]["特徵名稱"])
    top_corr_val = float(corr_df.iloc[0]["r"])
    top_corr_display = f"{top_corr_name} ({top_corr_val:+.2f})"
else:
    top_corr_display = "樣本不足"

with st.container(horizontal=True):
    st.metric(
        "篩選樣本數",
        f"{len(filtered_df)} / {len(raw_df)} 筆",
        icon=":material/dataset:",
        border=True,
    )
    st.metric(
        "平均房屋總價",
        f"{avg_price:,.0f} 萬元",
        icon=":material/payments:",
        border=True,
    )
    st.metric(
        "房屋總價區間",
        f"{min_price:,.0f} – {max_price:,.0f} 萬",
        icon=":material/swap_vert:",
        border=True,
    )
    st.metric(
        "最強相關數值特徵",
        top_corr_display,
        icon=":material/trending_up:",
        border=True,
    )

if view_mode == VIEW_OPTIONS[0]:
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        render_numeric_card(filtered_df, "建築坪數", show_trendline)
    with row1_col2:
        render_numeric_card(filtered_df, "屋齡_年", show_trendline)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        render_numeric_card(filtered_df, "捷運距離_公尺", show_trendline)
    with row2_col2:
        render_district_card(filtered_df)

elif view_mode == VIEW_OPTIONS[1]:
    selected_feature = st.segmented_control(
        "選擇要深入比較的特徵",
        options=ALL_FEATURE_KEYS,
        format_func=lambda k: FEATURE_SPECS[k].label,
        selection_mode="single",
        default="建築坪數",
        required=True,
        key="selected_feature",
    )
    assert selected_feature is not None
    spec = FEATURE_SPECS[selected_feature]

    chart_col, stat_col = st.columns([2.8, 1.4])
    if spec.kind == "數值型":
        stats = compute_linear_stats(filtered_df, spec.column)
        with chart_col:
            with st.container(border=True):
                st.subheader(f":material/show_chart: {spec.label}與房屋總價深度比較")
                detail_chart = build_numeric_chart(
                    filtered_df, spec, show_trendline, stats, height=410
                )
                st.altair_chart(
                    detail_chart,
                    alt=f"{spec.label}與房屋總價關係放大散佈圖",
                )
                if stats is not None:
                    sign = "+" if stats.intercept >= 0 else "-"
                    st.caption(
                        f"線性迴歸方程式：房屋總價 ≈ {stats.slope:+.2f} × {spec.label} "
                        f"{sign} {abs(stats.intercept):,.1f}"
                    )

        with stat_col:
            with st.container(border=True):
                st.subheader(":material/summarize: 統計摘要與解讀")
                feature_values = filtered_df[spec.column].to_numpy(dtype=float)
                summary_rows = {
                    "特徵型態": f"{spec.kind}（單位：{spec.unit}）",
                    "平均值": f"{float(np.mean(feature_values)):{spec.value_format}} {spec.unit}",
                    "最小值 / 最大值": (
                        f"{float(np.min(feature_values)):{spec.value_format}} ～ "
                        f"{float(np.max(feature_values)):{spec.value_format}} {spec.unit}"
                    ),
                    "Pearson r": f"{stats.r:+.3f}" if stats else "無法計算",
                    "決定係數 R²": f"{stats.r2:.3f}" if stats else "無法計算",
                    "迴歸斜率": (
                        f"{stats.slope:+.1f} 萬/{spec.unit}" if stats else "無法計算"
                    ),
                }
                st.table(
                    summary_rows,
                    border="horizontal",
                    alt=f"{spec.label}統計摘要表",
                )
                st.markdown(interpret_correlation(spec, stats))
    else:
        district_summary = cast(
            pd.DataFrame,
            filtered_df.groupby(DISTRICT_COL, as_index=False)
            .agg(
                樣本數=(LABEL_COL, "count"),
                平均總價=(LABEL_COL, "mean"),
                最低總價=(LABEL_COL, "min"),
                最高總價=(LABEL_COL, "max"),
                平均坪數=("建築坪數", "mean"),
            )
            .sort_values(by="平均總價", ascending=False)
            .reset_index(drop=True),
        )
        with chart_col:
            with st.container(border=True):
                st.subheader(":material/bar_chart: 各行政區域房價分佈與均價比較")
                st.altair_chart(
                    build_district_chart(filtered_df, height=410),
                    alt="各行政區域平均房屋總價長條圖與個別房產散點圖",
                )

        with stat_col:
            with st.container(border=True):
                st.subheader(":material/summarize: 各區統計與差異解讀")
                st.dataframe(
                    district_summary,
                    hide_index=True,
                    column_config={
                        "行政區域": st.column_config.TextColumn("區域"),
                        "樣本數": st.column_config.NumberColumn("筆數", format="%d 筆"),
                        "平均總價": st.column_config.NumberColumn("均價", format="%,.0f 萬"),
                        "最低總價": st.column_config.NumberColumn("最低", format="%,d 萬"),
                        "最高總價": st.column_config.NumberColumn("最高", format="%,d 萬"),
                        "平均坪數": st.column_config.NumberColumn("均坪", format="%.1f 坪"),
                    },
                    alt="各行政區域房價與坪數統計表",
                )
                top_row = district_summary.iloc[0]
                low_row = district_summary.iloc[-1]
                if len(district_summary) > 1:
                    gap = float(top_row["平均總價"]) - float(low_row["平均總價"])
                    st.markdown(
                        f"**{top_row[DISTRICT_COL]}** 平均總價最高"
                        f"（**{float(top_row['平均總價']):,.0f} 萬元**），"
                        f"與最低的 **{low_row[DISTRICT_COL]}** 相差 **{gap:,.0f} 萬元**。"
                    )
                else:
                    st.markdown(
                        f"目前僅檢視 **{top_row[DISTRICT_COL]}**，"
                        f"平均總價為 **{float(top_row['平均總價']):,.0f} 萬元**。"
                    )

    with st.container(border=True):
        st.subheader(f":material/table_view: 篩選後明細資料（依 {spec.label} 檢視）")
        display_df = cast(
            pd.DataFrame, filtered_df.sort_values(by=LABEL_COL, ascending=False)
        )
        st.dataframe(
            display_df,
            hide_index=True,
            column_config=build_dataframe_config(),
            alt="依目前篩選條件呈現的房產明細表",
        )

else:
    left_col, right_col = st.columns([1.25, 1.0])
    with left_col:
        with st.container(border=True):
            st.subheader(":material/leaderboard: 數值特徵與房屋總價相關強度排行")
            if corr_df.empty:
                st.info(
                    "目前篩選樣本數不足 2 筆，無法計算相關係數排行。請勾選更多行政區域。",
                    icon=":material/info:",
                    title="無法計算相關係數",
                )
            else:
                st.altair_chart(
                    build_correlation_chart(corr_df),
                    alt="各數值特徵與房屋總價 Pearson 相關係數排行水平條狀圖",
                )
                st.caption(
                    "相關係數 r 介於 -1 到 +1：正值代表同向變動，負值代表反向變動，絕對值越接近 1 線性關係越強。"
                )

    with right_col:
        with st.container(border=True):
            st.subheader(":material/schema: 特徵矩陣 X 與標籤向量 y 結構")
            shape_col1, shape_col2 = st.columns(2)
            with shape_col1:
                st.metric(
                    "特徵矩陣 X 形狀",
                    f"({len(filtered_df)}, {len(ALL_FEATURE_KEYS)})",
                    border=True,
                )
            with shape_col2:
                st.metric(
                    "標籤向量 y 形狀",
                    f"({len(filtered_df)},)",
                    border=True,
                )

            schema_df = pd.DataFrame(
                [
                    {
                        "欄位名稱": spec.column,
                        "資料角色": "特徵 Feature (X)",
                        "特徵類型": spec.kind,
                        "Pandas dtype": str(filtered_df[spec.column].dtype),
                        "單位": spec.unit,
                    }
                    for spec in FEATURE_SPECS.values()
                ]
                + [
                    {
                        "欄位名稱": LABEL_COL,
                        "資料角色": "標籤 Label (y)",
                        "特徵類型": "連續數值",
                        "Pandas dtype": str(filtered_df[LABEL_COL].dtype),
                        "單位": "萬元",
                    }
                ]
            )
            st.dataframe(
                schema_df,
                hide_index=True,
                alt="特徵矩陣 X 與標籤向量 y 欄位型態一覽表",
            )

    with st.container(border=True):
        st.subheader(":material/table_chart: 房產資料集完整明細")
        st.dataframe(
            filtered_df,
            hide_index=True,
            column_config=build_dataframe_config(),
            alt="房產資料集篩選後完整資料表",
        )
