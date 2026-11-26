"""Step 3 - Exploratory data analysis.

    python -m src.explore_data

Creates three figures in reports/figures/ (also shown in the dashboard) and
prints a short summary. Everything here describes the SYNTHETIC dataset.
"""
import logging

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import pandas as pd

from src.common import FEATURES_CSV, FIGURES_DIR, TARGET

log = logging.getLogger(__name__)

NAVY, ACCENT, MUTED = "#0B1F3A", "#FF2E88", "#5A6577"
PEAK_HOURS = [7, 8, 9, 16, 17, 18]  # read off the hourly chart below


def violation_rate(df: pd.DataFrame, by) -> pd.DataFrame:
    return df.groupby(by, observed=True)[TARGET].agg(rate="mean", n="size").reset_index()


def style(ax, title, xlabel, ylabel) -> None:
    ax.set_title(title, color=NAVY, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=130)
    plt.close(fig)


def plot_by_hour(df: pd.DataFrame, overall: float) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    for is_weekend, label, color in [(False, "Weekday", NAVY), (True, "Weekend", ACCENT)]:
        part = df[(df["dispatch_dayofweek"] >= 5) == is_weekend]
        stats = violation_rate(part, "dispatch_hour")
        stats = stats[stats["n"] >= 10]  # hide hours with too few shipments to be meaningful
        ax.plot(stats["dispatch_hour"], stats["rate"], "o-", color=color, lw=2, label=label)
    ax.axhline(overall, ls="--", color=MUTED, lw=1, label=f"Overall ({overall:.0%})")
    ax.set_xticks(range(0, 24, 2))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False)
    style(ax, "SLA violation rate by planned dispatch hour (hours with <10 shipments hidden)",
          "Planned dispatch hour", "SLA violation rate")
    save(fig, "violation_by_hour.png")


def plot_by_route_and_carrier(df: pd.DataFrame, overall: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, column, title in [(axes[0], "route_id", "By route"), (axes[1], "carrier_name", "By carrier")]:
        stats = violation_rate(df, column).sort_values("rate")
        ax.barh(stats[column], stats["rate"], color=NAVY)
        for y, (rate, n) in enumerate(zip(stats["rate"], stats["n"])):
            ax.text(rate + 0.005, y, f"{rate:.0%} (n={n})", va="center", fontsize=8, color=NAVY)
        ax.axvline(overall, ls="--", color=ACCENT, lw=1)
        ax.set_xlim(0, stats["rate"].max() * 1.35)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        style(ax, title, "SLA violation rate", "")
    save(fig, "violation_by_route_carrier.png")


def plot_by_weather(df: pd.DataFrame) -> None:
    # Rush hours dominate the picture, so look at weather effects on off-peak shipments only.
    off_peak = df[~(df["dispatch_hour"].isin(PEAK_HOURS) & (df["dispatch_dayofweek"] < 5))].copy()
    off_peak["rain"] = pd.cut(off_peak["precipitation_mm"], [-0.01, 0, 0.5, 2, 100],
                              labels=["0 mm", "0-0.5 mm", "0.5-2 mm", ">2 mm"])
    off_peak["wind"] = pd.cut(off_peak["wind_speed_kmh"], [-0.01, 10, 20, 100],
                              labels=["<10 km/h", "10-20 km/h", ">20 km/h"])
    overall = off_peak[TARGET].mean()

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, column, title in [(axes[0], "rain", "Rain in dispatch hour"), (axes[1], "wind", "Wind in dispatch hour")]:
        stats = violation_rate(off_peak, column)
        ax.bar(stats[column].astype(str), stats["rate"], color=NAVY)
        for x, (rate, n) in enumerate(zip(stats["rate"], stats["n"])):
            ax.text(x, rate + 0.005, f"{rate:.0%}\nn={n}", ha="center", fontsize=8, color=NAVY,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=3)
        ax.axhline(overall, ls="--", color=ACCENT, lw=1)
        ax.set_ylim(0, max(stats["rate"].max() * 1.35, 0.1))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        style(ax, f"{title} (off-peak shipments only)", "", "SLA violation rate")
    save(fig, "violation_by_weather.png")


def main() -> None:
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"{FEATURES_CSV} not found. Run `python -m src.process_data` first.")
    df = pd.read_csv(FEATURES_CSV, parse_dates=["planned_dispatch"])
    overall = df[TARGET].mean()

    plot_by_hour(df, overall)
    plot_by_route_and_carrier(df, overall)
    plot_by_weather(df)

    peak = df["dispatch_hour"].isin(PEAK_HOURS) & (df["dispatch_dayofweek"] < 5)
    log.info("%d shipments from %s to %s | overall SLA violation rate %.1f%%",
             len(df), df["planned_dispatch"].min().date(), df["planned_dispatch"].max().date(), 100 * overall)
    log.info("Weekday rush hours: %.1f%% violated (%d shipments) | all other times: %.1f%% (%d shipments)",
             100 * df.loc[peak, TARGET].mean(), peak.sum(), 100 * df.loc[~peak, TARGET].mean(), (~peak).sum())
    log.info("Figures saved to %s", FIGURES_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
