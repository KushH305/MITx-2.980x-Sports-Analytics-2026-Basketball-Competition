import pandas as pd

traj = pd.read_csv("0021500436_tracking.csv")

# Events already labeled
already_labeled = {99, 109, 112, 118, 164, 200, 203, 207}

# Summarize each event
event_summary = (
    traj.groupby("event_id")
    .agg(
        frames=("game_clock", "nunique"),
        total_rows=("player_id", "size"),
        clock_start=("game_clock", "max"),
        clock_end=("game_clock", "min")
    )
)

# Filter out labeled events and keep events with 25–85 frames
filtered_events = event_summary[
    (~event_summary.index.isin(already_labeled))
    & (event_summary["frames"] >= 25)
    & (event_summary["frames"] <= 85)
]

# Sort by frame count and get the 3 smallest
top_3_lowest = filtered_events.sort_values(
    ["frames", "event_id"],
    ascending=[True, True]
).head(3)

print("Top 3 lowest-frame events (25–85 frames, excluding labeled events):")
print(top_3_lowest)

# Optional: print just the event IDs
print("\nEvent IDs to label next:")
print(top_3_lowest.index.tolist())

# [487, 489, 566]