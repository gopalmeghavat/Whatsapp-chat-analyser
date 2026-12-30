# ======================================================
# WHATSAPP CHAT ANALYZER
# Using Python, NumPy, Pandas and Matplotlib
# ======================================================

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from matplotlib.backends.backend_pdf import PdfPages


# ------------------------------------------------------
# 1. READ WHATSAPP CHAT FILE
# ------------------------------------------------------

with open("chat.txt", "r", encoding="utf-8") as file:
    data = file.readlines()


# ------------------------------------------------------
# 2. EXTRACT CHAT DATA
# ------------------------------------------------------

messages = []

pattern = r'^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}(?::\d{2})?\s*[APap][Mm])\]\s(.*)$'

current_message = None

for line in data:

    match = re.match(pattern, line.strip())

    if match:

        if current_message is not None:
            messages.append(current_message)

        date = match.group(1)
        time = match.group(2)
        text = match.group(3)

        sender_match = re.match(r'^(.*?):\s(.*)$', text)

        if sender_match:

            sender = sender_match.group(1)
            message = sender_match.group(2)

            current_message = [
                date + ", " + time,
                sender,
                message
            ]

        else:
            current_message = None

    elif current_message is not None:

        current_message[2] += "\n" + line.strip()


if current_message is not None:
    messages.append(current_message)


# ------------------------------------------------------
# 3. CREATE PANDAS DATAFRAME
# ------------------------------------------------------

df = pd.DataFrame(
    messages,
    columns=["Date_Time", "Sender", "Message"]
)

df["Date_Time"] = pd.to_datetime(
    df["Date_Time"],
    format="%m/%d/%y, %I:%M:%S %p",
    errors="coerce"
)

df = df.dropna(subset=["Date_Time"])

df = df.sort_values("Date_Time").reset_index(drop=True)

if df.empty:
    raise ValueError("No valid chat messages found. Check chat.txt format.")


# ------------------------------------------------------
# 4. BASIC CHAT STATISTICS
# ------------------------------------------------------

total_messages = len(df)

total_participants = df["Sender"].nunique()

df["Message_Length"] = df["Message"].str.len()

lengths = np.array(df["Message_Length"])

average_length = np.mean(lengths)

longest_message = np.max(lengths)

shortest_message = np.min(lengths)

participant_activity = df["Sender"].value_counts()

most_active = participant_activity.idxmax()

print("\n========== WHATSAPP CHAT ANALYZER ==========")

print("Total Messages:", total_messages)

print("Total Participants:", total_participants)

print("Average Message Length:", round(average_length, 2))

print("Longest Message:", longest_message)

print("Shortest Message:", shortest_message)

print("\nPARTICIPANT ACTIVITY")

print(participant_activity)


# ------------------------------------------------------
# 5. POPULAR WORD ANALYSIS
# ------------------------------------------------------

all_text = " ".join(df["Message"].astype(str))

words = re.findall(
    r"\b[a-zA-Z]{3,}\b",
    all_text.lower()
)

stop_words = {
    "the", "and", "you", "are", "for", "that",
    "this", "was", "have", "what", "your", "but",
    "with", "not", "how", "from", "will", "can",
    "had", "has", "his", "her", "they", "them",
    "there", "then", "been", "were", "who", "one"
}

filtered_words = [
    word for word in words
    if word not in stop_words
]

word_count = Counter(filtered_words)

popular_words = word_count.most_common(10)

print("\nTOP 10 POPULAR WORDS")

for word, count in popular_words:
    print(word, ":", count)


# ------------------------------------------------------
# 6. RESPONSE BEHAVIOUR ANALYSIS
# ------------------------------------------------------

response_data = []

for i in range(1, len(df)):

    previous = df.iloc[i - 1]

    current = df.iloc[i]

    if previous["Sender"] != current["Sender"]:

        time_gap = (
            current["Date_Time"] -
            previous["Date_Time"]
        ).total_seconds() / 60

        if 0 <= time_gap <= 1440:

            response_data.append({
                "Sender": current["Sender"],
                "Response_Time": time_gap
            })


response_df = pd.DataFrame(response_data)

if not response_df.empty:

    response_summary = (
        response_df.groupby("Sender")["Response_Time"]
        .median()
        .sort_values()
    )

    print("\nRESPONSE BEHAVIOUR (MEDIAN GAP IN MINUTES)")

    print(response_summary)

else:

    response_summary = pd.Series(dtype=float)

    print("\nInsufficient data for response analysis.")


# ------------------------------------------------------
# 7. DAILY AND HOURLY ACTIVITY
# ------------------------------------------------------

df["Day"] = df["Date_Time"].dt.day_name()

df["Hour"] = df["Date_Time"].dt.hour

daily_activity = df["Day"].value_counts()

hourly_activity = df["Hour"].value_counts().sort_index()

print("\nDAILY ACTIVITY")

print(daily_activity)

print("\nHOURLY ACTIVITY")

print(hourly_activity)


# ------------------------------------------------------
# 8. ACTIVITY HEATMAP
# ------------------------------------------------------

day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

heatmap_data = pd.crosstab(
    df["Day"],
    df["Hour"]
)

heatmap_data = heatmap_data.reindex(
    day_order,
    fill_value=0
)

print("\nACTIVITY HEATMAP DATA")

print(heatmap_data)


# ------------------------------------------------------
# 9. PERSONALITY ARCHETYPES
# ------------------------------------------------------

personality = {}

for sender in participant_activity.index:

    person_data = df[df["Sender"] == sender]

    message_count = len(person_data)

    avg_length = person_data["Message_Length"].mean()

    night_count = (
        (person_data["Hour"] >= 22) |
        (person_data["Hour"] < 5)
    ).sum()

    night_percentage = (
        night_count / message_count
    ) * 100

    if message_count >= total_messages * 0.20:

        archetype = "Highly Active Communicator"

    elif night_percentage >= 30:

        archetype = "Night Owl Communicator"

    elif avg_length >= 100:

        archetype = "Detailed Communicator"

    else:

        archetype = "Concise Communicator"

    personality[sender] = archetype


print("\nPERSONALITY ARCHETYPES")

for sender, archetype in personality.items():
    print(sender, ":", archetype)


# ------------------------------------------------------
# 10. CREATE ACTIVITY HEATMAP IMAGE
# ------------------------------------------------------

plt.figure(figsize=(12, 6))

plt.imshow(
    heatmap_data.values,
    aspect="auto",
    cmap="YlOrRd"
)

plt.xticks(range(24), range(24))

plt.yticks(range(7), day_order)

plt.xlabel("Hour of the Day")

plt.ylabel("Day of the Week")

plt.title("WhatsApp Chat Activity Heatmap")

plt.colorbar(label="Number of Messages")

plt.tight_layout()

plt.savefig("activity_heatmap.png")

plt.close()


# ------------------------------------------------------
# 11. GENERATE PDF REPORT
# ------------------------------------------------------

with PdfPages("WhatsApp_Analysis_Report.pdf") as pdf:

    # PAGE 1: CHAT SUMMARY

    fig = plt.figure(figsize=(8.27, 11.69))

    fig.text(
        0.1, 0.93,
        "WHATSAPP CHAT ANALYSIS REPORT",
        fontsize=18,
        weight="bold"
    )

    summary = (
        f"Total Messages: {total_messages}\n\n"
        f"Total Participants: {total_participants}\n\n"
        f"Average Message Length: {average_length:.2f}\n\n"
        f"Longest Message: {longest_message}\n\n"
        f"Shortest Message: {shortest_message}\n\n"
        f"Most Active Participant: {most_active}\n\n"
        "TOP POPULAR WORDS:\n\n"
        + "\n".join(
            [f"{word}: {count}" for word, count in popular_words]
        )
        + "\n\nPERSONALITY ARCHETYPES:\n\n"
        + "\n".join(
            [f"{name}: {kind}" for name, kind in personality.items()]
        )
    )

    fig.text(
        0.1, 0.82,
        summary,
        fontsize=10,
        verticalalignment="top"
    )

    plt.axis("off")

    pdf.savefig(fig)

    plt.close()


    # PAGE 2: PARTICIPANT ACTIVITY

    fig, ax = plt.subplots(figsize=(10, 7))

    participant_activity.plot(
        kind="bar",
        ax=ax,
        title="Participant Messaging Activity"
    )

    ax.set_xlabel("Participants")

    ax.set_ylabel("Number of Messages")

    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    pdf.savefig(fig)

    plt.close()


    # PAGE 3: POPULAR WORDS

    fig, ax = plt.subplots(figsize=(10, 7))

    word_series = pd.Series(dict(popular_words))

    word_series.plot(
        kind="bar",
        ax=ax,
        title="Top 10 Popular Words"
    )

    ax.set_xlabel("Words")

    ax.set_ylabel("Frequency")

    plt.xticks(rotation=45)

    plt.tight_layout()

    pdf.savefig(fig)

    plt.close()


    # PAGE 4: ACTIVITY HEATMAP

    fig, ax = plt.subplots(figsize=(12, 7))

    image = ax.imshow(
        heatmap_data.values,
        aspect="auto",
        cmap="YlOrRd"
    )

    ax.set_xticks(range(24))

    ax.set_yticks(range(7))

    ax.set_yticklabels(day_order)

    ax.set_xlabel("Hour of the Day")

    ax.set_ylabel("Day of the Week")

    ax.set_title("WhatsApp Activity Heatmap")

    fig.colorbar(image, ax=ax)

    plt.tight_layout()

    pdf.savefig(fig)

    plt.close()


    # PAGE 5: RESPONSE BEHAVIOUR

    if not response_summary.empty:

        fig, ax = plt.subplots(figsize=(10, 7))

        response_summary.plot(
            kind="bar",
            ax=ax,
            title="Median Gap Before Messages"
        )

        ax.set_ylabel("Minutes")

        plt.xticks(rotation=45, ha="right")

        plt.tight_layout()

        pdf.savefig(fig)

        plt.close()


# ------------------------------------------------------
# 12. FINAL OUTPUT
# ------------------------------------------------------

print("\n====================================")

print("WHATSAPP CHAT ANALYSIS COMPLETED!")

print("PDF Report: WhatsApp_Analysis_Report.pdf")

print("Heatmap: activity_heatmap.png")

print("====================================")